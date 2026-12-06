"""CP3 tests: invariant shield. Seeded; no wall clock."""
import itertools
from typing import List

import numpy as np
import pytest

from src.agent.invariants import (InvariantShield, RiskParams, RollingWelford,
                                  ShieldedAgent, mid_price, round_to_tick)
from src.engine.types import Amend, Cancel, Fill, Order, Place, Side, Snapshot, TIF

OTHER = 99


def params(**kw):
    base = dict(q_max=10, lot_size=1, fee_ticks=0.5, z_dd=3.0, window=3,
                fee_floor_mult=2.0, otr_max=100.0)
    base.update(kw)
    return RiskParams(**base)


def snap(tick, bid=99, ask=101):
    return Snapshot(tick, (bid,), (1,), (ask,), (1,))


def place(oid, side, price, qty, tif=TIF.GTC):
    return Place(Order(oid, side, price, qty, tif, 0))


def fill(tick, price, qty, our_side, our_oid, we_aggress=False, other_oid=900000):
    buyer, seller = (0, OTHER) if our_side is Side.BID else (OTHER, 0)
    if we_aggress:
        return Fill(tick, price, qty, our_side, our_oid, other_oid, buyer, seller)
    return Fill(tick, price, qty, Side(-int(our_side)), other_oid, our_oid, buyer, seller)


def shield(**kw):
    s = InvariantShield(params(**kw), owner_id=0)
    s.begin_tick(snap(0), [])
    return s


# ---------------------------------------------------------------- I1 exposure
def test_place_clipped_to_room_then_rejected():
    s = shield()
    out = s.filter(snap(0), [place(1, Side.BID, 98, 15), place(2, Side.BID, 97, 1)])
    assert [a.order.qty for a in out] == [10]
    assert s.worst_long == 10
    assert s.interventions["clipped"] == 1 and s.interventions["no_room"] == 1


def test_partial_fills_accumulate_never_assume_full():
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 98, 10)])
    s.begin_tick(snap(1), [fill(1, 98, 3, Side.BID, 1)])
    assert s.position == 3 and s.live_orders()[1][2] == 7
    s.begin_tick(snap(2), [fill(2, 98, 4, Side.BID, 1)])
    assert s.position == 7 and s.live_orders()[1][2] == 3
    assert s.worst_long == 10
    assert s.filter(snap(2), [place(2, Side.BID, 97, 5)]) == []
    assert s.breach_count == 0


def test_short_side_symmetric():
    s = shield()
    out = s.filter(snap(0), [place(1, Side.ASK, 103, 25)])
    assert out[0].order.qty == 10 and s.worst_short == -10


def test_lot_size_rounding_down():
    s = shield(lot_size=4, q_max=10)
    out = s.filter(snap(0), [place(1, Side.BID, 98, 10)])
    assert out[0].order.qty == 8
    assert s.filter(snap(0), [place(2, Side.BID, 97, 3)]) == []


def test_ioc_exposure_released_next_tick():
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 101, 10, TIF.IOC)])
    assert s.worst_long == 10
    s.begin_tick(snap(1), [])
    assert s.worst_long == 0 and s.live_orders() == {}


def test_position_limit_breach_is_recorded():
    s = shield()
    s.begin_tick(snap(1), [fill(1, 99, 11, Side.BID, 777)])   # exchange misbehaves
    assert s.breaches["position_limit"] == 1


# --------------------------------------------------------- I3 separation/ticks
def test_malformed_orders_dropped():
    s = shield()
    bad = [place(1, Side.BID, 98.5, 1), place(2, Side.BID, 98, 0), place(3, Side.BID, -4, 1),
           place(4, Side.BID, True, 1), place(5, Side.BID, 98, 1.0)]
    assert s.filter(snap(0), bad) == []
    assert s.interventions["malformed"] == 5


def test_duplicate_oid_dropped():
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 98, 1)])
    assert s.filter(snap(0), [place(1, Side.BID, 97, 1)]) == []


def test_own_bid_never_meets_own_ask():
    s = shield()
    assert len(s.filter(snap(0, 99, 105), [place(1, Side.BID, 100, 1)])) == 1
    assert s.filter(snap(0, 99, 105), [place(2, Side.ASK, 100, 1)]) == []
    assert len(s.filter(snap(0, 99, 105), [place(3, Side.ASK, 101, 1)])) == 1
    assert s.filter(snap(0, 99, 105), [place(4, Side.BID, 101, 1)]) == []
    assert s.filter(snap(0, 99, 105), [place(5, Side.BID, 101, 1, TIF.IOC)]) == []
    assert s.interventions["self_cross"] == 3


def test_gtc_is_post_only_ioc_may_cross_touch():
    s = shield()
    assert s.filter(snap(0), [place(1, Side.BID, 101, 1)]) == []
    assert s.filter(snap(0), [place(2, Side.ASK, 99, 1)]) == []
    assert len(s.filter(snap(0), [place(3, Side.BID, 101, 1, TIF.IOC)])) == 1


def test_round_to_tick_bids_down_asks_up_and_float_noise():
    assert round_to_tick(28.4, Side.BID) == 28 and round_to_tick(28.4, Side.ASK) == 29
    for price in (0.07, 0.29, 0.57, 1.15, 4.35):
        k = price / 0.01
        assert round_to_tick(k, Side.BID) == round(price * 100)
        assert round_to_tick(k, Side.ASK) == round(price * 100)
    assert round_to_tick(-1.5, Side.BID) == -2 and round_to_tick(-1.5, Side.ASK) == -1


def test_mid_price_needs_both_sides():
    assert mid_price(snap(0, 99, 102)) == 100.5
    assert mid_price(Snapshot(0, (), (), (101,), (1,))) is None


# ----------------------------------------------------------- cancel / amend
def test_cancel_rules():
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 98, 5)])
    out = s.filter(snap(0), [Cancel(1), Cancel(1), Cancel(42), place(2, Side.BID, 97, 1), Cancel(2)])
    assert [type(a).__name__ for a in out] == ["Cancel", "Place"]
    assert s.interventions["bad_cancel"] == 3
    assert s.worst_long == 6                      # cancelled order still counted...
    s.begin_tick(snap(1), [])
    assert s.worst_long == 1                      # ...until a later tick proves it dead


def test_amend_exposure_shrinks_only_after_next_tick():
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 98, 10)])
    assert len(s.filter(snap(0), [Amend(1, 4)])) == 1
    assert s.filter(snap(0), [place(2, Side.BID, 97, 5)]) == []
    s.begin_tick(snap(1), [])
    assert s.worst_long == 4
    assert s.filter(snap(1), [place(2, Side.BID, 97, 9)])[0].order.qty == 6


@pytest.mark.parametrize("new_qty", [10, 11, 0, -3, 2.5])
def test_bad_amends_dropped(new_qty):
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 98, 10)])
    assert s.filter(snap(0), [Amend(1, new_qty)]) == []
    assert s.filter(snap(0), [Amend(77, 1)]) == []


# ------------------------------------------------------------------ I4 OTR
def test_otr_throttles_orders_but_never_cancels():
    s = shield(otr_max=2.0)
    out = s.filter(snap(0), [place(1, Side.BID, 90, 1), place(2, Side.BID, 89, 1),
                             place(3, Side.BID, 88, 1)])
    assert len(out) == 2 and s.interventions["otr"] == 1
    out = s.filter(snap(0), [Cancel(1), Cancel(2)])
    assert len(out) == 2


# ------------------------------------------------------------- I2 kill-switch
def test_kill_switch_trip_reduce_only_and_recovery():
    s = shield()                                       # tick 0: equity 0, peak 0
    s.filter(snap(0), [place(1, Side.BID, 99, 10), place(2, Side.ASK, 105, 3)])
    assert s.begin_tick(snap(1), [fill(1, 99, 10, Side.BID, 1)]) == []
    assert s.equity == 5 and not s.halted             # -990 fee-5 cash, +1000 mark
    forced = s.begin_tick(snap(2, 96, 98), [])         # mid 97 -> equity -25 < 5-10
    assert s.halted and s.trips == 1 and forced == [Cancel(2)]
    out = s.filter(snap(2, 96, 98), [place(3, Side.BID, 95, 1), place(4, Side.ASK, 98, 2)])
    assert [a.order.oid for a in out] == [4]
    s.begin_tick(snap(3, 96, 98), [])
    out = s.filter(snap(3, 96, 98), [place(6, Side.ASK, 96, 10, TIF.IOC)])
    assert out[0].order.qty == 8                       # reduce-only, never flips short
    s.begin_tick(snap(4, 96, 98), [fill(4, 96, 8, Side.ASK, 6, we_aggress=True),
                                   fill(4, 98, 2, Side.ASK, 4)])
    assert s.position == 0 and s.halted                # flat but cooldown not elapsed
    s.begin_tick(snap(5, 96, 98), [])
    assert not s.halted and s.reentry_left == 3 and s.peak == s.equity
    s.begin_tick(snap(6, 96, 98), [])
    assert s.reentry_left == 2


def test_equity_is_marked_to_market_not_cash():
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 99, 1)])
    s.begin_tick(snap(1), [fill(1, 99, 1, Side.BID, 1)])
    assert s.equity == pytest.approx(-99 - 0.5 + 100)      # cash is -99.5 but equity is +0.5


def test_trip_inside_reentry_is_counted():
    s = shield(window=1)
    s.filter(snap(0), [place(1, Side.BID, 99, 10)])
    s.begin_tick(snap(1), [fill(1, 99, 10, Side.BID, 1)])
    s.begin_tick(snap(2, 90, 92), [])                       # trip
    s.filter(snap(2, 90, 92), [place(2, Side.ASK, 92, 10, TIF.IOC)])
    s.begin_tick(snap(3, 90, 92), [fill(3, 91, 10, Side.ASK, 2, we_aggress=True)])
    assert not s.halted and s.reentry_left == 1
    s.filter(snap(3, 90, 92), [place(3, Side.BID, 90, 10)])
    s.begin_tick(snap(4, 40, 42), [fill(4, 90, 10, Side.BID, 3)])   # crash inside re-entry
    assert s.trips == 2 and s.trips_in_reentry == 1


def test_rolling_welford_matches_numpy():
    rng = np.random.default_rng(7)
    xs = rng.normal(size=200)
    w = RollingWelford(25)
    for i, x in enumerate(xs):
        w.push(float(x))
        window = xs[max(0, i - 24): i + 1]
        if len(window) > 1:
            assert w.std() == pytest.approx(float(np.std(window, ddof=1)), abs=1e-9)
    assert w.full


# ------------------------------------------------------------ wrapper
class _Inner:
    owner_id = 0

    def __init__(self, actions=None, boom=False):
        self.actions, self.boom = actions or [], boom

    def on_tick(self, snap_, own_fills, public_prints):
        if self.boom:
            raise RuntimeError("bug")
        return self.actions


def test_shielded_agent_cannot_bypass():
    s = InvariantShield(params(), 0)
    agent = ShieldedAgent(_Inner([place(1, Side.BID, 98, 500)]), s)
    out = agent.on_tick(snap(0), [], [])
    assert out[0].order.qty == 10 and agent.owner_id == 0


def test_shielded_agent_survives_inner_exception():
    s = InvariantShield(params(), 0)
    assert ShieldedAgent(_Inner(boom=True), s).on_tick(snap(0), [], []) == []
    assert s.interventions["agent_exception"] == 1


def test_params_validation():
    for bad in (dict(q_max=0), dict(lot_size=0), dict(window=0), dict(otr_max=0.0), dict(z_dd=-1.0)):
        with pytest.raises(ValueError):
            params(**bad)


# --------------------------------------------------------------- fuzz
def _run_fuzz(seed: int, ticks: int = 1500):
    rng = np.random.default_rng(seed)
    p = params(window=10, otr_max=50.0)
    s = InvariantShield(p, 0)
    resting = {}            # oid -> [side, price, qty]
    inflight: List = []
    q_true = 0
    ids = itertools.count(1)
    known: List[int] = []
    other = itertools.count(900000)
    mid = 1000
    trace = []
    for t in range(ticks):
        mid += int(rng.integers(-2, 3))
        fills = []
        amends = {}
        cancels = []
        for act in inflight:                       # actions sent last tick land now
            if isinstance(act, Place):
                o = act.order
                if o.tif is TIF.IOC:
                    if rng.random() < 0.5:
                        take = int(rng.integers(1, o.qty + 1))
                        fills.append(fill(t, o.price, take, o.side, o.oid, True, next(other)))
                        q_true += int(o.side) * take
                else:
                    resting[o.oid] = [o.side, o.price, o.qty]
            elif isinstance(act, Amend):
                amends[act.oid] = act.new_qty
            else:
                cancels.append(act.oid)
        for oid in list(resting):
            if rng.random() < 0.3:
                side, price, qty = resting[oid]
                take = int(rng.integers(1, qty + 1))
                fills.append(fill(t, price, take, side, oid, False, next(other)))
                q_true += int(side) * take
                resting[oid][2] -= take
                if resting[oid][2] == 0:
                    del resting[oid]
        for oid, nq in amends.items():
            if oid in resting and nq < resting[oid][2]:
                resting[oid][2] = nq
        for oid in cancels:
            resting.pop(oid, None)

        sn = snap(t, mid - 1, mid + 1)
        forced = s.begin_tick(sn, fills)
        assert s.position == q_true and abs(q_true) <= p.q_max
        assert s.worst_long <= p.q_max and s.worst_short >= -p.q_max
        assert s.breach_count == 0
        for oid, (side, price, qty) in resting.items():
            assert s.live_orders()[oid][2] >= qty   # ledger never under-counts the exchange

        proposed = []
        for _ in range(int(rng.integers(0, 4))):
            r = rng.random()
            if r < 0.6:
                oid = next(ids) if rng.random() > 0.05 or not known else int(rng.choice(known))
                side = Side.BID if rng.random() < 0.5 else Side.ASK
                tif = TIF.IOC if rng.random() < 0.2 else TIF.GTC
                proposed.append(place(oid, side, mid + int(rng.integers(-4, 5)),
                                      int(rng.integers(1, 3 * p.q_max)), tif))
                known.append(oid)
            elif r < 0.8 and known:
                proposed.append(Cancel(int(rng.choice(known))))
            elif known:
                proposed.append(Amend(int(rng.choice(known)), int(rng.integers(0, p.q_max))))
        accepted = s.filter(sn, proposed)
        live = s.live_orders().values()
        bids = [px for sd, px, _ in live if sd is Side.BID]
        asks = [px for sd, px, _ in live if sd is Side.ASK]
        assert not bids or not asks or max(bids) < min(asks)
        assert s.worst_long <= p.q_max and s.worst_short >= -p.q_max
        inflight = forced + accepted
        trace.append(tuple(inflight))
    return trace, s


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_fuzz_zero_breaches(seed):
    _, s = _run_fuzz(seed)
    assert s.breach_count == 0


def test_fuzz_is_deterministic():
    a, _ = _run_fuzz(11, 400)
    b, _ = _run_fuzz(11, 400)
    assert a == b


# ---------------------------------------------------- regressions (review round 1)
def test_bad_action_does_not_lose_earlier_actions():
    s = shield()
    s.filter(snap(0), [place(1, Side.BID, 98, 10)])
    out = s.filter(snap(0), [Cancel(1), Cancel([1]), Place(None), Amend([1], 1)])
    assert out == [Cancel(1)]


def test_sudden_crash_trips_same_tick():
    s = shield(window=3)
    s.filter(snap(0), [place(1, Side.BID, 999, 10)])
    s.begin_tick(snap(1, 999, 1001), [fill(1, 999, 10, Side.BID, 1)])
    for t in range(2, 6):
        s.begin_tick(snap(t, 999, 1001), [])
    s.begin_tick(snap(6, 1, 3), [])
    assert s.halted


def test_flattening_not_throttled_when_halted():
    s = shield(otr_max=1.0)
    s.filter(snap(0), [place(1, Side.BID, 99, 10)])
    s.begin_tick(snap(1), [fill(1, 99, 10, Side.BID, 1)])
    s.begin_tick(snap(2, 90, 92), [])
    assert s.halted
    assert len(s.filter(snap(2, 90, 92), [place(2, Side.ASK, 92, 10, TIF.IOC)])) == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_non_finite_params_rejected(bad):
    for k in ("z_dd", "fee_ticks", "otr_max", "fee_floor_mult"):
        with pytest.raises(ValueError):
            params(**{k: bad})
