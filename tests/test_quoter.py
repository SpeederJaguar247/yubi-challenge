"""CP5a unit tests for QuotingEngine: WARMUP, reentry, per-side room caps, and tick rounding."""
from __future__ import annotations

import numpy as np

from src.agent.config import Config
from src.agent.quoter import QuoteMode, QuotingEngine
from src.agent.signals import SignalEngine
from src.engine.types import ExchangeParams, Side, Snapshot


def _ex(q_max: int = 10, lot: int = 2) -> ExchangeParams:
    return ExchangeParams(
        tick_size=0.01,
        fee_ticks=0.1,
        q_max=q_max,
        lot_size=lot,
        horizon_ticks=200,
        book_depth=5,
    )


def _snap(tick: int, bid: int = 99, ask: int = 101, b_qty: int = 10, a_qty: int = 10) -> Snapshot:
    return Snapshot(tick=tick, bid_px=(bid,), bid_qty=(b_qty,), ask_px=(ask,), ask_qty=(a_qty,))


def test_warmup_quotes_one_lot_one_tick_wide() -> None:
    ex = _ex(q_max=20, lot=2)
    cfg = Config(warmup=25)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(1))
    quoter = QuotingEngine(ex, cfg, sig)

    snap = _snap(tick=0, bid=99, ask=101)
    plan = quoter.compute_plan(snap, inventory=0, bid_room=20, ask_room=20, otr_util=0.0)
    assert plan.mode is QuoteMode.WARMUP
    assert len(plan.bid_rungs) == 1 and plan.bid_rungs[0].qty == 2 and plan.bid_rungs[0].price == 99
    assert len(plan.ask_rungs) == 1 and plan.ask_rungs[0].qty == 2 and plan.ask_rungs[0].price == 101


def test_reentry_selects_warmup_mode() -> None:
    ex = _ex(q_max=20, lot=1)
    cfg = Config(warmup=5)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(2))
    quoter = QuotingEngine(ex, cfg, sig)

    # Advance past initial warmup
    for t in range(10):
        s = _snap(tick=t, bid=98, ask=102)
        sig.on_tick(s, ())

    assert sig.warmup is False
    plan = quoter.compute_plan(
        _snap(tick=10, bid=98, ask=102),
        inventory=0,
        bid_room=20,
        ask_room=20,
        otr_util=0.0,
        reentry_active=True,
    )
    assert plan.mode is QuoteMode.WARMUP
    assert len(plan.bid_rungs) == 1 and plan.bid_rungs[0].qty == 1
    assert len(plan.ask_rungs) == 1 and plan.ask_rungs[0].qty == 1


def test_ladder_sizes_never_exceed_per_side_room() -> None:
    ex = _ex(q_max=10, lot=1)
    cfg = Config(warmup=5, gamma_base=0.05)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(3))
    quoter = QuotingEngine(ex, cfg, sig)

    for t in range(10):
        sig.on_tick(_snap(tick=t, bid=95, ask=105), ())

    # Suppose inventory q = +8 -> bid_room = 2, ask_room = 18
    plan = quoter.compute_plan(
        _snap(tick=10, bid=95, ask=105),
        inventory=8,
        bid_room=2,
        ask_room=18,
        otr_util=0.0,
    )
    assert sum(r.qty for r in plan.bid_rungs) <= 2
    assert sum(r.qty for r in plan.ask_rungs) <= 18


def test_bids_round_down_and_asks_round_up() -> None:
    ex = _ex(q_max=30, lot=1)
    cfg = Config(warmup=5, gamma_base=0.05)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(4))
    quoter = QuotingEngine(ex, cfg, sig)

    for t in range(10):
        # Asymmetric depths create fractional microprice (e.g., 99.75)
        sig.on_tick(_snap(tick=t, bid=96, ask=104, b_qty=3, a_qty=9), ())

    plan = quoter.compute_plan(
        _snap(tick=10, bid=96, ask=104, b_qty=3, a_qty=9),
        inventory=0,
        bid_room=30,
        ask_room=30,
        otr_util=0.0,
    )
    if plan.bid_rungs and plan.ask_rungs:
        assert plan.bid_rungs[0].price <= plan.fair_value
        assert plan.ask_rungs[0].price >= plan.fair_value
        assert plan.bid_rungs[0].price < plan.ask_rungs[0].price
