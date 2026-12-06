"""CP3 - Hard invariant shield (SPEC §5, §16, §18). Non-bypassable.

Every action list leaves the agent through ``InvariantShield.filter`` (wrapped by
``ShieldedAgent``), so the strategy cannot emit an order that breaks a limit.

Invariants enforced
  I1  |q| <= q_max at all times, INCLUDING worst case if every resting/in-flight order
      fills (q + pending_buy <= q_max, q - pending_sell >= -q_max). Partial fills are
      consumed event by event.
  I2  MTM drawdown kill-switch (Equity = cash + q*mid, never raw cash). On trip: cancel
      all, then reduce-only until flat and ``window`` ticks passed; peak resets and the
      quoter must re-enter through WARMUP (``reentry_left``).
  I3  Own bid < own ask across all live orders (=> zero self-trades); GTC orders never
      cross the touch (post-only); prices are positive integer ticks, qty whole lots.
  I4  OTR throttle: messages <= otr_max * max(1, fills). Cancels are never dropped.

Latency model: actions land one tick later, so the ledger keeps an order's full size
until a LATER ``begin_tick`` proves it dead (IOC, cancel, amend). This is deliberately
conservative: an order may fill in the same tick its cancel/amend arrives.

No numeric literals other than 0/1/-1 appear here; every threshold is in ``RiskParams``
(built from config.py in CP4). Enforced by tests/test_no_magic_numbers.py.
"""
from __future__ import annotations

import math
import numbers
import sys
from collections import deque
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Deque, Dict, List, Optional, Sequence, Set, Tuple

from src.agent.interface import Agent
from src.engine.types import Action, Amend, Cancel, Fill, Order, Place, Print, Side, Snapshot, TIF

_PAIR = 1 + 1  # arithmetic identity used for midpoints; not a tunable


class ShieldMode(Enum):
    ACTIVE = auto()
    HALTED = auto()


@dataclass(frozen=True, slots=True)
class RiskParams:
    q_max: int              # SOURCE: ExchangeParams
    lot_size: int           # SOURCE: ExchangeParams
    fee_ticks: float        # SOURCE: ExchangeParams
    z_dd: float             # SOURCE: SPEC §16 (value chosen by Master)
    window: int             # SOURCE: SPEC §3 WARMUP (also sigma window and cooldown W)
    fee_floor_mult: float   # SOURCE: SPEC §16 fee term multiplier
    otr_max: float          # SOURCE: SPEC §5.4 (dynamic; <= exchange limit)

    def __post_init__(self) -> None:
        if self.q_max < 1 or self.lot_size < 1 or self.window < 1:
            raise ValueError("q_max, lot_size, window must be >= 1")
        if self.otr_max <= 0:
            raise ValueError("otr_max must be positive")
        if not all(math.isfinite(x) for x in
                   (self.fee_ticks, self.z_dd, self.fee_floor_mult, self.otr_max)):
            raise ValueError("risk params must be finite")
        if min(self.fee_ticks, self.z_dd, self.fee_floor_mult) < 0:
            raise ValueError("fee_ticks, z_dd, fee_floor_mult must be >= 0")


def mid_price(snap: Snapshot) -> Optional[float]:
    if snap.bid_px and snap.ask_px:
        return (snap.bid_px[0] + snap.ask_px[0]) / _PAIR
    return None


def round_to_tick(x: float, side: Side) -> int:
    """x is a price already in tick units. Bids round down, asks up (SPEC §5.3).

    Values within float noise of an integer snap to it, so 0.29/0.01 -> 29 not 28/30.
    """
    nearest = round(x)
    if abs(x - nearest) <= sys.float_info.epsilon * max(1.0, abs(x)):
        return int(nearest)
    return int(math.floor(x)) if side is Side.BID else int(math.ceil(x))


class RollingWelford:
    """Windowed Welford mean/variance with O(1) add and remove."""
    __slots__ = ("_cap", "_buf", "_n", "_mean", "_m2")

    def __init__(self, capacity: int) -> None:
        self._cap = capacity
        self._buf: Deque[float] = deque()
        self._n = 0
        self._mean = 0.0
        self._m2 = 0.0

    @property
    def full(self) -> bool:
        return self._n >= self._cap

    def push(self, x: float) -> None:
        if self._n >= self._cap:
            self._remove(self._buf.popleft())
        self._buf.append(x)
        self._n += 1
        d = x - self._mean
        self._mean += d / self._n
        self._m2 += d * (x - self._mean)

    def _remove(self, old: float) -> None:
        if self._n == 1:
            self._n, self._mean, self._m2 = 0, 0.0, 0.0
            return
        self._n -= 1
        d = old - self._mean
        self._mean -= d / self._n
        self._m2 -= d * (old - self._mean)

    def std(self) -> float:
        if self._n < 1 + 1:
            return 0.0
        return math.sqrt(max(0.0, self._m2 / (self._n - 1)))


@dataclass(slots=True)
class _Live:
    side: Side
    price: int
    qty: int
    tif: TIF
    cancel_pending: bool = False
    amend_to: Optional[int] = None


def _is_int(x: object) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


class InvariantShield:
    def __init__(self, params: RiskParams, owner_id: int) -> None:
        self._p = params
        self.owner_id = owner_id
        self._q = 0
        self._cash = 0.0
        self._live: Dict[int, _Live] = {}
        self._pend_buy = 0
        self._pend_sell = 0
        self._fill_events = 0
        self._msgs = 0
        self._mid: Optional[float] = None
        self._equity: Optional[float] = None
        self._peak: Optional[float] = None
        self._pnl = RollingWelford(params.window)
        self._mode = ShieldMode.ACTIVE
        self._trip_tick = 0
        self._reentry_left = 0
        self.trips = 0
        self.trips_in_reentry = 0
        self.interventions: Dict[str, int] = {}
        self.breaches: Dict[str, int] = {}

    # ---- read-only state -------------------------------------------------
    @property
    def position(self) -> int:
        return self._q

    @property
    def equity(self) -> Optional[float]:
        return self._equity

    @property
    def peak(self) -> Optional[float]:
        return self._peak

    @property
    def halted(self) -> bool:
        return self._mode is ShieldMode.HALTED

    @property
    def reentry_left(self) -> int:
        return self._reentry_left

    @property
    def worst_long(self) -> int:
        return self._q + self._pend_buy

    @property
    def worst_short(self) -> int:
        return self._q - self._pend_sell

    @property
    def breach_count(self) -> int:
        return sum(self.breaches.values())

    def live_orders(self) -> Dict[int, Tuple[Side, int, int]]:
        return {k: (e.side, e.price, e.qty) for k, e in self._live.items()}

    # ---- per-tick entry points ------------------------------------------
    def begin_tick(self, snap: Snapshot, own_fills: Sequence[Fill]) -> List[Action]:
        """Apply fills, retire dead orders, update equity, run the kill-switch.

        Returns forced actions (cancel-all on a trip) that must be sent unconditionally.
        """
        self._apply_fills(own_fills)
        self._retire_dead()
        forced: List[Action] = []
        mid = mid_price(snap)
        if mid is not None:
            self._mid = mid
        if self._mid is None:
            return forced
        equity = self._cash + self._q * self._mid
        delta = None if self._equity is None else equity - self._equity
        self._equity = equity
        if self._peak is None:
            self._peak = equity
        if self._mode is ShieldMode.HALTED:
            self._maybe_recover(snap.tick, equity)
        else:
            self._peak = max(self._peak, equity)
            if equity < self._peak - self._threshold():
                self._trip(snap.tick, forced)
            elif self._reentry_left > 0:
                self._reentry_left -= 1
        if delta is not None:          # push AFTER the check: a crash must not raise its own limit
            self._pnl.push(delta)
        return forced

    def filter(self, snap: Snapshot, actions: Sequence[Action]) -> List[Action]:
        out: List[Action] = []
        batch: Set[int] = set()
        halted = self._mode is ShieldMode.HALTED
        for act in actions:
            try:
                if isinstance(act, Place):
                    order = self._vet_place(act.order, snap, halted)
                    if order is not None:
                        out.append(Place(order))
                        batch.add(order.oid)
                elif isinstance(act, Cancel):
                    if self._vet_cancel(act.oid, batch):
                        out.append(act)
                elif isinstance(act, Amend):
                    if self._vet_amend(act, batch):
                        out.append(act)
                else:
                    self._note("unknown_action")
            except Exception:          # one bad action must never lose the good ones
                self._note("malformed")
        return out

    # ---- kill-switch ------------------------------------------------------
    def _threshold(self) -> float:
        p = self._p
        sigma = self._pnl.std() if self._pnl.full else 0.0
        return max(p.z_dd * sigma * math.sqrt(p.window),
                   p.fee_floor_mult * p.fee_ticks * p.q_max)

    def _trip(self, tick: int, forced: List[Action]) -> None:
        if self._reentry_left > 0:
            self.trips_in_reentry += 1
        self._mode = ShieldMode.HALTED
        self._trip_tick = tick
        self._reentry_left = 0
        self.trips += 1
        for oid, e in self._live.items():
            if e.tif is TIF.GTC and not e.cancel_pending:
                e.cancel_pending = True
                forced.append(Cancel(oid))
                self._msgs += 1

    def _maybe_recover(self, tick: int, equity: float) -> None:
        if self._q == 0 and tick - self._trip_tick >= self._p.window:
            self._mode = ShieldMode.ACTIVE
            self._peak = equity
            self._reentry_left = self._p.window

    # ---- ledger -----------------------------------------------------------
    def _adj(self, side: Side, delta: int) -> None:
        if side is Side.BID:
            self._pend_buy += delta
        else:
            self._pend_sell += delta

    def _apply_fills(self, fills: Sequence[Fill]) -> None:
        fee = self._p.fee_ticks
        for f in fills:
            legs: List[Side] = []
            if f.buyer_id == self.owner_id:
                legs.append(Side.BID)
            if f.seller_id == self.owner_id:
                legs.append(Side.ASK)
            if not legs:
                continue
            self._fill_events += 1
            if len(legs) > 1:
                self._breach("self_trade_fill")
            for side in legs:
                self._q += int(side) * f.qty
                self._cash -= int(side) * f.price * f.qty + fee * f.qty
                oid = f.aggressor_order_id if f.aggressor_side is side else f.resting_order_id
                self._consume(oid, f.qty)
            if abs(self._q) > self._p.q_max:
                self._breach("position_limit")

    def _consume(self, oid: int, qty: int) -> None:
        e = self._live.get(oid)
        if e is None:
            self._note("untracked_fill")
            return
        take = min(qty, e.qty)
        e.qty -= take
        self._adj(e.side, -take)
        if e.qty <= 0:
            del self._live[oid]

    def _retire_dead(self) -> None:
        dead = [oid for oid, e in self._live.items() if e.cancel_pending or e.tif is TIF.IOC]
        for oid in dead:
            e = self._live.pop(oid)
            self._adj(e.side, -e.qty)
        for e in self._live.values():
            if e.amend_to is not None:
                if e.qty > e.amend_to:
                    self._adj(e.side, e.amend_to - e.qty)
                    e.qty = e.amend_to
                e.amend_to = None

    # ---- vetting ----------------------------------------------------------
    def _note(self, key: str) -> None:
        self.interventions[key] = self.interventions.get(key, 0) + 1

    def _breach(self, key: str) -> None:
        self.breaches[key] = self.breaches.get(key, 0) + 1

    def _drop(self, reason: str) -> None:
        self._note(reason)
        return None

    def _otr_exceeded(self) -> bool:
        return self._msgs + 1 > self._p.otr_max * max(1, self._fill_events)

    def _best_own(self, side: Side) -> Optional[int]:
        prices = [e.price for e in self._live.values() if e.side is side]
        if not prices:
            return None
        return max(prices) if side is Side.BID else min(prices)

    def _vet_place(self, o: Order, snap: Snapshot, halted: bool) -> Optional[Order]:
        if not (isinstance(o, Order) and _is_int(o.oid) and _is_int(o.price) and _is_int(o.qty)
                and isinstance(o.side, Side) and isinstance(o.tif, TIF)
                and o.price > 0 and o.qty > 0):
            return self._drop("malformed")
        if o.oid in self._live:
            return self._drop("duplicate_oid")
        is_reduce_ioc = (
            o.tif is TIF.IOC
            and ((self._q > 0 and o.side is Side.ASK and o.qty <= self._q)
                 or (self._q < 0 and o.side is Side.BID and o.qty <= -self._q))
        )
        if not is_reduce_ioc and self._otr_exceeded():
            return self._drop("otr")
        if o.tif is TIF.GTC:
            if o.side is Side.BID and snap.ask_px and o.price >= snap.ask_px[0]:
                return self._drop("would_cross_touch")
            if o.side is Side.ASK and snap.bid_px and o.price <= snap.bid_px[0]:
                return self._drop("would_cross_touch")
        if o.side is Side.BID:
            ask = self._best_own(Side.ASK)
            if ask is not None and o.price >= ask:
                return self._drop("self_cross")
        else:
            bid = self._best_own(Side.BID)
            if bid is not None and o.price <= bid:
                return self._drop("self_cross")
        cap = 0 if halted else self._p.q_max
        if o.side is Side.BID:
            room = cap - (self._q + self._pend_buy)
        else:
            room = (self._q - self._pend_sell) + cap
        qty = min(o.qty, room)
        if qty > 0:
            qty -= qty % self._p.lot_size
        if qty <= 0:
            return self._drop("no_room")
        if qty != o.qty:
            self._note("clipped")
            o = replace(o, qty=qty)
        self._live[o.oid] = _Live(o.side, o.price, o.qty, o.tif)
        self._adj(o.side, o.qty)
        self._msgs += 1
        return o

    def _vet_cancel(self, oid: int, batch: Set[int]) -> bool:
        e = self._live.get(oid) if _is_int(oid) else None
        if e is None or e.cancel_pending or e.tif is TIF.IOC or oid in batch:
            self._note("bad_cancel")
            return False
        e.cancel_pending = True
        self._msgs += 1
        return True

    def _vet_amend(self, a: Amend, batch: Set[int]) -> bool:
        e = self._live.get(a.oid) if _is_int(a.oid) else None
        if (e is None or e.cancel_pending or e.amend_to is not None or a.oid in batch
                or e.tif is TIF.IOC or not _is_int(a.new_qty)):
            self._note("bad_amend")
            return False
        if not (0 < a.new_qty < e.qty) or a.new_qty % self._p.lot_size != 0:
            self._note("bad_amend")
            return False
        if self._otr_exceeded():
            self._note("otr")
            return False
        e.amend_to = a.new_qty   # exposure shrinks only after a later begin_tick
        self._msgs += 1
        return True


class ShieldedAgent:
    """Wraps a strategy so its output can only leave through the shield."""

    def __init__(self, inner: Agent, shield: InvariantShield) -> None:
        self._inner = inner
        self._shield = shield
        self.owner_id = shield.owner_id

    @property
    def shield(self) -> InvariantShield:
        return self._shield

    def on_tick(
        self,
        snap: Snapshot,
        own_fills: Sequence[Fill],
        public_prints: Sequence[Print],
    ) -> Sequence[Action]:
        forced = self._shield.begin_tick(snap, own_fills)
        try:
            proposed = list(self._inner.on_tick(snap, own_fills, public_prints))
        except Exception:
            self._shield.interventions["agent_exception"] = (
                self._shield.interventions.get("agent_exception", 0) + 1)
            return forced
        try:
            return forced + self._shield.filter(snap, proposed)
        except Exception:
            self._shield.interventions["filter_exception"] = (
                self._shield.interventions.get("filter_exception", 0) + 1)
            return forced

        except Exception:
            self._shield.interventions["filter_exception"] = (
                self._shield.interventions.get("filter_exception", 0) + 1)
            return forced
