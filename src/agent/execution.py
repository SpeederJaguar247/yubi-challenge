"""CP5 execution: turn quote plans into latency-aware, shielded actions."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Deque, Dict, List, Sequence

import numpy as np

from src.agent.config import Config, build_risk_params
from src.agent.invariants import InvariantShield, ShieldedAgent
from src.agent.quoter import LadderRung, QuotePlan, QuotingEngine
from src.agent.signals import SignalEngine
from src.engine.types import (
    Action,
    Cancel,
    ExchangeParams,
    Fill,
    Order,
    Place,
    Print,
    Side,
    Snapshot,
    TIF,
)


@dataclass(slots=True)
class _TrackedOrder:
    """Local order view used only for quote hysteresis."""

    side: Side
    price: int
    qty: int
    cancel_requested: bool = False


class ExecutionEngine:
    """Generate orders from quote plans while preserving queue priority and risk limits.

    Resting orders are held inside the configured deadband; once outside it they are
    canceled and replacements wait until the cancellation has crossed the one-tick
    latency boundary. Amend actions are intentionally avoided because fills can race
    with delayed amendments.
    """

    def __init__(
        self,
        exchange: ExchangeParams,
        id_source: Callable[[], int],
        rng: np.random.Generator,
        owner_id: int = 0,
        config: Config | None = None,
    ) -> None:
        self.owner_id = owner_id
        self.exchange = exchange
        self.config = config or Config()
        self.id_source = id_source
        self.signals = SignalEngine(owner_id, self.config, rng=rng)
        self.quoter = QuotingEngine(exchange, self.config, self.signals)
        self.shield: InvariantShield | None = None
        self._orders: Dict[int, _TrackedOrder] = {}
        self._inventory_history: Deque[int] = deque(
            maxlen=self.config.drift_window_ticks + 1
        )
        self._message_count = 0
        self._fill_count = 0
        self._prev_micro: float | None = None

    def on_tick(
        self,
        snap: Snapshot,
        own_fills: Sequence[Fill],
        public_prints: Sequence[Print],
    ) -> Sequence[Action]:
        if self.shield is None:
            raise RuntimeError("ExecutionEngine must be connected to its InvariantShield")

        prev_micro = self._prev_micro
        self.signals.on_tick(snap, public_prints, own_fills)
        micro = self.signals.last_microprice
        if micro is not None:
            self._prev_micro = micro
        self._sync_orders()
        self._record_fills(own_fills)

        inventory = self.shield.position
        self._inventory_history.append(inventory)
        actions: List[Action] = []

        if self.shield.halted:
            if self._orders:
                return actions
            action = self._terminal_ioc(snap, inventory, micro)
            if action is not None:
                actions.append(action)
            self._message_count += len(actions)
            return actions

        if snap.tick >= self.exchange.horizon_ticks - 1:
            return actions

        terminal_start = int(
            math.floor(
                self.exchange.horizon_ticks
                * (1.0 - self.config.unwind_start_fraction)
            )
        )
        if snap.tick >= terminal_start:
            if self._cancel_orders(actions):
                self._message_count += len(actions)
                return actions
            action = self._terminal_ioc(snap, inventory, micro)
            if action is not None:
                actions.append(action)
            self._message_count += len(actions)
            return actions

        bid_room = max(0, self.exchange.q_max - self.shield.worst_long)
        ask_room = max(0, self.exchange.q_max + self.shield.worst_short)
        drift = self._inventory_drift()
        drift_limit = (
            self.config.inventory_drift_multiplier
            * math.sqrt(self.config.drift_window_ticks)
            * max(float(self.exchange.lot_size), self.signals.avg_fill_qty)
        )
        pause_bid = self.config.enable_drift_brake and drift > drift_limit
        pause_ask = self.config.enable_drift_brake and drift < -drift_limit
        otr_util = (
            self._message_count
            / max(1, self._fill_count)
            / self.config.otr_max
        )
        reentry_active = self.shield.reentry_left > 0
        self.quoter.unwind_jitter = self.signals.instance_jitter
        plan = self.quoter.compute_plan(
            snap,
            inventory=inventory,
            bid_room=bid_room,
            ask_room=ask_room,
            otr_util=otr_util,
            reentry_active=reentry_active,
            pause_bid=pause_bid,
            pause_ask=pause_ask,
            prev_micro=prev_micro,
        )
        if plan.snipe_side is not None and plan.snipe_qty > 0:
            action = self._place(
                plan.snipe_side,
                plan.snipe_price,
                plan.snipe_qty,
                TIF.IOC,
                snap,
            )
            actions.append(action)

        self._reconcile_side(
            Side.BID, plan.bid_rungs, plan.deadband_ticks, snap, actions
        )
        self._reconcile_side(
            Side.ASK, plan.ask_rungs, plan.deadband_ticks, snap, actions
        )
        actions = self._protect_terminal_ioc_budget(actions)
        self._message_count += len(actions)
        return actions

    def _protect_terminal_ioc_budget(
        self,
        actions: List[Action],
    ) -> List[Action]:
        """Reserve OTR capacity for outstanding cancels and one terminal flatten IOC."""
        if self.shield is None:
            raise RuntimeError("ExecutionEngine must be connected to its InvariantShield")
        capacity = self.config.otr_max * max(1, self.shield._fill_events)
        remaining = max(0, math.floor(capacity - self.shield._msgs))
        live_orders = self.shield.live_orders()
        placement_budget = max(0, remaining - len(live_orders) - 1)
        protected: List[Action] = []
        for action in actions:
            if isinstance(action, Cancel):
                if action.oid in live_orders:
                    protected.append(action)
                continue
            if isinstance(action, Place):
                cost = 1 if action.order.tif is TIF.IOC else 1 + 1
                if placement_budget >= cost:
                    protected.append(action)
                    placement_budget -= cost
        return protected

    def _record_fills(self, own_fills: Sequence[Fill]) -> None:
        for fill in own_fills:
            self._fill_count += 1
            for oid in (fill.aggressor_order_id, fill.resting_order_id):
                tracked = self._orders.get(oid)
                if tracked is None:
                    continue
                tracked.qty -= fill.qty
                if tracked.qty <= 0:
                    self._orders.pop(oid, None)
                    self.signals.remove_resting_order(oid)

    def _sync_orders(self) -> None:
        if self.shield is None:
            return
        live = self.shield.live_orders()
        for oid in tuple(self._orders):
            state = live.get(oid)
            if state is None:
                self._orders.pop(oid, None)
                self.signals.remove_resting_order(oid)
                continue
            side, price, qty = state
            tracked = self._orders[oid]
            tracked.side = side
            tracked.price = price
            tracked.qty = qty

    def _inventory_drift(self) -> float:
        if len(self._inventory_history) <= self.config.drift_window_ticks:
            return float(0)
        return float(self._inventory_history[-1] - self._inventory_history[0])

    def _cancel_orders(self, actions: List[Action]) -> bool:
        emitted = False
        for oid, tracked in self._orders.items():
            if tracked.cancel_requested:
                continue
            actions.append(Cancel(oid))
            tracked.cancel_requested = True
            self.signals.remove_resting_order(oid)
            emitted = True
        return emitted

    def _reconcile_side(
        self,
        side: Side,
        rungs: Sequence[LadderRung],
        deadband_ticks: int,
        snap: Snapshot,
        actions: List[Action],
    ) -> None:
        active = [
            (oid, order)
            for oid, order in self._orders.items()
            if order.side is side and not order.cancel_requested
        ]
        if not rungs:
            self._cancel_side(active, actions)
            return

        desired_price = rungs[0].price
        if active:
            current_touch = (
                max(order.price for _, order in active)
                if side is Side.BID
                else min(order.price for _, order in active)
            )
            if abs(desired_price - current_touch) <= deadband_ticks:
                return
            self._cancel_side(active, actions)
            return

        for rung in rungs:
            if rung.qty <= 0:
                continue
            actions.append(self._place(side, rung.price, rung.qty, TIF.GTC, snap))

    def _cancel_side(
        self,
        active: Sequence[tuple[int, _TrackedOrder]],
        actions: List[Action],
    ) -> None:
        for oid, tracked in active:
            actions.append(Cancel(oid))
            tracked.cancel_requested = True
            self.signals.remove_resting_order(oid)

    def _place(
        self,
        side: Side,
        price: int,
        qty: int,
        tif: TIF,
        snap: Snapshot,
    ) -> Place:
        oid = self.id_source()
        order = Order(
            oid=oid,
            side=side,
            price=price,
            qty=qty,
            tif=tif,
            ts=snap.tick,
        )
        if tif is TIF.GTC:
            self._orders[oid] = _TrackedOrder(side, price, qty)
            self.signals.register_resting_order(oid, side, price, qty, snap)
        return Place(order)

    def _terminal_ioc(
        self,
        snap: Snapshot,
        inventory: int,
        micro: float | None,
    ) -> Place | None:
        """Flatten current inventory with an IOC limit bounded around microprice."""
        if micro is None:
            return None
        if inventory > 0:
            qty = inventory - inventory % self.exchange.lot_size
            limit_px = math.ceil(micro - self.config.flatten_slippage_ticks)
            if qty > 0 and limit_px > 0:
                return self._place(
                    Side.ASK, limit_px, qty, TIF.IOC, snap
                )
        elif inventory < 0:
            short_qty = -inventory
            qty = short_qty - short_qty % self.exchange.lot_size
            limit_px = math.floor(micro + self.config.flatten_slippage_ticks)
            if qty > 0 and limit_px > 0:
                return self._place(
                    Side.BID, limit_px, qty, TIF.IOC, snap
                )
        return None


def build_shielded_agent(
    exchange: ExchangeParams,
    id_source: Callable[[], int],
    rng: np.random.Generator,
    owner_id: int = 0,
    config: Config | None = None,
) -> ShieldedAgent:
    """Build the complete strategy and make the invariant shield its output boundary."""
    cfg = config or Config()
    inner = ExecutionEngine(exchange, id_source, rng, owner_id, cfg)
    shield = InvariantShield(build_risk_params(exchange, cfg), owner_id)
    inner.shield = shield
    return ShieldedAgent(inner, shield)
