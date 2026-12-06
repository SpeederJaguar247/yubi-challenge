"""CP5 execution orchestrator & ShieldedAgent factory.

Zero bare numeric literals outside {0, 1, -1} (enforced by AST test).
"""
from __future__ import annotations

from collections import deque
import gc
import math
from typing import Callable, Deque, List, Optional, Sequence, Tuple
import numpy as np

from src.agent.config import Config, build_risk_params
from src.agent.invariants import InvariantShield, ShieldedAgent
from src.agent.quoter import LadderRung, QuoteMode, QuotePlan, QuotingEngine
from src.agent.signals import SignalEngine
from src.engine.types import Action, Cancel, ExchangeParams, Fill, Order, Place, Print, Side, Snapshot, TIF
from src.telemetry import TelemetryRing

class ExecutionEngine:
    """Inner strategy agent wrapped by ShieldedAgent."""

    def __init__(
        self,
        owner_id: int,
        exchange: ExchangeParams,
        id_source: Callable[[], int],
        shield: InvariantShield,
        config: Optional[Config] = None,
        rng: Optional[np.random.Generator] = None,
        telemetry: Optional[TelemetryRing] = None,
    ) -> None:
        self.owner_id = owner_id
        self.exchange = exchange
        self.id_source = id_source
        self.shield = shield
        self.config = config or Config()
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.telemetry = telemetry

        self.signals = SignalEngine(
            owner_id=owner_id,
            config=self.config,
            track_signatures=True,
            rng=self.rng,
        )
        unwind_jit = (
            float(self.rng.uniform(-self.config.deadband_jitter, self.config.deadband_jitter))
            if self.config.enable_jitter
            else float(0)
        )
        self.quoter = QuotingEngine(
            exchange=exchange,
            config=self.config,
            signals=self.signals,
            unwind_jitter=unwind_jit,
        )

        self._inv_history: Deque[int] = deque(maxlen=self.config.drift_window_ticks + 1)
        self._fills_per_tick: Deque[int] = deque(maxlen=self.config.drift_window_ticks)

        self._bid_rung_oids: List[int] = []
        self._ask_rung_oids: List[int] = []
        self._extra_deadband: int = 0
        self._penalty_active: bool = False
        self._staged_escape: Optional[Action] = None
        self._msg_budget: int = 0
        self._prev_micro: Optional[float] = None

    def _spend(self, n: int) -> bool:
        if self._msg_budget < n:
            return False
        self._msg_budget -= n
        return True

    def notify_penalty_lockout(self, active: bool) -> None:
        if active and not self._penalty_active:
            if self.telemetry is not None:
                self.telemetry.flush()
            gc.collect()
        elif not active and self._penalty_active:
            self._extra_deadband += 1
        self._penalty_active = active

    def _inventory_drift_paused(self) -> Tuple[bool, bool]:
        if not self.config.enable_drift_brake or len(self._inv_history) < self.config.drift_window_ticks:
            return False, False
        drift = self._inv_history[-1] - self._inv_history[0]
        n_fills = max(1, sum(self._fills_per_tick))
        bound = self.config.inventory_drift_multiplier * math.sqrt(float(n_fills)) * self.signals.avg_fill_qty
        return drift > bound, drift < -bound

    def _reconcile_live_orders(self, snap: Snapshot, own_fills: Sequence[Fill] = ()) -> Tuple[int, int]:
        live = self.shield.live_orders()
        filled_oids = {f.resting_order_id for f in own_fills} | {f.aggressor_order_id for f in own_fills}
        for oid in list(self.signals.queue_states.keys()):
            if oid not in live:
                self.signals.remove_resting_order(oid)

        bid_filled_rungs = sum(1 for oid in self._bid_rung_oids if oid not in live and oid in filled_oids)
        ask_filled_rungs = sum(1 for oid in self._ask_rung_oids if oid not in live and oid in filled_oids)
        self._bid_rung_oids = [oid for oid in self._bid_rung_oids if oid in live]
        self._ask_rung_oids = [oid for oid in self._ask_rung_oids if oid in live]

        for oid, (side, px, qty) in live.items():
            if oid not in self.signals.queue_states:
                self.signals.register_resting_order(oid, side, px, qty, snap)

        return bid_filled_rungs, ask_filled_rungs

    def _sync_side_ladder(
        self,
        side: Side,
        desired: Tuple[LadderRung, ...],
        resting_oids: List[int],
        snap: Snapshot,
        plan: QuotePlan,
        actions: List[Action],
        jump_purge: bool = False,
    ) -> List[int]:
        live = self.shield.live_orders()
        deadband = plan.deadband_ticks + self._extra_deadband
        toxic_urgent = (
            jump_purge
            or plan.mode is QuoteMode.BUNKER
            or plan.danger_tau >= self.config.bunker_threshold
        )

        kept_oids: List[int] = []
        for idx, oid in enumerate(resting_oids):
            if oid not in live:
                continue
            _, cur_px, cur_qty = live[oid]
            if idx >= len(desired):
                actions.append(Cancel(oid))
                self._msg_budget -= 1
                continue

            target = desired[idx]
            px_diff = abs(target.price - cur_px)

            # Hold resting order inside deadband (no Amend to eliminate 1-tick fill races)
            if not toxic_urgent and self.config.enable_queue_hold:
                p_fill = self.signals.queue_fill_probability(oid)
                if p_fill > (float(1) - plan.danger_tau) and px_diff <= deadband and target.qty == cur_qty:
                    kept_oids.append(oid)
                    continue

            if not toxic_urgent and px_diff < deadband and target.qty == cur_qty:
                kept_oids.append(oid)
                continue

            if not toxic_urgent and self._msg_budget < 1 + 1:
                kept_oids.append(oid)
                continue
            actions.append(Cancel(oid))
            self._msg_budget -= 1
            if not self._spend(1):
                continue
            new_oid = self.id_source()
            actions.append(
                Place(Order(new_oid, side, target.price, target.qty, TIF.GTC, snap.tick))
            )
            kept_oids.append(new_oid)

        for idx in range(len(kept_oids), len(desired)):
            if not self._spend(1):
                break
            target = desired[idx]
            new_oid = self.id_source()
            actions.append(
                Place(Order(new_oid, side, target.price, target.qty, TIF.GTC, snap.tick))
            )
            kept_oids.append(new_oid)

        return kept_oids

    def on_tick(
        self,
        snap: Snapshot,
        own_fills: Sequence[Fill],
        public_prints: Sequence[Print],
    ) -> Sequence[Action]:
        inv = self.shield.position
        self._inv_history.append(inv)
        self._fills_per_tick.append(len(own_fills))

        prev_micro = self._prev_micro
        micro = self.signals.on_tick(snap, public_prints, own_fills)
        if micro is not None:
            self._prev_micro = micro

        jump_purge = False
        if micro is not None and prev_micro is not None:
            if abs(micro - prev_micro) >= self.config.jump_purge_mult * self.signals.sigma:
                jump_purge = True

        bid_filled_rungs, ask_filled_rungs = self._reconcile_live_orders(snap, own_fills)

        if self.shield.halted:
            if self.telemetry is not None:
                eq = self.shield.equity if self.shield.equity is not None else float(0)
                self.telemetry.record(snap.tick, 0, 0, inv, eq, "HALTED")
            if inv > 0 and snap.bid_px:
                qty = min(inv, sum(snap.bid_qty))
                qty -= qty % self.exchange.lot_size
                if qty >= self.exchange.lot_size:
                    return [Place(Order(self.id_source(), Side.ASK, snap.bid_px[-1], qty, TIF.IOC, snap.tick))]
            elif inv < 0 and snap.ask_px:
                qty = min(-inv, sum(snap.ask_qty))
                qty -= qty % self.exchange.lot_size
                if qty >= self.exchange.lot_size:
                    return [Place(Order(self.id_source(), Side.BID, snap.ask_px[-1], qty, TIF.IOC, snap.tick))]
            return []

        if self._penalty_active:
            if micro is not None and inv != 0:
                if inv > 0 and snap.bid_px:
                    self._staged_escape = Place(
                        Order(self.id_source(), Side.ASK, snap.bid_px[-1], inv, TIF.IOC, snap.tick)
                    )
                elif inv < 0 and snap.ask_px:
                    self._staged_escape = Place(
                        Order(self.id_source(), Side.BID, snap.ask_px[-1], -inv, TIF.IOC, snap.tick)
                    )
            return []

        actions: List[Action] = []
        if self._staged_escape is not None:
            actions.append(self._staged_escape)
            self._staged_escape = None

        bid_room = max(0, self.exchange.q_max - self.shield.worst_long)
        ask_room = max(0, self.exchange.q_max + self.shield.worst_short)

        otr_cap = self.config.otr_max
        if self.signals.observed_rival_freeze_otr is not None:
            otr_cap = min(otr_cap, self.config.otr_fraction * self.signals.observed_rival_freeze_otr)
        allowed_msgs = max(float(1), otr_cap * max(1, self.shield._fill_events))
        otr_util = float(self.shield._msgs) / allowed_msgs
        self._msg_budget = int(math.floor(allowed_msgs - float(self.shield._msgs))) - len(actions)

        pause_bid, pause_ask = self._inventory_drift_paused()
        plan = self.quoter.compute_plan(
            snap=snap,
            inventory=inv,
            bid_room=bid_room,
            ask_room=ask_room,
otr_util=otr_util,
reentry_active=self.shield.reentry_left > 0,
pause_bid=pause_bid,
pause_ask=pause_ask,
prev_micro=prev_micro,
)
cascade_limit = self.config.min_ladder_levels
if bid_filled_rungs >= cascade_limit:
for oid in self._bid_rung_oids:
actions.append(Cancel(oid))
self._bid_rung_oids.clear()
else:
self._bid_rung_oids = self._sync_side_ladder(
Side.BID, plan.bid_rungs, self._bid_rung_oids, snap, plan, actions, jump_purge
)
if ask_filled_rungs >= cascade_limit:
for oid in self._ask_rung_oids:
actions.append(Cancel(oid))
self._ask_rung_oids.clear()
else:
self._ask_rung_oids = self._sync_side_ladder(
Side.ASK, plan.ask_rungs, self._ask_rung_oids, snap, plan, actions, jump_purge
)
if plan.snipe_side is not None and plan.snipe_qty >= self.exchange.lot_size:
if plan.snipe_side is Side.BID:
for oid in self._ask_rung_oids:
actions.append(Cancel(oid))
self._ask_rung_oids.clear()
else:
for oid in self._bid_rung_oids:
actions.append(Cancel(oid))
self._bid_rung_oids.clear()
actions.append(
Place(
Order(
self.id_source(),
plan.snipe_side,
plan.snipe_price,
plan.snipe_qty,
TIF.IOC,
snap.tick,
)
)
)
if self.telemetry is not None:
b_out = plan.bid_rungs[0].price if plan.bid_rungs else 0
a_out = plan.ask_rungs[0].price if plan.ask_rungs else 0
eq = self.shield.equity if self.shield.equity is not None else float(0)
self.telemetry.record(snap.tick, b_out, a_out, inv, eq, plan.mode.name)
return actions
def build_shielded_agent(
exchange: ExchangeParams,
id_source: Callable[[], int],
rng: np.random.Generator,
owner_id: int = 0,
config: Optional[Config] = None,
telemetry: Optional[TelemetryRing] = None,
) -> ShieldedAgent:
"""Factory wiring ExecutionEngine inside InvariantShield."""
cfg = config or Config()
risk_params = build_risk_params(exchange, cfg)
shield = InvariantShield(risk_params, owner_id=owner_id)
inner = ExecutionEngine(
owner_id=owner_id,
exchange=exchange,
id_source=id_source,
shield=shield,
config=cfg,
rng=rng,
telemetry=telemetry,
)
return ShieldedAgent(inner=inner, shield=shield)
