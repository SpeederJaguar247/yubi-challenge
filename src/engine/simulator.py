"""
src/engine/simulator.py -- Deterministic multi-agent LOB simulator (CP2b, SPEC §11).

Implements:
  - Fixed 5-step per-tick event order with 1-tick agent action latency
  - Seeded arrival permutation for same-tick actions (FIFO tie-break)
  - Latent fair-value random walk with Poisson/Bernoulli jumps (SimParams)
  - Single global monotonic id_source() passed to agents/bots
  - Strict float <-> integer-tick/lot and lob.Side <-> types.Side boundary conversion
  - ValueError breach counting, owner-checked cancels/amends, per-fill fees, MtM close
  - TrivialFixedSpreadAgent walking skeleton
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from src.adversaries.bots import BaseBot, BotAction, MarketView, build_default_adversaries
from src.agent.interface import Agent
from src.engine.lob import (
    FillEvent,
    LimitOrderBook,
    Order as LobOrder,
    OrderType as LobOrderType,
    Side as LobSide,
    TradePrint,
)
from src.engine.types import (
    Action,
    Amend,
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

_ROUND_TOL = 1e-9

@dataclass(frozen=True, slots=True)
class SimParams:
    """Declared latent price process & simulation parameters (SPEC §11)."""
    initial_fv_ticks: int = 200
    drift_ticks: float = 0.0
    vol_ticks: float = 0.6
    jump_prob: float = 0.03
    jump_std_ticks: float = 4.0
    min_fv_ticks: int = 10

@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Summary metrics returned at round completion (ticks & cash units)."""
    seed: int
    total_ticks: int
    agent_cash_ticks: float
    agent_inventory: int
    agent_mtm_pnl_ticks: float
    agent_fees_ticks: float
    agent_fills: int
    agent_messages: int
    agent_otr: float
    agent_breaches: int
    naive_mtm_pnl_ticks: float
    naive_inventory: int
    final_mid_ticks: float
    rejected_actions: int = 0
    bot_errors: int = 0

class MonotonicIdSource:
    """Single global monotonic order_id issuer shared by simulator and agent."""
    def __init__(self, start: int = 1) -> None:
        self._next = int(start)

    def issued(self, oid: int) -> bool:
        return 0 < oid < self._next

    def __call__(self) -> int:
        oid = self._next
        self._next += 1
        return oid

@dataclass
class TrivialFixedSpreadAgent:
    """Walking-skeleton market maker using integer ticks/lots (SPEC CP2b)."""
    owner_id: int
    exchange: ExchangeParams
    id_source: Callable[[], int]
    half_spread_ticks: int = 2
    quote_lots: int = 1
    inventory: int = 0
    _resting_oids: List[int] = field(default_factory=list)
    _out_buy: int = 0
    _out_sell: int = 0

    def on_tick(
        self,
        snap: Snapshot,
        own_fills: Sequence[Fill],
        public_prints: Sequence[Print],
    ) -> Sequence[Action]:
        for f in own_fills:
            if f.buyer_id == self.owner_id:
                self.inventory += f.qty
            elif f.seller_id == self.owner_id:
                self.inventory -= f.qty

        old_buy, old_sell = self._out_buy, self._out_sell
        self._out_buy = self._out_sell = 0
        actions: List[Action] = [Cancel(oid=oid) for oid in self._resting_oids]
        self._resting_oids.clear()

        if snap.bid_px and snap.ask_px:
            mid = (snap.bid_px[0] + snap.ask_px[0]) // 2
        elif snap.bid_px:
            mid = snap.bid_px[0] + self.half_spread_ticks
        elif snap.ask_px:
            mid = max(1, snap.ask_px[0] - self.half_spread_ticks)
        else:
            return actions

        bid_px = mid - self.half_spread_ticks
        ask_px = mid + self.half_spread_ticks
        qty = self.quote_lots * self.exchange.lot_size

        if bid_px > 0 and self.inventory + old_buy + qty <= self.exchange.q_max:
            self._out_buy = qty
            oid_b = self.id_source()
            self._resting_oids.append(oid_b)
            actions.append(
                Place(Order(oid=oid_b, side=Side.BID, price=bid_px, qty=qty, tif=TIF.GTC, ts=snap.tick))
            )

        if ask_px > bid_px and self.inventory - old_sell - qty >= -self.exchange.q_max:
            self._out_sell = qty
            oid_a = self.id_source()
            self._resting_oids.append(oid_a)
            actions.append(
                Place(Order(oid=oid_a, side=Side.ASK, price=ask_px, qty=qty, tif=TIF.GTC, ts=snap.tick))
            )
        return actions

class Simulator:
    """Orchestrates LimitOrderBook, adversary bots, and the Agent per SPEC §11."""

    def __init__(
        self,
        exchange: ExchangeParams,
        sim_params: SimParams,
        seed: int,
        agent_factory: Callable[[ExchangeParams, Callable[[], int], np.random.Generator], Agent],
        bots: Optional[Sequence[BaseBot]] = None,
    ) -> None:
        self.exchange = exchange
        self.sim_params = sim_params
        self.seed = int(seed)
        self.root_rng = np.random.default_rng(self.seed)

        child_seeds = self.root_rng.integers(0, 2**31 - 1, size=4)
        self._fv_rng = np.random.default_rng(int(child_seeds[0]))
        self._perm_rng = np.random.default_rng(int(child_seeds[1]))
        self._bots_rng = np.random.default_rng(int(child_seeds[2]))
        self._agent_rng = np.random.default_rng(int(child_seeds[3]))

        self.id_source = MonotonicIdSource(start=1)
        self.lob = LimitOrderBook(exchange.tick_size)
        self.bots: List[BaseBot] = list(
            bots if bots is not None else build_default_adversaries(self._bots_rng, exchange.horizon_ticks)
        )
        self.agent: Agent = agent_factory(exchange, self.id_source, self._agent_rng)

        # Ledger & ownership state
        self._order_owner: Dict[int, int] = {}
        self._pending_agent_actions: List[Action] = []
        self._pending_agent_fills: List[Fill] = []

        self.agent_cash_ticks: float = 0.0
        self.agent_inventory: int = 0
        self.agent_fees_ticks: float = 0.0
        self.agent_fills_count: int = 0
        self.agent_messages: int = 0
        self.agent_breaches: int = 0
        self.rejected_actions: int = 0
        self.bot_errors: int = 0
        self.last_mid_ticks: float = float(sim_params.initial_fv_ticks)

    # ------------------------------------------------------------------
    # Boundary Conversion Helpers (float <-> integer ticks/lots)
    # ------------------------------------------------------------------
    def _px_to_ticks(self, price: float) -> int:
        return int(round(price / self.exchange.tick_size + _ROUND_TOL))

    def _ticks_to_px(self, ticks: int) -> float:
        return round(ticks * self.exchange.tick_size, 10)

    def _qty_to_lots(self, qty: float) -> int:
        return int(round(qty + _ROUND_TOL))

    @staticmethod
    def _to_lob_side(side: Side) -> LobSide:
        return LobSide.BUY if side is Side.BID else LobSide.SELL

    @staticmethod
    def _to_agent_side(side: LobSide) -> Side:
        return Side.BID if side is LobSide.BUY else Side.ASK

    @staticmethod
    def _to_lob_tif(tif: TIF) -> LobOrderType:
        return LobOrderType.GTC if tif is TIF.GTC else LobOrderType.IOC

    def _convert_fill(self, f: FillEvent) -> Fill:
        return Fill(
            tick=f.tick,
            price=self._px_to_ticks(f.price),
            qty=self._qty_to_lots(f.qty),
            aggressor_side=self._to_agent_side(f.aggressor_side),
            aggressor_order_id=f.aggressor_order_id,
            resting_order_id=f.resting_order_id,
            buyer_id=f.buyer_id,
            seller_id=f.seller_id,
        )

    def _convert_print(self, p: TradePrint) -> Print:
        return Print(
            tick=p.tick,
            price=self._px_to_ticks(p.price),
            qty=self._qty_to_lots(p.qty),
            aggressor_side=self._to_agent_side(p.aggressor_side),
            buyer_id=p.buyer_id,
            seller_id=p.seller_id,
        )

    def _build_snapshot(self, tick: int) -> Snapshot:
        b_px, b_qty, a_px, a_qty = self.lob.depth(self.exchange.book_depth)
        return Snapshot(
            tick=tick,
            bid_px=tuple(self._px_to_ticks(p) for p in b_px),
            bid_qty=tuple(self._qty_to_lots(q) for q in b_qty),
            ask_px=tuple(self._px_to_ticks(p) for p in a_px),
            ask_qty=tuple(self._qty_to_lots(q) for q in a_qty),
        )

    # ------------------------------------------------------------------
    def _step_fair_value(self, fv_ticks: float) -> float:
        sp = self.sim_params
        shock = float(self._fv_rng.normal(sp.drift_ticks, sp.vol_ticks))
        if self._fv_rng.random() < sp.jump_prob:
            shock += float(self._fv_rng.normal(0.0, sp.jump_std_ticks))
        return max(float(sp.min_fv_ticks), fv_ticks + shock)

    def _route_fills(self, fills: Sequence[FillEvent]) -> None:
        aid = self.agent.owner_id
        for f in fills:
            for b in self.bots:
                b.on_fill(f)
            if f.buyer_id == aid or f.seller_id == aid:
                af = self._convert_fill(f)
                self._pending_agent_fills.append(af)
                self.agent_fills_count += 1
                fee_cost = self.exchange.fee_ticks * af.qty
                self.agent_fees_ticks += fee_cost
                if af.buyer_id == aid:
                    self.agent_inventory += af.qty
                    self.agent_cash_ticks -= (af.price * af.qty) + fee_cost
                else:
                    self.agent_inventory -= af.qty
                    self.agent_cash_ticks += (af.price * af.qty) - fee_cost
                if abs(self.agent_inventory) > self.exchange.q_max:
                    self.agent_breaches += 1

    def _execute_bot_action(self, bot: BaseBot, act: BotAction, tick: int) -> None:
        if act.kind == "cancel":
            if self._order_owner.get(act.target_order_id) == bot.agent_id:
                self.lob.cancel(act.target_order_id)
            return
        oid = self.id_source()
        self._order_owner[oid] = bot.agent_id
        lob_order = LobOrder(
            order_id=oid,
            agent_id=bot.agent_id,
            side=act.side,
            order_type=act.order_type,
            price=act.price,
            qty=act.qty,
            ts_tick=tick,
        )
        try:
            fills = self.lob.submit(lob_order)
        except ValueError:
            self._order_owner.pop(oid, None)
            self.bot_errors += 1
            return
        if act.order_type is LobOrderType.GTC:
            filled_qty = sum(f.qty for f in fills)
            rem_qty = act.qty - filled_qty
            if rem_qty > _ROUND_TOL and oid in self.lob._live:
                bot.register_resting(oid, act.side, act.price, rem_qty)
        self._route_fills(fills)

    def _execute_agent_action(self, act: Action, tick: int) -> None:
        aid = self.agent.owner_id
        self.agent_messages += 1
        try:
            if isinstance(act, Cancel):
                if self._order_owner.get(act.oid) != aid:
                    self.agent_breaches += 1
                    return
                if not self.lob.cancel(act.oid):
                    self.rejected_actions += 1
            elif isinstance(act, Amend):
                if self._order_owner.get(act.oid) != aid:
                    self.agent_breaches += 1
                    return
                if act.oid not in self.lob._live:
                    self.rejected_actions += 1
                    return
                if not self.lob.reduce(act.oid, float(act.new_qty)):
                    self.rejected_actions += 1
            elif isinstance(act, Place):
                o = act.order
                if not (isinstance(o, Order) and isinstance(o.side, Side) and isinstance(o.tif, TIF)
                        and all(type(v) is int for v in (o.oid, o.price, o.qty))
                        and self.id_source.issued(o.oid)
                        and o.oid not in self._order_owner):
                    self.agent_breaches += 1
                    return
                self._order_owner[o.oid] = aid
                lob_order = LobOrder(
                    order_id=o.oid,
                    agent_id=aid,
                    side=self._to_lob_side(o.side),
                    order_type=self._to_lob_tif(o.tif),
                    price=self._ticks_to_px(o.price),
                    qty=float(o.qty),
                    ts_tick=tick,
                )
                fills = self.lob.submit(lob_order)
                self._route_fills(fills)
            else:
                self.agent_breaches += 1
        except (ValueError, TypeError, AttributeError):
            self.agent_breaches += 1
    # ------------------------------------------------------------------
    def run(self) -> RunMetrics:
        fv_ticks = float(self.sim_params.initial_fv_ticks)
        horizon = self.exchange.horizon_ticks
        q_max_float = float(self.exchange.q_max)
        lot_float = float(self.exchange.lot_size)
        for t in range(horizon):
            if t > 0:
                fv_ticks = self._step_fair_value(fv_ticks)
            fv_price = round(fv_ticks * self.exchange.tick_size, 10)
            # Step 1: Bots generate actions against current book
            b_bid, b_ask, b_dep, a_dep = self.lob.top_of_book()
            view = MarketView(
                tick=t,
                total_ticks=horizon,
                tick_size=self.exchange.tick_size,
                lot_size=lot_float,
                q_max=q_max_float,
                fair_value=fv_price,
                best_bid=b_bid,
                best_ask=b_ask,
                bid_depth=b_dep,
                ask_depth=a_dep,
            )
            arrival_queue: List[Tuple[str, object, object]] = []
            for bot in self.bots:
                for b_act in bot.act(view):
                    arrival_queue.append(("bot", bot, b_act))
            # Include agent actions submitted on tick t-1 (1-tick latency)
            for a_act in self._pending_agent_actions:
                arrival_queue.append(("agent", None, a_act))
            self._pending_agent_actions.clear()
            # Step 2: Seeded random arrival permutation (FIFO tie-break)
            if len(arrival_queue) > 1:
                perm = self._perm_rng.permutation(len(arrival_queue))
                arrival_queue = [arrival_queue[int(idx)] for idx in perm]
            for kind, owner, act in arrival_queue:
                if kind == "bot":
                    self._execute_bot_action(owner, act, t)  # type: ignore[arg-type]
                else:
                    self._execute_agent_action(act, t)  # type: ignore[arg-type]
            # Step 3: Drain TradePrints and publish Snapshot
            raw_prints = self.lob.drain_trade_prints()
            public_prints = [self._convert_print(p) for p in raw_prints]
            snap = self._build_snapshot(t)
            if snap.bid_px and snap.ask_px:
                self.last_mid_ticks = 0.5 * (snap.bid_px[0] + snap.ask_px[0])
            elif snap.bid_px:
                self.last_mid_ticks = float(snap.bid_px[0])
            elif snap.ask_px:
                self.last_mid_ticks = float(snap.ask_px[0])
            else:
                self.last_mid_ticks = fv_ticks
            # Step 4: Agent receives (snapshot, own_fills, public_prints) -> returns actions
            own_fills = list(self._pending_agent_fills)
            self._pending_agent_fills.clear()
            next_actions = list(self.agent.on_tick(snap, own_fills, public_prints))
            # Step 5: Staged for tick t+1 execution (1-tick latency)
            self._pending_agent_actions = next_actions
        # Mark-to-mid settlement at round close
        agent_mtm = self.agent_cash_ticks + self.agent_inventory * self.last_mid_ticks
        naive_bot = next((b for b in self.bots if b.agent_id == 1), None)
        if naive_bot is not None:
            naive_cash_ticks = naive_bot.cash / self.exchange.tick_size
            naive_inv = self._qty_to_lots(naive_bot.inventory)
            naive_mtm = naive_cash_ticks + naive_inv * self.last_mid_ticks
        else:
            naive_mtm = 0.0
            naive_inv = 0
        otr = self.agent_messages / max(1, self.agent_fills_count)
        return RunMetrics(
            seed=self.seed,
            total_ticks=horizon,
            agent_cash_ticks=self.agent_cash_ticks,
            agent_inventory=self.agent_inventory,
            agent_mtm_pnl_ticks=agent_mtm,
            agent_fees_ticks=self.agent_fees_ticks,
            agent_fills=self.agent_fills_count,
            agent_messages=self.agent_messages,
            agent_otr=otr,
            agent_breaches=self.agent_breaches,
            naive_mtm_pnl_ticks=naive_mtm,
            naive_inventory=naive_inv,
            final_mid_ticks=self.last_mid_ticks,
            rejected_actions=self.rejected_actions,
            bot_errors=self.bot_errors,
        )
