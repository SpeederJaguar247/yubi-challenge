from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Protocol, Sequence, Tuple
import numpy as np

from src.engine.lob import FillEvent, OrderType, Side

@dataclass(frozen=True)
class BotAction:
    kind: str
    side: Side = Side.BUY
    order_type: OrderType = OrderType.GTC
    price: float = 0.0
    qty: float = 0.0
    target_order_id: int = -1

@dataclass(frozen=True)
class MarketView:
    tick: int
    total_ticks: int
    tick_size: float
    lot_size: float
    q_max: float
    fair_value: float
    best_bid: float
    best_ask: float
    bid_depth: float
    ask_depth: float

class AdversaryBot(Protocol):
    agent_id: int
    def on_fill(self, fill: FillEvent) -> None: ...
    def act(self, view: MarketView) -> List[BotAction]: ...

def _snap_down(price: float, tick_size: float) -> float:
    return round(np.floor(price / tick_size + 1e-9) * tick_size, 10)

def _snap_up(price: float, tick_size: float) -> float:
    return round(np.ceil(price / tick_size - 1e-9) * tick_size, 10)

@dataclass
class BaseBot:
    agent_id: int
    rng: np.random.Generator
    inventory: float = 0.0
    cash: float = 0.0
    resting: List[Tuple[int, Side, float, float]] = field(default_factory=list)

    def register_resting(self, order_id: int, side: Side, price: float, qty: float) -> None:
        self.resting.append((order_id, side, price, qty))

    def on_fill(self, fill: FillEvent) -> None:
        if fill.buyer_id == self.agent_id:
            self.inventory += fill.qty
            self.cash -= fill.price * fill.qty
        elif fill.seller_id == self.agent_id:
            self.inventory -= fill.qty
            self.cash += fill.price * fill.qty
        updated: List[Tuple[int, Side, float, float]] = []
        for oid, side, px, rem in self.resting:
            if oid == fill.resting_order_id:
                new_rem = rem - fill.qty
                if new_rem > 1e-9:
                    updated.append((oid, side, px, new_rem))
            else:
                updated.append((oid, side, px, rem))
        self.resting = updated

    def _cancel_all(self) -> List[BotAction]:
        actions = [BotAction(kind="cancel", target_order_id=oid) for oid, _, _, _ in self.resting]
        self.resting.clear()
        return actions

@dataclass
class NaiveMM(BaseBot):
    half_spread_ticks: int = 2
    quote_lots: int = 2

    def act(self, view: MarketView) -> List[BotAction]:
        actions = self._cancel_all()
        qty = float(round(self.quote_lots * view.lot_size))
        bid_px = _snap_down(view.fair_value - self.half_spread_ticks * view.tick_size, view.tick_size)
        ask_px = _snap_up(view.fair_value + self.half_spread_ticks * view.tick_size, view.tick_size)
        if bid_px > 0 and self.inventory + qty <= view.q_max:
            actions.append(BotAction("submit", Side.BUY, OrderType.GTC, bid_px, qty))
        if ask_px > bid_px and self.inventory - qty >= -view.q_max:
            actions.append(BotAction("submit", Side.SELL, OrderType.GTC, ask_px, qty))
        return actions

@dataclass
class NoiseTrader(BaseBot):
    arrival_prob: float = 0.65
    aggressive_prob: float = 0.45
    max_lots: int = 3

    def act(self, view: MarketView) -> List[BotAction]:
        actions = self._cancel_all()
        if self.rng.random() > self.arrival_prob:
            return actions
        side = Side.BUY if self.rng.random() < 0.5 else Side.SELL
        qty = float(round(int(self.rng.integers(1, self.max_lots + 1)) * view.lot_size))
        is_agg = self.rng.random() < self.aggressive_prob
        if side is Side.BUY:
            if is_agg and view.best_ask > 0:
                px = _snap_up(view.best_ask + view.tick_size, view.tick_size)
                actions.append(BotAction("submit", Side.BUY, OrderType.IOC, px, qty))
            else:
                offset = int(self.rng.integers(1, 4))
                px = _snap_down(view.fair_value - offset * view.tick_size, view.tick_size)
                if px > 0:
                    actions.append(BotAction("submit", Side.BUY, OrderType.GTC, px, qty))
        else:
            if is_agg and view.best_bid > 0:
                px = _snap_down(view.best_bid - view.tick_size, view.tick_size)
                if px > 0:
                    actions.append(BotAction("submit", Side.SELL, OrderType.IOC, px, qty))
            else:
                offset = int(self.rng.integers(1, 4))
                px = _snap_up(view.fair_value + offset * view.tick_size, view.tick_size)
                actions.append(BotAction("submit", Side.SELL, OrderType.GTC, px, qty))
        return actions

@dataclass
class PennyJumper(BaseBot):
    quote_lots: int = 1
    min_edge_ticks: int = 1

    def act(self, view: MarketView) -> List[BotAction]:
        actions = self._cancel_all()
        qty = float(round(self.quote_lots * view.lot_size))
        fv_bid_cap = _snap_down(view.fair_value - self.min_edge_ticks * view.tick_size, view.tick_size)
        fv_ask_floor = _snap_up(view.fair_value + self.min_edge_ticks * view.tick_size, view.tick_size)
        if view.best_bid > 0 and self.inventory + qty <= view.q_max:
            jump_bid = round(view.best_bid + view.tick_size, 10)
            if jump_bid <= fv_bid_cap:
                actions.append(BotAction("submit", Side.BUY, OrderType.GTC, jump_bid, qty))
        if view.best_ask > 0 and self.inventory - qty >= -view.q_max:
            jump_ask = round(view.best_ask - view.tick_size, 10)
            if jump_ask >= fv_ask_floor and jump_ask > 0:
                actions.append(BotAction("submit", Side.SELL, OrderType.GTC, jump_ask, qty))
        return actions

@dataclass
class SleeperWhale(BaseBot):
    trigger_tick: int = 60
    dump_lots: int = 18
    sweep_depth_ticks: int = 6
    dump_side: Side = Side.SELL
    _fired: bool = field(default=False, init=False)

    def act(self, view: MarketView) -> List[BotAction]:
        if self._fired or view.tick < self.trigger_tick:
            return []
        self._fired = True
        qty = float(round(self.dump_lots * view.lot_size))
        if self.dump_side is Side.SELL:
            anchor = view.best_bid if view.best_bid > 0 else view.fair_value
            px = max(view.tick_size, _snap_down(anchor - self.sweep_depth_ticks * view.tick_size, view.tick_size))
            return [BotAction("submit", Side.SELL, OrderType.IOC, px, qty)]
        anchor = view.best_ask if view.best_ask > 0 else view.fair_value
        px = _snap_up(anchor + self.sweep_depth_ticks * view.tick_size, view.tick_size)
        return [BotAction("submit", Side.BUY, OrderType.IOC, px, qty)]

@dataclass
class LatencyArb(BaseBot):
    snipe_lots: int = 3
    min_mispricing_ticks: int = 1

    def act(self, view: MarketView) -> List[BotAction]:
        edge_min = self.min_mispricing_ticks * view.tick_size
        qty = float(round(self.snipe_lots * view.lot_size))
        actions: List[BotAction] = []
        if view.best_ask > 0 and (view.fair_value - view.best_ask) >= edge_min:
            actions.append(BotAction("submit", Side.BUY, OrderType.IOC, view.best_ask, qty))
        if view.best_bid > 0 and (view.best_bid - view.fair_value) >= edge_min:
            actions.append(BotAction("submit", Side.SELL, OrderType.IOC, view.best_bid, qty))
        return actions

def build_default_adversaries(rng: np.random.Generator, total_ticks: int) -> Sequence[BaseBot]:
    seeds = rng.integers(0, 2**31 - 1, size=5)
    shock_tick = int(rng.integers(max(30, total_ticks // 4), max(35, (3 * total_ticks) // 4)))
    dump_side = Side.SELL if rng.random() < 0.5 else Side.BUY
    return [
        NaiveMM(agent_id=1, rng=np.random.default_rng(int(seeds[0]))),
        NoiseTrader(agent_id=2, rng=np.random.default_rng(int(seeds[1]))),
        PennyJumper(agent_id=3, rng=np.random.default_rng(int(seeds[2]))),
        SleeperWhale(agent_id=4, rng=np.random.default_rng(int(seeds[3])),
                     trigger_tick=shock_tick, dump_side=dump_side),
        LatencyArb(agent_id=5, rng=np.random.default_rng(int(seeds[4]))),
    ]
