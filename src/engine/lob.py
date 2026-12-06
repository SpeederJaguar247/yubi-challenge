"""
src/engine/lob.py -- FIFO limit order book with partial fills, GTC/IOC,
integer-tick indexing, integer-lot quantities, cancel-newest STP,
in-place size reduction, and depth view.

FROZEN HARNESS INTERFACE (CP1 v1.2).
  - Duplicate order_id is rejected while the order is live on the book;
    once fully filled or canceled, the order_id is removed from _live.
"""

from __future__ import annotations

from bisect import insort
from copy import copy
from dataclasses import dataclass
from enum import Enum, auto
import math
from typing import Callable, Dict, List, Tuple

_QTY_EPS = 1e-9  # float tolerance for integer-lot validation


class Side(Enum):
    BUY = auto()
    SELL = auto()


class OrderType(Enum):
    GTC = auto()
    IOC = auto()


@dataclass
class Order:
    order_id: int
    agent_id: int
    side: Side
    order_type: OrderType
    price: float
    qty: float
    ts_tick: int  # tick index supplied by the simulator


@dataclass
class FillEvent:
    tick: int
    price: float
    qty: float
    aggressor_side: Side
    aggressor_order_id: int
    resting_order_id: int
    buyer_id: int
    seller_id: int


@dataclass
class TradePrint:
    tick: int
    price: float
    qty: float
    aggressor_side: Side
    buyer_id: int
    seller_id: int


class LimitOrderBook:
    def __init__(self, tick_size: float) -> None:
        if not math.isfinite(tick_size) or tick_size <= 0.0:
            raise ValueError("tick_size must be finite and positive")
        self.tick_size = float(tick_size)
        self._bids: Dict[int, List[Order]] = {}
        self._asks: Dict[int, List[Order]] = {}
        self._bid_ticks: List[int] = []  # negated integer ticks, ascending (best first)
        self._ask_ticks: List[int] = []  # integer ticks, ascending (best first)
        self._live: Dict[int, Order] = {}
        self._trade_prints: List[TradePrint] = []

    def _to_tick(self, price: float) -> int:
        if not math.isfinite(price) or price <= 0.0:
            raise ValueError(f"price {price} must be finite and positive")
        k_int = int(round(price / self.tick_size))
        if k_int <= 0 or abs(price - k_int * self.tick_size) > (self.tick_size * 1e-6):
            raise ValueError(f"price {price} off tick {self.tick_size}")
        return k_int

    def _to_price(self, tick_idx: int) -> float:
        return round(tick_idx * self.tick_size, 10)

    def _validate_int_qty(self, qty: float) -> float:
        if not math.isfinite(qty) or qty <= 0.0:
            raise ValueError("qty must be finite and positive")
        q_int = round(qty)
        if q_int <= 0 or abs(qty - q_int) > _QTY_EPS:
            raise ValueError(f"qty {qty} must be a positive integer lot")
        return float(q_int)

    # ------------------------------------------------------------------
    def submit(self, order: Order) -> List[FillEvent]:
        limit_tick = self._to_tick(order.price)
        remaining = self._validate_int_qty(order.qty)
        if order.order_id in self._live:
            raise ValueError(f"duplicate live order_id {order.order_id}")

        fills: List[FillEvent] = []
        if order.side is Side.BUY:
            remaining, stp_triggered = self._walk(
                order, limit_tick, self._asks, self._ask_ticks,
                lambda k: k, lambda k, lim: k <= lim,
                remaining, fills,
            )
        else:
            remaining, stp_triggered = self._walk(
                order, limit_tick, self._bids, self._bid_ticks,
                lambda k: -k, lambda k, lim: k >= lim,
                remaining, fills,
            )

        if not stp_triggered and remaining > 0.0 and order.order_type is OrderType.GTC:
            self._rest(order, limit_tick, remaining)
        return fills

    def _walk(
        self,
        order: Order,
        limit_tick: int,
        book: Dict[int, List[Order]],
        ticks: List[int],
        actual: Callable[[int], int],
        crosses: Callable[[int, int], bool],
        remaining: float,
        fills: List[FillEvent],
    ) -> Tuple[float, bool]:
        i = 0
        stp_triggered = False
        while remaining > 0.0 and i < len(ticks) and not stp_triggered:
            raw = ticks[i]
            lvl_tick = actual(raw)
            if not crosses(lvl_tick, limit_tick):
                break
            queue = book[lvl_tick]
            j = 0
            while remaining > 0.0 and j < len(queue):
                resting = queue[j]
                if resting.agent_id == order.agent_id:
                    stp_triggered = True
                    remaining = 0.0
                    break
                q = min(remaining, resting.qty)
                resting.qty -= q
                remaining -= q
                emit_px = self._to_price(lvl_tick)
                if order.side is Side.BUY:
                    buyer, seller = order.agent_id, resting.agent_id
                else:
                    buyer, seller = resting.agent_id, order.agent_id
                fills.append(
                    FillEvent(
                        tick=order.ts_tick,
                        price=emit_px,
                        qty=q,
                        aggressor_side=order.side,
                        aggressor_order_id=order.order_id,
                        resting_order_id=resting.order_id,
                        buyer_id=buyer,
                        seller_id=seller,
                    )
                )
                self._trade_prints.append(
                    TradePrint(
                        tick=order.ts_tick,
                        price=emit_px,
                        qty=q,
                        aggressor_side=order.side,
                        buyer_id=buyer,
                        seller_id=seller,
                    )
                )
                if resting.qty <= 0.0:
                    queue.pop(j)
                    del self._live[resting.order_id]
                else:
                    j += 1
            if not queue:
                book.pop(lvl_tick)
                ticks.pop(i)
            else:
                i += 1
        return remaining, stp_triggered

    def _rest(self, order: Order, limit_tick: int, qty: float) -> None:
        stored = copy(order)
        stored.qty = qty
        if stored.side is Side.BUY:
            if limit_tick not in self._bids:
                insort(self._bid_ticks, -limit_tick)
            self._bids.setdefault(limit_tick, []).append(stored)
        else:
            if limit_tick not in self._asks:
                insort(self._ask_ticks, limit_tick)
            self._asks.setdefault(limit_tick, []).append(stored)
        self._live[stored.order_id] = stored

    def cancel(self, order_id: int) -> bool:
        order = self._live.pop(order_id, None)
        if order is None:
            return False
        limit_tick = self._to_tick(order.price)
        if order.side is Side.BUY:
            book, ticks, key = self._bids, self._bid_ticks, -limit_tick
        else:
            book, ticks, key = self._asks, self._ask_ticks, limit_tick
        queue = book[limit_tick]
        queue.remove(order)
        if not queue:
            del book[limit_tick]
            ticks.remove(key)
        return True

    def reduce(self, order_id: int, new_qty: float) -> bool:
        """Trim resting order quantity strictly downward (integer lots) while preserving FIFO priority."""
        order = self._live.get(order_id)
        if order is None:
            return False
        validated_new = self._validate_int_qty(new_qty)
        if validated_new >= order.qty:
            return False
        order.qty = validated_new
        return True

    # ------------------------------------------------------------------
    def top_of_book(self) -> Tuple[float, float, float, float]:
        best_bid_tick = -self._bid_ticks[0] if self._bid_ticks else None
        best_ask_tick = self._ask_ticks[0] if self._ask_ticks else None
        best_bid = self._to_price(best_bid_tick) if best_bid_tick is not None else 0.0
        best_ask = self._to_price(best_ask_tick) if best_ask_tick is not None else 0.0
        bid_depth = (
            sum(o.qty for o in self._bids[best_bid_tick])
            if best_bid_tick is not None
            else 0.0
        )
        ask_depth = (
            sum(o.qty for o in self._asks[best_ask_tick])
            if best_ask_tick is not None
            else 0.0
        )
        return best_bid, best_ask, bid_depth, ask_depth

    def depth(
        self, n_levels: int
    ) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]:
        """Return (bid_px, bid_qty, ask_px, ask_qty) tuples for up to n_levels, best first."""
        if n_levels <= 0:
            return (), (), (), ()
        bid_ticks = [-k for k in self._bid_ticks[:n_levels]]
        ask_ticks = self._ask_ticks[:n_levels]
        bid_px = tuple(self._to_price(k) for k in bid_ticks)
        bid_qty = tuple(sum(o.qty for o in self._bids[k]) for k in bid_ticks)
        ask_px = tuple(self._to_price(k) for k in ask_ticks)
        ask_qty = tuple(sum(o.qty for o in self._asks[k]) for k in ask_ticks)
        return bid_px, bid_qty, ask_px, ask_qty

    def drain_trade_prints(self) -> List[TradePrint]:
        prints, self._trade_prints = self._trade_prints, []
        return prints
