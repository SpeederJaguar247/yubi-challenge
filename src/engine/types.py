"""Agent-facing contract (CP0 rev 2). Prices are integer ticks, quantities integer lots.

The simulator/adapter converts engine floats (src/engine/lob.py) to these types at the
boundary. Field names for Fill mirror lob.FillEvent. Order ids are global, issued by the
simulator's id allocator, so Cancel/Amend need no owner field.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Tuple, Union


class Side(IntEnum):
    BID = 1
    ASK = -1


class TIF(IntEnum):
    GTC = 0
    IOC = 1


@dataclass(frozen=True, slots=True)
class ExchangeParams:
    """Declared exchange inputs (SPEC §12). Injected, never hardcoded in logic."""
    tick_size: float
    fee_ticks: float      # fee per unit filled, expressed in ticks
    q_max: int
    lot_size: int
    horizon_ticks: int
    book_depth: int


@dataclass(frozen=True, slots=True)
class Order:
    oid: int
    side: Side
    price: int            # integer ticks
    qty: int              # integer lots, > 0
    tif: TIF
    ts: int


@dataclass(frozen=True, slots=True)
class Fill:
    tick: int
    price: int
    qty: int
    aggressor_side: Side
    aggressor_order_id: int
    resting_order_id: int
    buyer_id: int
    seller_id: int

@dataclass(frozen=True, slots=True)
class Print:
    """Public trade print (mirrors lob.TradePrint). Prices in integer ticks."""
    tick: int
    price: int
    qty: int
    aggressor_side: Side
    buyer_id: int
    seller_id: int

@dataclass(frozen=True, slots=True)
class Snapshot:
    """Top-N levels, best first. bid_px descending, ask_px ascending."""
    tick: int
    bid_px: Tuple[int, ...]
    bid_qty: Tuple[int, ...]
    ask_px: Tuple[int, ...]
    ask_qty: Tuple[int, ...]


@dataclass(frozen=True, slots=True)
class Place:
    order: Order


@dataclass(frozen=True, slots=True)
class Cancel:
    oid: int


@dataclass(frozen=True, slots=True)
class Amend:
    """Reduce qty in place (keeps queue priority). new_qty must be < current qty."""
    oid: int
    new_qty: int


Action = Union[Place, Cancel, Amend]
