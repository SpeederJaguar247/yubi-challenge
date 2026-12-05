"""Shared contract. Prices are integer ticks, quantities are integer lots.

Order ids are chosen by the submitter and are unique PER OWNER. The engine keys
orders by (owner, oid). Cancel/Amend always apply to the submitting owner's order.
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
    fee_ticks: float      # fee per unit filled, expressed in ticks
    q_max: int            # absolute inventory limit, in lots
    lot_size: int         # minimum quantity increment
    horizon_ticks: int    # round length T
    book_depth: int       # number of levels published in a Snapshot


@dataclass(frozen=True, slots=True)
class Order:
    oid: int
    owner: int
    side: Side
    price: int            # integer ticks
    qty: int              # integer lots, > 0
    tif: TIF
    ts: int               # tick at which the order was submitted


@dataclass(frozen=True, slots=True)
class Fill:
    tick: int
    price: int
    qty: int
    taker_side: Side
    maker_owner: int
    taker_owner: int
    maker_oid: int
    taker_oid: int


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
