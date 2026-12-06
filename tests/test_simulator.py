"""CP2b tests (Gemini's three + review additions)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Sequence

import numpy as np

from src.adversaries.bots import BaseBot, BotAction
from src.engine.lob import OrderType, Side as LSide
from src.engine.simulator import SimParams, Simulator, TrivialFixedSpreadAgent
from src.engine.types import (Action, Amend, Cancel, ExchangeParams, Fill, Order, Place, Print,
                              Side, Snapshot, TIF)


def _ex(horizon: int = 80, q_max: int = 20, tick: float = 0.5) -> ExchangeParams:
    return ExchangeParams(tick_size=tick, fee_ticks=0.1, q_max=q_max, lot_size=1,
                          horizon_ticks=horizon, book_depth=5)


@dataclass
class ProbeLatencyAgent:
    owner_id: int
    exchange: ExchangeParams
    id_source: Callable[[], int]
    seen_snapshots: List[Snapshot] = field(default_factory=list)

    def on_tick(self, snap: Snapshot, own_fills: Sequence[Fill],
                public_prints: Sequence[Print]) -> Sequence[Action]:
        assert isinstance(snap.tick, int)
        assert all(type(p) is int for p in snap.bid_px + snap.ask_px)
        assert all(type(q) is int for q in snap.bid_qty + snap.ask_qty)
        assert all(type(f.price) is int and type(f.qty) is int for f in own_fills)
        assert all(type(p.price) is int and type(p.qty) is int for p in public_prints)
        self.seen_snapshots.append(snap)
        if snap.tick == 0:
            return [Place(Order(self.id_source(), Side.BID, 195, 1, TIF.GTC, 0))]
        return []


def test_one_tick_latency_and_integer_boundary():
    holder = {}

    def make(e, ids, rng):
        holder["ag"] = ProbeLatencyAgent(0, e, ids)
        return holder["ag"]

    Simulator(_ex(5), SimParams(vol_ticks=0.0, jump_prob=0.0), 7, make, bots=[]).run()
    ag = holder["ag"]
    assert ag.seen_snapshots[0].bid_px == ()
    assert ag.seen_snapshots[1].bid_px == (195,)


def test_value_error_and_unknown_cancel_counted_as_breach():
    @dataclass
    class BadAgent:
        owner_id: int
        id_source: Callable[[], int]

        def on_tick(self, snap, own_fills, public_prints):
            if snap.tick == 0:
                return [Place(Order(self.id_source(), Side.BID, 195, 0, TIF.GTC, 0))]
            if snap.tick == 1:
                return [Cancel(999999)]
            return []

    m = Simulator(_ex(4), SimParams(vol_ticks=0.0, jump_prob=0.0), 11,
                  lambda e, ids, rng: BadAgent(0, ids), bots=[]).run()
    assert m.agent_breaches == 2


def test_amend_and_cancel_races_are_rejected_not_breaches():
    state = {}

    @dataclass
    class RaceAgent:
        owner_id: int
        id_source: Callable[[], int]

        def on_tick(self, snap, own_fills, public_prints):
            if snap.tick == 0:
                state["oid"] = self.id_source()
                return [Place(Order(state["oid"], Side.BID, 195, 2, TIF.GTC, 0))]
            if snap.tick == 1:
                return [Amend(state["oid"], 5), Cancel(state["oid"])]   # amend invalid, cancel ok
            if snap.tick == 2:
                return [Cancel(state["oid"])]                          # already gone -> benign
            return []

    m = Simulator(_ex(5), SimParams(vol_ticks=0.0, jump_prob=0.0), 3,
                  lambda e, ids, rng: RaceAgent(0, ids), bots=[]).run()
    assert m.agent_breaches == 0 and m.rejected_actions >= 2


def test_bot_book_rejection_does_not_crash_run():
    class OffTickBot(BaseBot):
        def act(self, v):
            return [BotAction("submit", LSide.BUY, OrderType.GTC, 100.123, 1.0)]

    m = Simulator(_ex(5), SimParams(), 1,
                  lambda e, ids, rng: TrivialFixedSpreadAgent(0, e, ids),
                  bots=[OffTickBot(agent_id=3, rng=np.random.default_rng(0))]).run()
    assert m.bot_errors == 5


def test_walking_skeleton_determinism_zero_breaches_small_tick():
    ex = _ex(150, q_max=40, tick=0.01)

    def run(seed):
        return Simulator(ex, SimParams(), seed,
                         lambda e, ids, rng: TrivialFixedSpreadAgent(0, e, ids)).run()

    assert run(42) == run(42)
    results = [run(s) for s in range(10)]
    assert all(r.agent_breaches == 0 for r in results)
    assert sum(r.agent_fills for r in results) > 0
