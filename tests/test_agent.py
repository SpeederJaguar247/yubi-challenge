"""CP5 end-to-end agent tests: execution, terminal flatten, zero breaches, determinism."""
from __future__ import annotations

import numpy as np

from src.agent.config import Config
from src.agent.execution import build_shielded_agent
from src.agent.quoter import largest_remainder_lots
from src.engine.simulator import SimParams, Simulator
from src.engine.types import ExchangeParams


def test_largest_remainder_lots_never_exceeds_budget() -> None:
    lots = largest_remainder_lots((1.0, 2.5, 4.0, 8.0), total_lots=15, lot_size=2)
    assert sum(lots) <= 15
    assert all(x % 2 == 0 for x in lots)
    assert largest_remainder_lots((1.0, 2.0), total_lots=0, lot_size=1) == (0, 0)


def test_full_shielded_agent_runs_zero_breaches_and_flattens_across_seeds() -> None:
    ex = ExchangeParams(
        tick_size=0.01,
        fee_ticks=0.1,
        q_max=40,
        lot_size=1,
        horizon_ticks=400,
        book_depth=5,
    )
    sp = SimParams(initial_fv_ticks=10_000, vol_ticks=0.8, jump_prob=0.04, jump_std_ticks=5.0)

    for seed in range(10):
        m1 = Simulator(
            ex,
            sp,
            seed=seed,
            agent_factory=lambda e, ids, rng: build_shielded_agent(e, ids, rng, owner_id=0),
        ).run()
        m2 = Simulator(
            ex,
            sp,
            seed=seed,
            agent_factory=lambda e, ids, rng: build_shielded_agent(e, ids, rng, owner_id=0),
        ).run()
        assert m1 == m2
        assert m1.agent_breaches == 0
        assert abs(m1.agent_inventory) <= 2
        assert m1.agent_fills > 0
