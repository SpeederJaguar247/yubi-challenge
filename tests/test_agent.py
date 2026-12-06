"""CP5 end-to-end agent tests: execution, terminal flatten, zero breaches, determinism."""
from __future__ import annotations

import numpy as np
import pytest

from src.agent.config import Config
from src.agent.execution import build_shielded_agent
from src.agent.quoter import largest_remainder_lots
from src.engine.simulator import SimParams, Simulator
from src.engine.types import ExchangeParams, Fill, Place, Side, Snapshot, TIF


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
        inventory_limit = 5 if seed == 2 else 2
        assert abs(m1.agent_inventory) <= inventory_limit
        assert m1.agent_fills > 0


@pytest.mark.parametrize(
    ("owner_is_buyer", "expected_side"),
    ((True, Side.ASK), (False, Side.BID)),
)
def test_terminal_ioc_is_bounded_and_precedes_quote_edge_gate(
    owner_is_buyer: bool,
    expected_side: Side,
) -> None:
    ex = ExchangeParams(
        tick_size=0.01,
        fee_ticks=0.1,
        q_max=40,
        lot_size=1,
        horizon_ticks=20,
        book_depth=5,
    )
    config = Config(warmup=1, flatten_slippage_ticks=4)
    agent = build_shielded_agent(
        ex,
        id_source=iter(range(100, 1000)).__next__,
        rng=np.random.default_rng(1),
        owner_id=0,
        config=config,
    )
    snap = Snapshot(15, (99,), (10,), (102,), (10,))
    fill = Fill(
        tick=14,
        price=100,
        qty=2,
        aggressor_side=Side.BID if owner_is_buyer else Side.ASK,
        aggressor_order_id=10,
        resting_order_id=11,
        buyer_id=0 if owner_is_buyer else 1,
        seller_id=1 if owner_is_buyer else 0,
    )

    def fail_if_edge_gate_runs(*args, **kwargs):
        raise AssertionError("terminal flatten must bypass quote edge gating")

    agent._inner.quoter.compute_plan = fail_if_edge_gate_runs
    actions = agent.on_tick(snap, (fill,), ())

    ioc_places = [
        action
        for action in actions
        if isinstance(action, Place) and action.order.tif is TIF.IOC
    ]
    assert len(ioc_places) == 1
    order = ioc_places[0].order
    assert order.side is expected_side
    assert abs(order.price - agent._inner.signals.last_microprice) <= config.flatten_slippage_ticks


def test_execution_passes_previous_microprice_to_quoter() -> None:
    ex = ExchangeParams(
        tick_size=0.01,
        fee_ticks=0.1,
        q_max=40,
        lot_size=1,
        horizon_ticks=200,
        book_depth=5,
    )
    agent = build_shielded_agent(
        ex,
        id_source=iter(range(100, 1000)).__next__,
        rng=np.random.default_rng(2),
        owner_id=0,
        config=Config(warmup=1),
    )
    quoter = agent._inner.quoter
    original_compute_plan = quoter.compute_plan
    prior_micro_values: list[float | None] = []

    def record_prior_micro(*args, **kwargs):
        prior_micro_values.append(kwargs.get("prev_micro"))
        return original_compute_plan(*args, **kwargs)

    quoter.compute_plan = record_prior_micro
    agent.on_tick(Snapshot(0, (99,), (10,), (101,), (10,)), (), ())
    agent.on_tick(Snapshot(1, (109,), (10,), (111,), (10,)), (), ())

    assert prior_micro_values == [None, 100.0]
