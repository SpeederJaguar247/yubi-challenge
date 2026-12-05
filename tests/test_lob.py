"""CP1 unit & invariant tests: FIFO, partial fills, IOC/GTC, integer ticks/lots, STP, reduce, depth, fuzz."""
import math
import numpy as np
import pytest

from src.engine.lob import LimitOrderBook, Order, Side, OrderType

TICK = 1.0


def book(tick: float = TICK) -> LimitOrderBook:
    return LimitOrderBook(tick)


def o(oid, agent, side, otype, price, qty, tick=0) -> Order:
    return Order(
        order_id=oid,
        agent_id=agent,
        side=side,
        order_type=otype,
        price=price,
        qty=qty,
        ts_tick=tick,
    )


def test_price_priority_beats_time():
    b = book()
    b.submit(o(1, 9, Side.SELL, OrderType.GTC, 101, 1))
    b.submit(o(2, 9, Side.SELL, OrderType.GTC, 100, 1))
    fills = b.submit(o(3, 1, Side.BUY, OrderType.IOC, 101, 2))
    assert [f.price for f in fills] == [100.0, 101.0]
    assert all(f.aggressor_side is Side.BUY for f in fills)
    assert b.top_of_book() == (0.0, 0.0, 0.0, 0.0)


def test_fifo_within_same_price_and_after_mid_cancel():
    b = book()
    b.submit(o(1, 9, Side.SELL, OrderType.GTC, 100, 1))
    b.submit(o(2, 8, Side.SELL, OrderType.GTC, 100, 1))
    b.submit(o(3, 7, Side.SELL, OrderType.GTC, 100, 1))
    assert b.cancel(2) is True
    fills = b.submit(o(4, 1, Side.BUY, OrderType.IOC, 100, 2))
    assert [f.resting_order_id for f in fills] == [1, 3]


def test_partial_fill_then_completion_does_not_mutate_caller():
    b = book()
    b.submit(o(1, 9, Side.SELL, OrderType.GTC, 100, 1))
    caller_order = o(2, 1, Side.BUY, OrderType.GTC, 100, 3)
    fills = b.submit(caller_order)
    assert len(fills) == 1 and fills[0].qty == 1.0
    assert caller_order.qty == 3.0
    assert b.top_of_book() == (100.0, 0.0, 2.0, 0.0)
    fills2 = b.submit(o(3, 8, Side.SELL, OrderType.IOC, 100, 5))
    assert [f.qty for f in fills2] == [2.0]
    assert fills2[0].aggressor_side is Side.SELL


def test_ioc_partial_discards_remainder():
    b = book()
    b.submit(o(1, 9, Side.SELL, OrderType.GTC, 100, 1))
    fills = b.submit(o(2, 1, Side.BUY, OrderType.IOC, 100, 3))
    assert [f.qty for f in fills] == [1.0]
    assert b.top_of_book() == (0.0, 0.0, 0.0, 0.0)


def test_ioc_no_match():
    b = book()
    assert b.submit(o(1, 1, Side.BUY, OrderType.IOC, 100, 1)) == []
    assert b.top_of_book() == (0.0, 0.0, 0.0, 0.0)


def test_gtc_rest_and_cancel():
    b = book()
    b.submit(o(1, 1, Side.BUY, OrderType.GTC, 99, 1))
    assert b.top_of_book() == (99.0, 0.0, 1.0, 0.0)
    assert b.cancel(1) is True
    assert b.cancel(1) is False
    assert b.top_of_book() == (0.0, 0.0, 0.0, 0.0)


def test_validation_rejects_bad_inputs():
    with pytest.raises(ValueError):
        LimitOrderBook(math.nan)
    with pytest.raises(ValueError):
        LimitOrderBook(math.inf)
    b = book()
    for bad_px in (100.5, 0.0, -5.0, math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError):
            b.submit(o(1, 1, Side.BUY, OrderType.GTC, bad_px, 1))
    for bad_qty in (0.0, -1.0, 1.5, 1e-10, math.nan, math.inf):
        with pytest.raises(ValueError):
            b.submit(o(1, 1, Side.BUY, OrderType.GTC, 100.0, bad_qty))
    b.submit(o(1, 1, Side.BUY, OrderType.GTC, 100.0, 3))
    for bad_red in (math.nan, math.inf, 0.0, -1.0, 1.5, 1e-10):
        with pytest.raises(ValueError):
            b.reduce(1, bad_red)
    assert b.reduce(1, 3.0) is False
    assert b.reduce(1, 4.0) is False


def test_large_price_and_float_tick_precision():
    b = book(0.01)
    b.submit(o(1, 1, Side.BUY, OrderType.GTC, 1_000_000.00, 2))
    b.submit(o(2, 2, Side.BUY, OrderType.GTC, 1_000_000.01, 3))
    assert b.top_of_book() == (1_000_000.01, 0.0, 3.0, 0.0)

    b2 = book(0.01)
    b2.submit(o(1, 1, Side.BUY, OrderType.GTC, 0.30, 2))
    b2.submit(o(2, 2, Side.BUY, OrderType.GTC, 0.10 + 0.20, 3))
    assert b2.top_of_book() == (0.30, 0.0, 5.0, 0.0)


def test_stp_prevents_crossed_book():
    b = book()
    b.submit(o(1, 0, Side.SELL, OrderType.GTC, 100, 1))
    b.submit(o(2, 9, Side.SELL, OrderType.GTC, 101, 2))
    fills = b.submit(o(3, 0, Side.BUY, OrderType.GTC, 101, 5))
    assert fills == []
    best_bid, best_ask, _, _ = b.top_of_book()
    assert best_bid == 0.0
    assert best_ask == 100.0


def test_reduce_preserves_fifo_priority():
    b = book()
    b.submit(o(1, 9, Side.SELL, OrderType.GTC, 100, 5))
    b.submit(o(2, 8, Side.SELL, OrderType.GTC, 100, 5))
    assert b.reduce(1, 2) is True
    assert b.reduce(999, 1) is False
    fills = b.submit(o(3, 1, Side.BUY, OrderType.IOC, 100, 4))
    assert [(f.resting_order_id, f.qty) for f in fills] == [(1, 2.0), (2, 2.0)]


def test_depth_levels():
    b = book()
    b.submit(o(1, 1, Side.BUY, OrderType.GTC, 99, 2))
    b.submit(o(2, 1, Side.BUY, OrderType.GTC, 98, 4))
    b.submit(o(3, 2, Side.SELL, OrderType.GTC, 101, 3))
    b.submit(o(4, 2, Side.SELL, OrderType.GTC, 102, 5))
    assert b.depth(2) == ((99.0, 98.0), (2.0, 4.0), (101.0, 102.0), (3.0, 5.0))
    assert b.depth(1) == ((99.0,), (2.0,), (101.0,), (3.0,))
    assert b.depth(0) == ((), (), (), ())


def test_trade_prints_drain_with_aggressor_side():
    b = book()
    b.submit(o(1, 9, Side.SELL, OrderType.GTC, 100, 2))
    b.submit(o(2, 1, Side.BUY, OrderType.IOC, 100, 2))
    prints = b.drain_trade_prints()
    assert len(prints) == 1
    assert prints[0].qty == 2.0
    assert prints[0].aggressor_side is Side.BUY
    assert b.drain_trade_prints() == []


def test_seeded_fuzz_invariants_never_crossed_and_qty_conserved():
    rng = np.random.default_rng(42)
    b = book(0.5)
    rested_total = 0.0
    resting_filled = 0.0
    canceled_total = 0.0
    live_orders: dict[int, float] = {}

    for step in range(1, 501):
        action = rng.choice(["submit", "submit", "cancel", "reduce"])
        if action == "submit" or not live_orders:
            agent = int(rng.integers(0, 6))
            side = Side.BUY if rng.random() < 0.5 else Side.SELL
            otype = OrderType.GTC if rng.random() < 0.7 else OrderType.IOC
            px = float(rng.integers(190, 211)) * 0.5
            qty = float(rng.integers(1, 6))
            fills = b.submit(o(step, agent, side, otype, px, qty, tick=step))
            for f in fills:
                resting_filled += f.qty
                rem = live_orders[f.resting_order_id] - f.qty
                if rem <= 0.0:
                    del live_orders[f.resting_order_id]
                else:
                    live_orders[f.resting_order_id] = rem
            if otype is OrderType.GTC and step in b._live:
                actual_rested = b._live[step].qty
                rested_total += actual_rested
                live_orders[step] = actual_rested
        elif action == "cancel":
            oid = int(rng.choice(list(live_orders.keys())))
            rem = live_orders.pop(oid)
            assert b.cancel(oid) is True
            canceled_total += rem
        else:
            oid = int(rng.choice(list(live_orders.keys())))
            rem = live_orders[oid]
            if rem > 1.0:
                new_q = rem - 1.0
                assert b.reduce(oid, new_q) is True
                live_orders[oid] = new_q
                canceled_total += 1.0

        bid, ask, _, _ = b.top_of_book()
        if bid > 0.0 and ask > 0.0:
            assert bid < ask, f"Crossed book at step {step}: bid={bid}, ask={ask}"

        resting_now = sum(ord_obj.qty for ord_obj in b._live.values())
        assert abs((rested_total - resting_filled - canceled_total) - resting_now) < 1e-9

