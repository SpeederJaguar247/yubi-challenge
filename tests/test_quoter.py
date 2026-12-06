"""CP5a unit tests for QuotingEngine: WARMUP, reentry, per-side room caps, and tick rounding."""
from __future__ import annotations

import numpy as np

from src.agent.config import Config
from src.agent import quoter as quoter_module
from src.agent.quoter import QuoteMode, QuotingEngine
from src.agent.signals import MarkoutClass, SignalEngine
from src.engine.types import ExchangeParams, Side, Snapshot


def _ex(q_max: int = 10, lot: int = 2) -> ExchangeParams:
    return ExchangeParams(
        tick_size=0.01,
        fee_ticks=0.1,
        q_max=q_max,
        lot_size=lot,
        horizon_ticks=200,
        book_depth=5,
    )


def _snap(tick: int, bid: int = 99, ask: int = 101, b_qty: int = 10, a_qty: int = 10) -> Snapshot:
    return Snapshot(tick=tick, bid_px=(bid,), bid_qty=(b_qty,), ask_px=(ask,), ask_qty=(a_qty,))


class _FixedSignals:
    def __init__(
        self,
        micro: float = 1000.0,
        sigma: float = 10.0,
        tau: float = 0.0,
    ) -> None:
        self.micro = micro
        self.sigma = sigma
        self.tau = tau
        self.warmup = False
        self.noise_floor = 0.0
        self.adverse_buffer_ticks = 0.0
        self.k_intensity = 1.5
        self.same_price_streak = 0
        self.vpin_buy = 0.0
        self.vpin_sell = 0.0
        self.tau_fill = 1.0

    def winsorized_microprice(self, snap: Snapshot) -> float:
        return self.micro

    def danger_tau(self, half_spread_ticks: float) -> float:
        return self.tau

    def liquidity_vacuum_confirmed(self) -> bool:
        return False

    def dominant_flow_class(self) -> MarkoutClass:
        return MarkoutClass.NEUTRAL

    def expected_markout(self, flow_class: MarkoutClass) -> float:
        return 0.0

    @property
    def p95_sweep_levels(self) -> int:
        return 1


def _quote_half_spread(
    quoter: QuotingEngine,
    snap: Snapshot,
    monkeypatch,
    *,
    prev_micro: float | None = None,
) -> tuple[float, object]:
    rounded_prices: list[float] = []
    round_to_tick = quoter_module.round_to_tick

    def record_rounding(price: float, side: Side) -> int:
        rounded_prices.append(price)
        return round_to_tick(price, side)

    monkeypatch.setattr(quoter_module, "round_to_tick", record_rounding)
    plan = quoter.compute_plan(
        snap,
        inventory=0,
        bid_room=20,
        ask_room=20,
        otr_util=0.0,
        prev_micro=prev_micro,
    )
    assert len(rounded_prices) == 2
    return (rounded_prices[1] - rounded_prices[0]) / 2.0, plan


def test_warmup_quotes_one_lot_one_tick_wide() -> None:
    ex = _ex(q_max=20, lot=2)
    cfg = Config(warmup=25)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(1))
    quoter = QuotingEngine(ex, cfg, sig)

    snap = _snap(tick=0, bid=99, ask=101)
    plan = quoter.compute_plan(snap, inventory=0, bid_room=20, ask_room=20, otr_util=0.0)
    assert plan.mode is QuoteMode.WARMUP
    assert len(plan.bid_rungs) == 1 and plan.bid_rungs[0].qty == 2 and plan.bid_rungs[0].price == 99
    assert len(plan.ask_rungs) == 1 and plan.ask_rungs[0].qty == 2 and plan.ask_rungs[0].price == 101


def test_reentry_selects_warmup_mode() -> None:
    ex = _ex(q_max=20, lot=1)
    cfg = Config(warmup=5)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(2))
    quoter = QuotingEngine(ex, cfg, sig)

    # Advance past initial warmup
    for t in range(10):
        s = _snap(tick=t, bid=98, ask=102)
        sig.on_tick(s, ())

    assert sig.warmup is False
    plan = quoter.compute_plan(
        _snap(tick=10, bid=98, ask=102),
        inventory=0,
        bid_room=20,
        ask_room=20,
        otr_util=0.0,
        reentry_active=True,
    )
    assert plan.mode is QuoteMode.WARMUP
    assert len(plan.bid_rungs) == 1 and plan.bid_rungs[0].qty == 1
    assert len(plan.ask_rungs) == 1 and plan.ask_rungs[0].qty == 1


def test_ladder_sizes_never_exceed_per_side_room() -> None:
    ex = _ex(q_max=10, lot=1)
    cfg = Config(warmup=5, gamma_base=0.05)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(3))
    quoter = QuotingEngine(ex, cfg, sig)

    for t in range(10):
        sig.on_tick(_snap(tick=t, bid=95, ask=105), ())

    # Suppose inventory q = +8 -> bid_room = 2, ask_room = 18
    plan = quoter.compute_plan(
        _snap(tick=10, bid=95, ask=105),
        inventory=8,
        bid_room=2,
        ask_room=18,
        otr_util=0.0,
    )
    assert sum(r.qty for r in plan.bid_rungs) <= 2
    assert sum(r.qty for r in plan.ask_rungs) <= 18


def test_bids_round_down_and_asks_round_up() -> None:
    ex = _ex(q_max=30, lot=1)
    cfg = Config(warmup=5, gamma_base=0.05)
    sig = SignalEngine(owner_id=0, config=cfg, rng=np.random.default_rng(4))
    quoter = QuotingEngine(ex, cfg, sig)

    for t in range(10):
        # Asymmetric depths create fractional microprice (e.g., 99.75)
        sig.on_tick(_snap(tick=t, bid=96, ask=104, b_qty=3, a_qty=9), ())

    plan = quoter.compute_plan(
        _snap(tick=10, bid=96, ask=104, b_qty=3, a_qty=9),
        inventory=0,
        bid_room=30,
        ask_room=30,
        otr_util=0.0,
    )
    if plan.bid_rungs and plan.ask_rungs:
        assert plan.bid_rungs[0].price <= plan.fair_value
        assert plan.ask_rungs[0].price >= plan.fair_value
        assert plan.bid_rungs[0].price < plan.ask_rungs[0].price


def test_variance_scales_with_remaining_horizon(monkeypatch) -> None:
    ex = _ex(q_max=20, lot=1)
    cfg = Config(warmup=1, min_half_spread_ticks=2.0)
    signals = _FixedSignals(micro=1000.0, sigma=10.0)
    quoter = QuotingEngine(ex, cfg, signals)

    early_half, _ = _quote_half_spread(
        quoter, _snap(tick=10, bid=999, ask=1001), monkeypatch
    )
    late_half, _ = _quote_half_spread(
        quoter, _snap(tick=100, bid=999, ask=1001), monkeypatch
    )

    assert early_half > late_half


def test_half_spread_stays_within_adaptive_bounds(monkeypatch) -> None:
    ex = _ex(q_max=20, lot=1)
    cfg = Config(warmup=1, min_half_spread_ticks=2.0, max_spread_pad=1.5)
    quoter = QuotingEngine(ex, cfg, _FixedSignals(micro=1000.0, sigma=100.0))

    half_spread, _ = _quote_half_spread(
        quoter, _snap(tick=10, bid=999, ask=1001), monkeypatch
    )

    assert half_spread == cfg.min_half_spread_ticks + cfg.max_spread_pad


def test_jump_shock_immediately_boosts_danger_tau() -> None:
    ex = _ex(q_max=20, lot=1)
    cfg = Config(warmup=1)
    quoter = QuotingEngine(
        ex,
        cfg,
        _FixedSignals(micro=120.0, sigma=2.0, tau=0.0),
    )

    plan = quoter.compute_plan(
        _snap(tick=10, bid=99, ask=101),
        inventory=0,
        bid_room=20,
        ask_room=20,
        otr_util=0.0,
        prev_micro=100.0,
    )

    assert plan.danger_tau == 1.0


def test_penny_jumper_detection_uses_ema_persistence() -> None:
    ex = _ex(q_max=20, lot=2)
    cfg = Config(warmup=1, ema_alpha=0.25)
    quoter = QuotingEngine(ex, cfg, _FixedSignals())

    assert not quoter._detect_penny_jumper(_snap(0, bid=99, ask=110, b_qty=2, a_qty=2))
    assert not quoter._detect_penny_jumper(_snap(1, bid=100, ask=110, b_qty=2, a_qty=2))
    assert not quoter._detect_penny_jumper(_snap(2, bid=101, ask=110, b_qty=2, a_qty=2))
    assert quoter._detect_penny_jumper(_snap(3, bid=102, ask=110, b_qty=2, a_qty=2))


def test_ladder_is_disabled_by_default() -> None:
    config = Config()
    assert not config.enable_ladder
    signals = _FixedSignals()
    quoter = QuotingEngine(_ex(q_max=20, lot=1), config, signals)

    plan = quoter.compute_plan(
        _snap(tick=10, bid=999, ask=1001),
        inventory=0,
        bid_room=20,
        ask_room=20,
        otr_util=0.0,
    )

    assert len(plan.bid_rungs) <= 1
    assert len(plan.ask_rungs) <= 1
