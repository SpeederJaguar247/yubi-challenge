"""CP4/CP5 immutable configuration (SPEC constants, derived priors, and tuned parameters)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.agent.invariants import RiskParams
from src.engine.types import ExchangeParams

@dataclass(frozen=True, slots=True)
class CP4Config:
    warmup: int = 25  # SOURCE: SPEC §1 / §12 WARMUP
    depth_percentile: float = 0.90  # SOURCE: SPEC §3 / §12 rolling 90th percentile
    sweep_percentile: float = 0.95  # SOURCE: SPEC §3 / §12 rolling 95th percentile
    whale_z: float = 2.5  # SOURCE: SPEC §3 / §12 Z_whale
    aggressive_volume_fraction: float = 0.80  # SOURCE: SPEC §3 / §12
    k_min: int = 3  # SOURCE: SPEC §3 / §12 dynamic-K lower bound
    k_max: int = 10  # SOURCE: SPEC §3 / §12 dynamic-K upper bound
    freeze_jitter: float = 0.08  # SOURCE: SPEC §3 / §12 ±8% freeze jitter (J_max)
    deadband_jitter: float = 0.03  # SOURCE: SPEC §4 / §12 ±3% unwind jitter
    deadband_ema_multiplier: float = 1.5  # SOURCE: SPEC §4 / §9 deadband multiplier
    inventory_drift_multiplier: float = 2.0  # SOURCE: SPEC §4 / §9 inventory drift 2 sigma
    drift_window_ticks: int = 10  # SOURCE: SPEC §4 / §9 10-tick drift window
    snipe_edge_fraction: float = 0.25  # SOURCE: SPEC §4 / §12 / §13 fractional Kelly
    rival_otr_fraction: float = 0.85  # SOURCE: SPEC §4 / §12 observed-rival OTR cap
    bunker_inventory_fraction: float = 0.20  # SOURCE: SPEC §8 / §12 low-inventory trigger
    markout_horizon: int = 3  # SOURCE: SPEC §3 / prompt 3-tick markout
    z_spike: float = 2.5  # SOURCE: SPEC §13 Z_spike / Z_cap default
    z_dd: float = 3.0  # SOURCE: SPEC §16 drawdown Z threshold
    fee_floor_mult: float = 2.0  # SOURCE: SPEC §16 floor is 2 * fee * Q_max
    otr_max: float = 6.0  # SOURCE: SPEC §12 exchange max messages-per-fill ceiling
    ema_alpha: float = 0.05  # DERIVED: online EMA smoothing coefficient
    ring_capacity: int = 256  # DERIVED: bounded signal ring capacity
    histogram_buckets: int = 64  # DERIVED: bounded streaming histogram resolution

    # Numerical & float-free helpers for AST zero-magic-number compliance
    half_f: float = 0.5  # DERIVED: exact midpoint factor 1/2
    eps_f: float = 1e-6  # DERIVED: numerical division guard
    min_sigma_ticks: float = 1e-3  # DERIVED: volatility floor in ticks
    k_min_dist: float = 0.25  # DERIVED: sub-tick distance floor for k intensity estimator

    # CP5 Quoting & Execution Tunables (plateau-swept) & Feature Flags
    gamma_base: float = 0.04  # TUNED: plateau sweep
    min_half_spread_ticks: float = 2.0  # TUNED: plateau sweep
    max_spread_pad: float = 1.5  # TUNED: plateau sweep
    flatten_slippage_ticks: int = 4  # TUNED: plateau sweep
    beta_ladder: float = 1.5  # TUNED: toxicity ladder exponent
    k_tau: float = 2.0  # TUNED: danger-to-risk-aversion coupling multiplier
    k_term: float = 2.5  # TUNED: terminal unwind multiplier
    alpha_term: float = 2.0  # TUNED: terminal exponential curvature
    k_probe: float = 2.0  # TUNED: danger decay in exponential probing
    unwind_start_fraction: float = 0.25  # SOURCE: SPEC §11 / notes 25% terminal zone
    unwind_horizon_mult: float = 2.0  # SOURCE: SPEC §11 T_unwind = 2 * |q| * tau_fill
    bunker_threshold: float = 0.80  # SOURCE: SPEC §3 / §11 danger threshold for BUNKER
    bunker_cooldown_ticks: int = 12  # DERIVED: cooldown ticks after BUNKER freeze
    max_drawdown_resets: int = 2  # SOURCE: SPEC §16 max peak resets per round
    default_k_intensity: float = 1.5  # DERIVED: initial arrival intensity prior before fills
    min_ladder_levels: int = 2  # DERIVED: minimum ladder depth
    penny_fade_ticks: int = 2  # SOURCE: SPEC §3 fade ticks against undercutters
    ping_pong_min_count: int = 3  # DERIVED: repeated same-tick fills to detect ping-pong

    # Feature flags (SPEC §17)
    enable_queue_hold: bool = True
    enable_drift_brake: bool = True
    enable_jitter: bool = True
    enable_ladder: bool = False  # TUNED: plateau sweep
    enable_ioc_sniper: bool = True
    enable_rival_tracking: bool = False

    def __post_init__(self) -> None:
        if self.k_min_dist <= 0.0:
            raise ValueError("k_min_dist must be positive")
        if self.warmup < 1 or self.markout_horizon < 1:
            raise ValueError("warmup and markout horizon must be positive")
        if not 0.0 < self.depth_percentile < 1.0:
            raise ValueError("depth percentile must be in (0, 1)")
        if not 0.0 < self.sweep_percentile < 1.0:
            raise ValueError("sweep percentile must be in (0, 1)")
        if not 0.0 < self.aggressive_volume_fraction <= 1.0:
            raise ValueError("aggressive volume fraction must be in (0, 1]")
        if self.k_min < 1 or self.k_max < self.k_min:
            raise ValueError("invalid dynamic K bounds")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("EMA alpha must be in (0, 1]")
        if self.ring_capacity < 1 or self.otr_max <= 0.0:
            raise ValueError("ring capacity and otr_max must be positive")
        if not all(
            math.isfinite(float(x))
            for x in (
                self.depth_percentile,
                self.sweep_percentile,
                self.whale_z,
                self.aggressive_volume_fraction,
                self.freeze_jitter,
                self.deadband_jitter,
                self.deadband_ema_multiplier,
                self.inventory_drift_multiplier,
                self.snipe_edge_fraction,
                self.rival_otr_fraction,
                self.bunker_inventory_fraction,
                self.z_spike,
                self.z_dd,
                self.fee_floor_mult,
                self.otr_max,
                self.ema_alpha,
                self.half_f,
                self.eps_f,
                self.min_sigma_ticks,
                self.k_min_dist,
                self.gamma_base,
                self.min_half_spread_ticks,
                self.max_spread_pad,
                self.beta_ladder,
                self.k_tau,
                self.k_term,
                self.alpha_term,
            )
        ):
            raise ValueError("config values must be finite")
        if (
            self.gamma_base <= 0.0
            or self.min_half_spread_ticks <= 0.0
            or self.max_spread_pad < 0.0
            or self.flatten_slippage_ticks < 0
        ):
            raise ValueError("spread and flatten parameters must be non-negative")

@dataclass(frozen=True, slots=True)
class Config:
    """Primary configuration aggregate with concise spec names."""
    warmup: int = 25  # SOURCE: SPEC §1 / §12 WARMUP
    p90: float = 0.90  # SOURCE: SPEC §3 / §12 rolling 90th percentile
    p95: float = 0.95  # SOURCE: SPEC §3 / §12 rolling 95th percentile
    z_whale: float = 2.5  # SOURCE: SPEC §3 / §12 Z_whale
    aggressive_volume_fraction: float = 0.80  # SOURCE: SPEC §3 / §12
    k_min: int = 3  # SOURCE: SPEC §3 / §12 dynamic-K lower bound
    k_max: int = 10  # SOURCE: SPEC §3 / §12 dynamic-K upper bound
    freeze_jitter: float = 0.08  # SOURCE: SPEC §3 / §12 ±8% freeze jitter (J_max)
    deadband_jitter: float = 0.03  # SOURCE: SPEC §4 / §12 ±3% unwind jitter
    deadband_multiplier: float = 1.5  # SOURCE: SPEC §4 / §9 deadband multiplier
    inventory_drift_multiplier: float = 2.0  # SOURCE: SPEC §4 / §9 inventory drift 2 sigma
    drift_window_ticks: int = 10  # SOURCE: SPEC §4 / §9 10-tick drift window
    snipe_fraction: float = 0.25  # SOURCE: SPEC §4 / §12 / §13
    otr_fraction: float = 0.85  # SOURCE: SPEC §4 / §12 observed-rival OTR cap
    bunker_inventory_fraction: float = 0.20  # SOURCE: SPEC §8 / §12 low-inventory trigger
    markout_horizon: int = 3  # SOURCE: SPEC §3 / prompt 3-tick markout
    z_spike: float = 2.5  # SOURCE: SPEC §13 Z_spike default
    z_dd: float = 3.0  # SOURCE: SPEC §16 drawdown Z threshold
    fee_floor_mult: float = 2.0  # SOURCE: SPEC §16 floor is 2 * fee * Q_max
    otr_max: float = 6.0  # SOURCE: SPEC §12 exchange max messages-per-fill ceiling
    ema_alpha: float = 0.05  # DERIVED: online EMA smoothing coefficient
    ring_capacity: int = 256  # DERIVED: bounded signal ring capacity
    histogram_buckets: int = 64  # DERIVED: bounded streaming histogram resolution

    half_f: float = 0.5  # DERIVED: exact midpoint factor 1/2
    eps_f: float = 1e-6  # DERIVED: numerical division guard
    min_sigma_ticks: float = 1e-3  # DERIVED: volatility floor in ticks
    k_min_dist: float = 0.25  # DERIVED: sub-tick distance floor for k intensity estimator

    gamma_base: float = 0.04  # TUNED: plateau sweep
    min_half_spread_ticks: float = 2.0  # TUNED: plateau sweep
    max_spread_pad: float = 1.5  # TUNED: plateau sweep
    flatten_slippage_ticks: int = 4  # TUNED: plateau sweep
    beta_ladder: float = 1.5  # TUNED: toxicity ladder exponent
    k_tau: float = 2.0  # TUNED: danger-to-risk-aversion coupling multiplier
    k_term: float = 2.5  # TUNED: terminal unwind multiplier
    alpha_term: float = 2.0  # TUNED: terminal exponential curvature
    k_probe: float = 2.0  # TUNED: danger decay in exponential probing
    unwind_start_fraction: float = 0.25  # SOURCE: SPEC §11 / notes 25% terminal zone
    unwind_horizon_mult: float = 2.0  # SOURCE: SPEC §11 T_unwind = 2 * |q| * tau_fill
    bunker_threshold: float = 0.80  # SOURCE: SPEC §3 / §11 danger threshold for BUNKER
    bunker_cooldown_ticks: int = 12  # DERIVED: cooldown ticks after BUNKER freeze
    max_drawdown_resets: int = 2  # SOURCE: SPEC §16 max peak resets per round
    default_k_intensity: float = 1.5  # DERIVED: initial arrival intensity prior before fills
    min_ladder_levels: int = 2  # DERIVED: minimum ladder depth
    penny_fade_ticks: int = 2  # SOURCE: SPEC §3 fade ticks against undercutters
    ping_pong_min_count: int = 3  # DERIVED: repeated same-tick fills to detect ping-pong

    enable_queue_hold: bool = True
    enable_drift_brake: bool = True
    enable_jitter: bool = True
    enable_ladder: bool = False  # TUNED: plateau sweep
    enable_ioc_sniper: bool = True
    enable_rival_tracking: bool = False

    def __post_init__(self) -> None:
        CP4Config(
            warmup=self.warmup,
            depth_percentile=self.p90,
            sweep_percentile=self.p95,
            whale_z=self.z_whale,
            aggressive_volume_fraction=self.aggressive_volume_fraction,
            k_min=self.k_min,
            k_max=self.k_max,
            freeze_jitter=self.freeze_jitter,
            deadband_jitter=self.deadband_jitter,
            deadband_ema_multiplier=self.deadband_multiplier,
            inventory_drift_multiplier=self.inventory_drift_multiplier,
            drift_window_ticks=self.drift_window_ticks,
            snipe_edge_fraction=self.snipe_fraction,
            rival_otr_fraction=self.otr_fraction,
            bunker_inventory_fraction=self.bunker_inventory_fraction,
            markout_horizon=self.markout_horizon,
            z_spike=self.z_spike,
            z_dd=self.z_dd,
            fee_floor_mult=self.fee_floor_mult,
            otr_max=self.otr_max,
            ema_alpha=self.ema_alpha,
            ring_capacity=self.ring_capacity,
            histogram_buckets=self.histogram_buckets,
            half_f=self.half_f,
            eps_f=self.eps_f,
            min_sigma_ticks=self.min_sigma_ticks,
            k_min_dist=self.k_min_dist,
            gamma_base=self.gamma_base,
            min_half_spread_ticks=self.min_half_spread_ticks,
            max_spread_pad=self.max_spread_pad,
            flatten_slippage_ticks=self.flatten_slippage_ticks,
            beta_ladder=self.beta_ladder,
            k_tau=self.k_tau,
            k_term=self.k_term,
            alpha_term=self.alpha_term,
            k_probe=self.k_probe,
            unwind_start_fraction=self.unwind_start_fraction,
            unwind_horizon_mult=self.unwind_horizon_mult,
            bunker_threshold=self.bunker_threshold,
            bunker_cooldown_ticks=self.bunker_cooldown_ticks,
            max_drawdown_resets=self.max_drawdown_resets,
            default_k_intensity=self.default_k_intensity,
            min_ladder_levels=self.min_ladder_levels,
            penny_fade_ticks=self.penny_fade_ticks,
            ping_pong_min_count=self.ping_pong_min_count,
            enable_ladder=self.enable_ladder,
        )
    @property
    def WARMUP(self) -> int:
        return self.warmup
    @property
    def Z_whale(self) -> float:
        return self.z_whale
    @property
    def Z_spike(self) -> float:
        return self.z_spike
    @property
    def Z_dd(self) -> float:
        return self.z_dd

def build_risk_params(exchange: ExchangeParams, config: Config | None = None) -> RiskParams:
    """Build RiskParams cleanly from ExchangeParams and Config."""
    cfg = config or Config()
    return RiskParams(
        q_max=exchange.q_max,
        lot_size=exchange.lot_size,
        fee_ticks=exchange.fee_ticks,
        z_dd=cfg.z_dd,
        window=cfg.warmup,
        fee_floor_mult=cfg.fee_floor_mult,
        otr_max=cfg.otr_max,
    )
