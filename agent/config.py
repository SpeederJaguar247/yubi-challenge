"""CP4 immutable configuration (SPEC constants and exchange-derived risk inputs)."""
from __future__ import annotations

import math
import sys
import types
from dataclasses import dataclass
from typing import Optional

from engine.types import ExchangeParams


@dataclass(frozen=True, slots=True)
class CP4Config:
    warmup: int = 25  # SOURCE: SPEC §1 / §12 WARMUP
    depth_percentile: float = 0.90  # SOURCE: SPEC §3 / §12 rolling 90th percentile
    sweep_percentile: float = 0.95  # SOURCE: SPEC §3 / §12 rolling 95th percentile
    whale_z: float = 2.5  # SOURCE: SPEC §3 / §12 Z_whale
    aggressive_volume_fraction: float = 0.80  # SOURCE: SPEC §3 / §12
    k_min: int = 3  # SOURCE: SPEC §3 / §12 dynamic-K lower bound
    k_max: int = 10  # SOURCE: SPEC §3 / §12 dynamic-K upper bound
    freeze_jitter: float = 0.08  # SOURCE: SPEC §3 / §12 ±8% freeze jitter
    deadband_jitter: float = 0.03  # SOURCE: SPEC §4 / §12 ±3% unwind jitter
    deadband_ema_multiplier: float = 1.5  # SOURCE: SPEC §4 / §9 deadband multiplier
    inventory_drift_multiplier: float = 2.0  # SOURCE: SPEC §4 / §9 inventory drift 2 sigma
    snipe_edge_fraction: float = 0.25  # SOURCE: SPEC §4 / §12 / §13
    rival_otr_fraction: float = 0.85  # SOURCE: SPEC §4 / §12 observed-rival OTR cap
    bunker_inventory_fraction: float = 0.20  # SOURCE: SPEC §8 / §12 low-inventory trigger
    markout_horizon: int = 3  # SOURCE: SPEC §3 / prompt 3-tick markout
    z_spike: float = 2.5  # SOURCE: SPEC §13 Z_spike default
    z_dd: float = 2.5  # SOURCE: SPEC §16 value chosen by Master
    fee_floor_mult: float = 2.0  # SOURCE: SPEC §16 floor is 2 * fee * Q_max
    otr_max: float = 0.85  # SOURCE: SPEC §12 / §13 85% OTR cap
    ema_alpha: float = 0.05  # DERIVED: online standard EMA smoothing coefficient
    ring_capacity: int = 256  # DERIVED: fixed bounded signal ring capacity
    histogram_buckets: int = 64  # DERIVED: fixed bounded streaming histogram resolution

    def __post_init__(self) -> None:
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
        if self.ring_capacity < 1:
            raise ValueError("ring capacity must be positive")
        if not all(math.isfinite(x) for x in (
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
            self.markout_horizon,
            self.z_spike,
            self.z_dd,
            self.fee_floor_mult,
            self.otr_max,
            self.ema_alpha,
        )):
            raise ValueError("config values must be finite")


@dataclass(frozen=True, slots=True)
class Config:
    """Compatibility aggregate with concise spec names."""
    warmup: int = 25  # SOURCE: SPEC §1 / §12 WARMUP
    p90: float = 0.90  # SOURCE: SPEC §3 / §12 rolling 90th percentile
    p95: float = 0.95  # SOURCE: SPEC §3 / §12 rolling 95th percentile
    z_whale: float = 2.5  # SOURCE: SPEC §3 / §12 Z_whale
    aggressive_volume_fraction: float = 0.80  # SOURCE: SPEC §3 / §12
    k_min: int = 3  # SOURCE: SPEC §3 / §12 dynamic-K lower bound
    k_max: int = 10  # SOURCE: SPEC §3 / §12 dynamic-K upper bound
    freeze_jitter: float = 0.08  # SOURCE: SPEC §3 / §12 ±8% freeze jitter
    deadband_jitter: float = 0.03  # SOURCE: SPEC §4 / §12 ±3% unwind jitter
    deadband_multiplier: float = 1.5  # SOURCE: SPEC §4 / §9 deadband multiplier
    inventory_drift_multiplier: float = 2.0  # SOURCE: SPEC §4 / §9 inventory drift 2 sigma
    snipe_fraction: float = 0.25  # SOURCE: SPEC §4 / §12 / §13
    otr_fraction: float = 0.85  # SOURCE: SPEC §4 / §12 observed-rival OTR cap
    bunker_inventory_fraction: float = 0.20  # SOURCE: SPEC §8 / §12 low-inventory trigger
    markout_horizon: int = 3  # SOURCE: SPEC §3 / prompt 3-tick markout
    z_spike: float = 2.5  # SOURCE: SPEC §13 Z_spike default
    z_dd: float = 2.5  # SOURCE: SPEC §16 value chosen by Master
    fee_floor_mult: float = 2.0  # SOURCE: SPEC §16 floor is 2 * fee * Q_max
    otr_max: float = 0.85  # SOURCE: SPEC §12 / §13 85% OTR cap
    ema_alpha: float = 0.05  # DERIVED: online standard EMA smoothing coefficient
    ring_capacity: int = 256  # DERIVED: fixed bounded signal ring capacity
    histogram_buckets: int = 64  # DERIVED: fixed bounded streaming histogram resolution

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


def build_risk_params(exchange: ExchangeParams) -> object:
    """Build RiskParams from exchange inputs and CP4 risk constants."""
    import importlib

    src_module = sys.modules.setdefault("src", types.ModuleType("src"))
    src_module.__path__ = []  # type: ignore[attr-defined]
    agent_module = sys.modules.setdefault("src.agent", types.ModuleType("src.agent"))
    agent_module.__path__ = []  # type: ignore[attr-defined]
    engine_module = sys.modules.setdefault("src.engine", types.ModuleType("src.engine"))
    engine_module.__path__ = []  # type: ignore[attr-defined]

    engine_types = importlib.import_module("engine.types")
    sys.modules.setdefault("src.engine.types", engine_types)
    interface = importlib.import_module("agent.interface")
    sys.modules.setdefault("src.agent.interface", interface)

    invariants = importlib.import_module("agent.invariants")
    risk_type = invariants.RiskParams
    config = Config()
    return risk_type(
        q_max=exchange.q_max,
        lot_size=exchange.lot_size,
        fee_ticks=exchange.fee_ticks,
        z_dd=config.z_dd,
        window=config.warmup,
        fee_floor_mult=config.fee_floor_mult,
        otr_max=config.otr_max,
    )
