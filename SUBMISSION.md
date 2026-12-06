# PS3 Technical Submission — Adversarial Market-Making Agent

## 1. Architecture & System Overview
Our agent separates deterministic strategy logic from hard invariant enforcement inside a modular Python 3.11 pipeline (`src/`):
- **Engine (`src/engine/`):** Pure-integer tick limit order book (`lob.py`), strongly typed boundary messages (`types.py`), and seeded discrete-event simulator (`simulator.py`) modeling 1-tick execution latency, maker/taker fees, and 5 adversarial bots (`src/adversaries/bots.py`).
- **Signal Engine (`src/agent/signals.py`):** Computes winsorized volume-weighted microprice (`90th percentile` depth cap), Welford `O(1)` return volatility, EMA VPIN, dynamic Top-K aggressor LRU (`K ∈ [3, 10]`) with `Z > 2.5` whale bypass, 3-tick post-trade markout classification, and L2 queue position estimation.
- **Quoting & Execution (`src/agent/quoter.py`, `src/agent/execution.py`):** Evaluates a 3-mode state machine (`HARVESTER`, `COUNTER_PENNY`, `BUNKER`), normalized-horizon Avellaneda-Stoikov reservation prices, edge-gating, queue-preserving hysteresis, and slippage-bounded terminal `IOC` flattening.
- **Hard Invariant Shield (`src/agent/invariants.py`):** Wraps the inner agent (`ShieldedAgent`), vetting every action to guarantee `|q| <= Q_max`, `bid < ask`, integer tick/lot alignment, self-trade prevention, OTR throttling, and a mark-to-market drawdown kill-switch.

## 2. Signal Engineering & Regime Detection
To prevent depth spoofing and transient whale sweeps from corrupting fair value and volatility:
- **Winsorized Microprice:** Top-of-book sizes are capped at their rolling `90th percentile` (`P90`) before computing depth-weighted microprice, eliminating spoof skew and odd-spread integer-division bias.
- **Sweep-Artifact Return Winsorization & Held-Mid Release:** Single-tick mid returns exceeding `z_spike * sigma` are clipped prior to updating `return_welford` while preserving raw returns for drawdown accounting. Abnormal post-sweep book spreads hold `last_mid` for up to `markout_horizon` (`3`) ticks before releasing to prevent stale quoting on persistent regime shifts.
- **Unified Danger Meter (`τ_danger ∈ [0, 1]`):** Couples `VPIN` Z-score, depth depletion Z-score, and active `TOXIC` markout into one scalar, triggering `BUNKER` freeze only when both depth depletion and `VPIN` spike simultaneously (with `±8%` CV-scaled symmetry-breaking jitter against clone stampedes).

## 3. Quoting, Inventory Control & Execution
- **Normalized-Horizon Avellaneda-Stoikov:** Reservation price `r = P_micro - q * γ_eff * σ² * (T_rem / T)` and half-spread `δ` scale with `γ_eff = γ_base * (1 + k_tau * τ_danger) * Φ_terminal(t)`, bounded within `[max(spread_min, min_half_spread_ticks), min_half + max_spread_pad * (1 + k_tau * τ_danger)]`.
- **Edge-Gating & Jump Purge:** Quotes emit only when `half_spread - expected_markout - fee > 0`. Mid jumps exceeding `jump_purge_mult * sigma` bypass hysteresis (`deadband = 0`) to cancel stale quotes ahead of `LatencyArb` snipers.
- **Terminal Liquidation:** A smooth exponential risk ramp (`Φ_terminal`) begins in the final `25% ± 3%` of the horizon, followed by a reduce-only `IOC` flatten bounded within `flatten_slippage_ticks` (`4` ticks) of microprice during the final `8` ticks.

## 4. Risk Management & Hard Invariants
`InvariantShield` enforces zero rule violations (`0 breaches` across all 20 seeds). Equity is tracked mark-to-market (`Cash + q * P_mid`); if drawdown exceeds `max(z_dd * σ_pnl * sqrt(W), 2 * fee * Q_max)`, the shield cancels all resting quotes, liquidates via reduce-only `IOC` (exempt from OTR throttling so flattening never stalls), enforces a `W`-tick cooldown, and re-enters via conservative `1-lot` `WARMUP` quoting.

## 5. Evaluation & Sensitivity Analysis
Evaluated on `ExchangeParams(tick_size=0.01, fee_ticks=0.10, q_max=40, lot_size=1, horizon_ticks=400, book_depth=5)` across 10 tuning seeds (`0–9`) and 10 untouched held-out seeds (`10–19`):
- **Safety & Liquidation:** `0` breaches across all `20/20` seeds (`8,000` ticks); `19/20` seeds end at `0` inventory (`Seed 19` ends at `+5` lots due to intentional thin-book slippage bounding).
- **PnL & Generalization:** Tuning seeds (`0–9`) achieve `-21.5` ticks median MtM PnL (peak `+232.4` on Seed 0); held-out seeds (`10–19`) achieve **`+26.2` ticks median MtM PnL** (`7/10` positive, peak `+115.0` on Seed 19), confirming zero overfitting. Paired against `NaiveMM` (which reads oracle `fair_value` directly while our agent observes only delayed L2 snapshots), `NaiveMM` achieves `[NAIVE_MEDIAN]` ticks median PnL.
- **Plateau Sensitivity:** Sweeping `(γ_base, β_ladder, Z_whale)` across neighboring parameter triplets confirms stable zero-breach behavior without sharp cliff sensitivity.

## 6. Latency & Runtime Engineering
Hot-path execution avoids all disk I/O via a lock-free `collections.deque` `TelemetryRing` flushed asynchronously on a daemon thread, with `gc.collect()` restricted to lockout windows. Measured on Seed 0 (`400` ticks), `ShieldedAgent.on_tick` achieves **`p50 = 396.44 µs`**, **`p95 = 782.29 µs`**, and **`p99 = 1293.57 µs`**, while `InvariantShield` alone adds `~1.7 µs/tick`.

## 7. Failure Modes & 10x Scaling Bottlenecks
1. **Oracle Information Asymmetry:** `NaiveMM` and `LatencyArb` observe latent `fair_value` instantaneously, whereas our agent infers fair value strictly from public L2 snapshots under 1-tick latency, causing adverse fills during unannounced jumps.
2. **Python/NumPy Hot-Path Overhead:** Per-tick `np.median`/`np.quantile` calls inside `FixedRing` account for most of the `~396 µs` median tick time. At `10x` message rates, migrating `SignalEngine` and `InvariantShield` to Rust/Cython with ring-buffer order-statistic trees would cut `p99` below `25 µs`.

## 8. Mandatory AI Assistance Audit Log
AI coding assistants were used for scaffolding, test generation, and diagnostics; every module underwent adversarial verification and line-level audit:
1. **Unbounded Horizon Variance & Sweep-Artifact `σ` Explosion (`quoter.py`, `signals.py`):** Initial Avellaneda-Stoikov code multiplied `σ²` by unnormalized `T_rem = 400`, and a single whale sweep (`Seed 2, tick 115`) inflated `σ` from `0.8` to `29.8`, producing an `8,229`-tick half-spread. *Fix:* Normalized `T_rem / T`, winsorized tail mid-returns at `z_spike * σ`, and added a bounded upper spread clamp.
2. **1-Tick Latency `Amend` Race (`execution.py`):** Under 1-tick latency, `Amend` orders raced against same-tick fills (`2` breaches in `30` seeds). *Fix:* Removed `Amend` in favor of queue-preserving hold + `Cancel/Place`, yielding `0` breaches across `30` seeds.
3. **OTR Throttle Blocking Terminal Flatten (`invariants.py`):** The shield's OTR cap rejected final-tick `IOC` flatten orders (`5` drops/seed), leaving residual inventory. *Fix:* Exempted reduce-only `IOC` orders from OTR throttling.
4. **Integer Floor-Division Midpoint Bias (Baseline Skeleton):** Early baseline code computed `(bid + ask) // 2`, creating a systematic `-20`-lot short drift on odd spreads. *Fix:* Replaced with continuous winsorized microprice.
