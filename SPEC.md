---
title: Yubi Challenge PS3 - Adversarial Market-Making Agent Spec
tags: [yubi-challenge, quant, market-making, hft, architecture]
deadline: Sunday 5:00 PM IST
---

# System Prompt & Technical Spec: Adversarial Market-Making Agent

Act as a senior quantitative systems engineer. Build a complete, production-grade, reproducible repository for **Yubi Engineering Campus Challenge — Problem Statement 3 (Adversarial Market-Making Agent)** + **Bonus Live Head-to-Head Tournament**.

## 1. Non-Negotiable Constraints & Evaluation Rubric
- **Tech Stack:** Python 3.11 + NumPy + Pytest + Docker + `Makefile` (`make run` executes end-to-end simulation, baseline comparison, and invariant tests in **< 3 minutes**).
- **Rubric Priorities:** 35% Correctness & System Invariants | 25% Software Engineering Rigor | 20% Quantitative Optimization | 20% Live Technical Defense.
- **Strict Mandates:** Zero hardcoded magic numbers or overfitted lookup tables (disqualification risk); deterministic random seeds for tests; cold-start `WARMUP` guard (first `25` ticks with `1-unit` wide quotes until rolling stats stabilize).
- **Latency & Telemetry:** Hot-path execution `< 30µs/tick` using vectorized NumPy. Zero synchronous disk I/O or string encoding in the hot loop—push raw numerical tuples `(tick, bid, ask, inv, mtm_pnl, mode)` to a lock-free `collections.deque` ring buffer and flush asynchronously on a background thread.

## 2. Repository Architecture
```text
yubi-challenge-mm/
├── Dockerfile              # Pinned Python 3.11 environment
├── Makefile                # `make run` runs tests + head-to-head benchmark < 3 min
├── README.md               # Architecture flow & 1-command run instructions
├── SUBMISSION.md           # < 800 words write-up + Mandatory AI Audit Log (Sec 8)
├── src/
│   ├── engine/lob.py       # FIFO Limit Order Book + Matching Engine (partial fills, IOC, GTC)
│   ├── adversaries/bots.py # 5 bots: NaiveMM, NoiseTrader, PennyJumper, SleeperWhale, LatencyArb
│   ├── agent/
│   │   ├── config.py       # Dimensionless statistical multipliers only (no magic thresholds)
│   │   ├── signals.py      # Winsorized Microprice, Dynamic LRU + Welford Whale Bypass, Markout
│   │   ├── quoter.py       # Avellaneda-Stoikov + 3-Mode State Machine + Toxicity Ladder
│   │   ├── execution.py    # Queue-preserving hysteresis, Conveyor Belt, IOC Sniper, Penalty Recovery
│   │   └── invariants.py   # Hard risk/math guardrails (35% of grade)
│   ├── telemetry.py        # Lock-free deque ring buffer + async background writer
│   └── main.py             # Head-to-head benchmark + 10-seed plateau sweep
└── tests/
    └── test_invariants.py  # Automated Pytest suite proving zero invariant breaches
```

## 3. Core Quantitative & Self-Calibrating Formulas (Zero Magic Numbers)
All market-specific thresholds derive online from live simulator statistics after the 25-tick `WARMUP`:
1. **Winsorized Volume-Weighted Microprice:** Cap top-of-book bid/ask depth at the rolling `90th percentile` to prevent spoofed depth skew, then compute volume-weighted fair value.
2. **Dynamic Top-K LRU + Welford Whale Bypass (`Z > 2.5`):**
   - Exclude self-orders (`agent_id`) to avoid self-scaring; track self-impact in a separate buffer.
   - Only admit external trades `> 1.0×` rolling median size into the LRU (blocks chaff flooding).
   - Set LRU size `K` dynamically to the count of unique signatures driving `80%` of recent aggressive volume (clamped to `[3, 10]`).
   - Update trade volume mean/variance online via Welford's algorithm; any trade with `Z > 2.5` bypasses directly to Slot #1 of the LRU.
3. **Counterparty Markout & Flow Interception:**
   - Track 3-tick post-trade markout per active signature to classify benign "partner" noise flow (flat drift -> tighten spread & expand scout size) vs. toxic predators.
   - If two bots repeatedly ping-pong at the exact same price with zero drift, step 1 tick inside to intercept via price priority.
4. **Avellaneda-Stoikov + 3-Mode State Machine:**
   - Modes: `HARVESTER` (two-sided spread capture), `COUNTER_PENNY` (fade 2 ticks against 1-tick undercutters, never crossing below `Spread_min = 2*Fees + Tick + Buffer`; execute compliant `1-unit` real micro-probes), `BUNKER` (one-sided quoting during directional sweeps, or full Cancel-All Freeze only when **both** depth drops `> 2.5σ` **and** executed `VPIN` spikes).
   - Symmetry-breaking jitter (`±8%` seeded per instance) on freeze/deadband thresholds to prevent synchronized herd crashes against clones.
5. **Toxicity-Weighted Conveyor-Belt Ladder:**
   - Remaining risk budget: `Q_avail = max(0, Q_max - |q|)`.
   - Dynamic ladder depth: `N = p95_sweep_levels + 1` (rolling 95th percentile of single-tick sweep depth).
   - Level weights (`i = 1..N`): `w_i = i^(β * τ)` where `τ ∈ [0, 1]` is normalized toxicity—flat weights in calm markets, deep-weighted in toxic markets, spaced by rolling volatility `σ`.
   - **Conveyor Promotion:** When Level 1 fills, leave Levels 2..N untouched so Level 2 promotes naturally with full FIFO timestamp priority; append a new back rung once markout stabilizes.
   - **Cascade Tripwire:** Cancel all deeper rungs immediately (`0ms`) if 2 consecutive ladder rungs fill within 1 tick window.

## 4. Queue-Preserving Execution & Red-Team Counter-Patches
- **Hysteresis Deadband:** Hold orders in the front 25% of a calm queue; require price shift `> 1.5 × EMA(|ΔP_micro|)` for routine updates; trim size in-place (preserving queue priority) when scaling down; fire `0ms` cancel only on toxicity spikes.
- **Inventory-Velocity Brake:** Pause replenishment on one side if 10-tick net inventory drift exceeds `2.0 × √10 × q_avg` (blocks slow-drip inventory stuffing).
- **Penalty-State & Rival Lockout Exploitation:**
  - *If penalized:* Monitor resting fills/inventory drift, pre-stage a Tick-Zero escape order, run `deque` flush + `gc.collect()` during downtime, and expand deadband by `+1 tick` on exit.
  - *If a rival freezes (penalized):* Snipe genuinely stale quotes strictly via **capped `IOC` orders** (`size <= min(Stale_Qty, 0.25 * Kelly * Q_avail)`, price capped at `Stale_Price`) while pulling nearby own asks ("Stampede Fade"). Crowd-source exchange rate limits by capping own OTR at `85%` of observed rival freeze rates.
- **Adaptive Terminal Flattening:** Start gentle inventory skewing at `T_unwind = 2.0 × |q| × τ_fill` ticks before round end (with `±3%` jitter to prevent front-running), ramping `γ` exponentially in the final stretch to finish at `q = 0`.

## 5. Hard Invariant Shield (`invariants.py` — 35% of Grade)
Non-bypassable wrapper enforcing:
1. `|q| <= Q_max` (accounting accurately for partial fills).
2. Mark-to-Market Equity (`Cash + q * P_mid`) drawdown kill-switch (never raw cash).
3. Strict quote separation (`Bid < Ask`, zero self-trades) and valid tick rounding (bids down, asks up).
4. Dynamic OTR rate-limit throttling.

## 6. Build & Verification Workflow
1. Build all modules cleanly with strict type hints and pinned dependencies.
2. Run untuned formulas "as-is" against `NaiveMM` + the 4 adversarial bots; verify 100% `pytest` invariant pass rate.
3. Run an automated **10-seed plateau grid sweep** across `(γ, β, Z_whale)`, select the flattest cross-seed Sharpe plateau (zero single-seed overfitting), and output benchmark tables for `SUBMISSION.md`.

## 7. The 6 Red-Team Counter-Patches (Missing details):
1. Median Trade-Size Filter (> 1.0× median) before admitting trades into the Top-K LRU (blocks chaff flooding).
2. Self-Impact Separate Buffer (tracking your own fills separately to measure your own price impact & front-runners without poisoning the external LRU).

 ## 8. Clone Symmetry-Breaking ("First-Out-of-the-Bunker"):
1. If |q| < 0.2 * Q_max after a crowd freeze, cut BUNKER cooldown in half and re-enter early with a 1-unit wide scout to capture uncontested spreads.

 ## 9. Exact Self-Calibrating Formulas (Replacing Remaining Priors):
1. N = p95_sweep_levels + 1 (ladder depth).
2. Deadband > 1.5 × EMA(|ΔP_micro|) (Roll bounce filter).
3. 10-tick drift pause > 2.0 × √10 × q_avg (binomial 2σ bound).
4. T_unwind = 2.0 × |q| × τ_fill (empirical fill-horizon flattening).

 ## 10. Yubi-Specific Submission Metadata (SUBMISSION.md Requirements):
1. Strict 800-word cap, 8 mandatory headers (including Section 8: AI Assistance Audit Log documenting at least one AI flaw/magic-number bug you diagnosed and fixed), and pinned requirements.txt / pyproject.toml.
