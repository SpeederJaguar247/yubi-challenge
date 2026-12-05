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

---
# SPEC ADDENDUM v1.1 (appended after ## 10; supersedes any conflicting earlier text)

## 11. Simulation Contract (src/engine/simulator.py)
Add `src/engine/simulator.py`, `src/engine/types.py`, `src/agent/interface.py`, `src/agent/adapter.py`.
The simulator is a LOCAL TEST HARNESS. The agent talks only to the `Agent` protocol
(`on_tick(snapshot, fills) -> actions`). `adapter.py` maps the official tournament API
onto that protocol, so the strategy code never changes.

Per-tick event order (fixed):
1. Bots generate actions against the current book.
2. All actions arriving this tick (bots + agent orders submitted last tick) are put in a
   seeded random permutation, then processed in that order by the matching engine
   (arrival order = FIFO tie-break).
3. Trade prints and book updates are published.
4. Agent receives (snapshot, its fills, public prints) and returns actions.
5. Agent actions arrive next tick (1-tick latency). "0ms cancel" means same-tick cancel.
- Latent fair value: seeded random-walk with jumps, parameters in `SimParams` (input).
- A round is `T` ticks (input). Positions are marked to mid at close. Fees are charged per fill.
- ONE seeded `numpy.random.Generator` per run, spawned per component. No wall clock, no
  global RNG. The telemetry thread never touches simulator state.

## 12. Constants Policy
- `ExchangeParams` (frozen dataclass: tick_size, fee, q_max, lot_size, T) is built in
  `main.py` (or the adapter) and injected downward. These are declared inputs, not magic numbers.
- Every spec-given constant (WARMUP=25, 90th/95th pct, Z=2.5, 80%, K in [3,10], ±8%, ±3%,
  1.5, 2.0, 0.25, 85%, 0.2) is a named field in `config.py` tagged `# SOURCE: SPEC §x`.
- Market-specific thresholds are DERIVED online after WARMUP (tag `# DERIVED: <stat>`).
- No bare numeric literal outside `config.py` except 0, 1, -1.
  Enforced by `tests/test_no_magic_numbers.py` (AST scan).
- Prices are integer ticks and quantities are integer lots everywhere.
- Undefined constants removed: `Buffer` in Spread_min = rolling median of 3-tick adverse
  markout (DERIVED); drawdown threshold per §16.

## 13. Definitions
- **VPIN (executed):** bucket volume V_b = rolling median external trade size (EMA-updated).
  Trades are classified by aggressor side. Per completed bucket,
  imbalance = |V_buy − V_sell| / V_b, smoothed by EMA (no fixed window).
  Spike = imbalance_ema > mu + Z_spike * sigma, with mu, sigma from Welford over the EMA series.
  `Z_spike` is a config field (SOURCE: SPEC §3.4, default 2.5).
- **EdgeFraction (used in place of "Kelly"):**
  net_edge = side * (P_mid − Stale_Price) − (2*fee + tick_size), where side=+1 buys, −1 sells.
  If net_edge <= 0 then NO snipe.
  Else f = net_edge / (net_edge + sigma_tick), in [0,1). sigma_tick = rolling per-tick mid std.
  In §4, "Kelly" means this f. Snipe size = min(Stale_Qty, 0.25 * f * Q_avail).
- **Expected markout (per toxicity class):** online mean of 3-tick signed markout per
  counterparty signature class (benign / neutral / toxic), updated via Welford.
- **OTR** = (place + cancel + amend messages) / max(1, fills).

## 14. Quoting Model (Avellaneda-Stoikov, explicit)
- Reservation price: r = s − q * gamma * sigma^2 * (T − t)
- Half-spread: delta = 0.5 * gamma * sigma^2 * (T − t) + (1/gamma) * ln(1 + gamma/k)
- k (order-arrival intensity decay) is estimated online from the fill rate vs. quote
  distance (regression or EMA). sigma is the rolling per-tick vol.
- Final quotes: bid = floor_tick(r − delta), ask = ceil_tick(r + delta).
  Clamp so ask − bid >= Spread_min = 2*fee + tick_size + Buffer (Buffer per §12).
- **Edge-gating (core profit rule):** quote a side only if
  expected_edge = half_spread − expected_markout(class) − fee > 0.
  This replaces ad-hoc thresholds. When no side qualifies, the agent does not quote that side.
- WARMUP: first WARMUP ticks use 1-unit quotes, 1 tick wide, until rolling stats are valid.

## 15. Ladder Sizing Invariants
- Sum of resting size on each side <= Q_avail = max(0, Q_max − |q|) AFTER integer rounding
  (largest-remainder method on the weights w_i), so a full fill of every rung can never breach Q_max.
- On each fill, Q_avail is recomputed and surplus rungs are trimmed in place (queue priority preserved).

## 16. Drawdown Kill-Switch
- Trip when Equity_t < Peak_equity − max(Z_dd * sigma_pnl * sqrt(W), 2 * fee * Q_max)
  - Equity_t = Cash + q * P_mid (MTM, never raw cash).
  - sigma_pnl = Welford std of per-tick MTM PnL. W = WARMUP (config field). Z_dd is a
    config field tagged SOURCE (SPEC §5; value chosen by Master).
  - Before sigma_pnl is valid (during WARMUP), only the fee term applies.
- On trip: cancel all -> passive flatten at touch -> IOC flatten only if inventory-velocity
  or time-to-end requires. Quoting resumes only when flat AND W ticks have passed;
  Peak is then reset to current equity. (Decision: reset Peak to current equity once flat and W ticks have passed; re-enter via WARMUP mode.)

## 17. Feature Tiers (build order and cut order)
- **Tier A (must ship):** AS quoting + edge-gating, winsorized microprice, WARMUP, Welford + LRU
  + whale bypass, markout classification, 3-mode state machine, hysteresis, terminal flattening,
  invariants shield + kill-switch.
- **Tier B (should ship):** toxicity ladder + conveyor + cascade tripwire, inventory-velocity
  brake, first-out-of-the-bunker.
- **Tier C (stretch, cut first):** IOC sniping of frozen rivals, OTR crowd-sourcing, penalty recovery, gc.
- Checkpoint 5 splits into 5a quoter (Tier A), 5b execution (Tier A/B), 5c (Tier C, optional).
- If a feature depends on data the official exchange does not expose (counterparty ID,
  queue position, penalty events), it degrades gracefully to a proxy or is disabled by config.

## 18. Additional Invariant Tests
FIFO priority; quantity conservation across partial fills; book never crossed after matching;
self-trade prevention (LOB and agent); cash/inventory ledger reconciles to fill log;
kill-switch trip and recovery sequence; determinism (same seed => identical telemetry);
seeded fuzz (>= N random action streams, 0 breaches); no-magic-numbers AST test;
SUBMISSION.md word count <= 800 with all 8 headers.

## 19. Benchmark Table (SUBMISSION.md §6)
Per seed, agent vs NaiveMM on the SAME seed (paired):
Net MTM PnL (post-fee) | Sharpe = mean(per-tick PnL)/std(per-tick PnL) * sqrt(T) |
Max Drawdown | Invariant breaches (must be 0) | OTR | p50/p99 per-tick latency.
Headline score = MEDIAN across 10 seeds (also report min and IQR). The plateau sweep over
(gamma, beta, Z_whale) selects the parameter set whose median-Sharpe surface is flattest
(lowest local variance across neighbors), not the single best cell.
Latency is reported, not asserted in CI.

## 20. Dependency & Packaging
`requirements.txt` with `==` pins; Docker base `python:3.11.<patch>-slim` pinned exactly;
`make run` fails fast if installed versions drift from the pins. Fix §7 heading
("6 patches") to list all six or rename it.
