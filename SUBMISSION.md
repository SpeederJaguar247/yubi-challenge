# Problem 3 – Adversarial Market-Making Agent

**GitHub Repository Link:** https://github.com/SpeederJaguar247/yubi-challenge-mm
**Target Commit Hash:** d8944ca49b3af62a63eb15cf655e7d83c8553c06

## 1. Problem Definition
Build an automated market maker that earns spread while surviving adverse selection: informed sweeps, penny-jumpers, latency snipers, inventory stuffing. Constraints: bounded inventory, mark-to-market (MtM) risk control, reproducible runs. Safety is scored first.

## 2. Solution Approach with usecase
1. Each tick the agent receives a snapshot, fills and prints, and returns actions that land one tick later.
2. Signals estimate fair value, volatility, toxicity and flow concentration.
3. The quoter picks a mode and prices both sides; execution turns the plan into orders.
4. Every action passes a non-bypassable invariant shield.

Trade-off: safety over activity. Tick shares: HARVESTER 11.6%, WARMUP 12.5%, BUNKER 39.8%, not quoting 33.4%, which limits fills but bounds losses.

## 3. User Interface Design
Not applicable: headless. `make run` prints a paired benchmark table.

## 4. System Architecture & Technical Approach
Pipeline: `lob.py` (FIFO book, integer-tick levels, cancel-newest self-trade prevention) → `simulator.py` (seeded, 1-tick latency, five bots) → `signals.py` → `quoter.py` → `execution.py` → `invariants.py`.

- Fair value: volume-weighted microprice with depth capped at the rolling 90th percentile (anti-spoof).
- Quoting: Avellaneda-Stoikov reservation price and half-spread with variance scaled by remaining horizon, clamped to a floor and a toxicity-scaled cap; a side is quoted only if expected edge (half-spread − expected markout − fee) is positive.
- Flow: Welford statistics, a Top-K LRU of aggressors with a Z>2.5 whale bypass and median-size chaff filter, 3-tick markout classification, EMA-based VPIN.
- Modes: WARMUP, HARVESTER, COUNTER_PENNY, BUNKER. Terminal: risk ramp, then slippage-bounded reduce-only IOC.
- Streaming statistics, no per-tick percentile calls; telemetry ring buffer unit-tested.

Every constant is a named, tagged field in `config.py`; an AST test rejects other numeric literals in `src/agent/`.

## 5. Invariants, Concurrency & Edge Conditions
Enforced by `InvariantShield` on every action: |q| ≤ Q_max counting worst-case fills of all resting and in-flight orders; own bid < own ask (zero self-trades); GTC never crosses the touch; integer ticks and lots; OTR throttle (flattening IOC exempt); MtM drawdown kill-switch (cancel all, reduce-only, re-enter via WARMUP when flat). Orders stay in the ledger until a later tick proves them dead (cancel/fill races).

Tests (81): FIFO, partial fills, seeded fuzz, bad-action injection, crash trips kill-switch, determinism.

## 6. Empirical Benchmarks & Performance Metrics
Environment: tick 0.01, fee 0.10, Q_max 40, lot 1, horizon 400, depth 5; seeded; paired with NaiveMM on the same seeds.

| Metric | Agent | NaiveMM |
|---|---|---|
| Median MtM, seeds 0–9 | −21.5 | +133.9 |
| Worst seed | −218.6 | −1154.6 |
| Median MtM, held-out 10–19 | +26.2 | not run |

Breaches: 0 on all 20 seeds. Ending inventory 0 on 19 of 20. Sharpe proxy −0.31; median OTR 4.8 messages/fill. NaiveMM pays no fees in this simulator (about 17 ticks/seed advantage).

Latency (agent `on_tick`, seed 0): p50 413 µs, p95 875 µs, p99 1636 µs. This misses the 30 µs target; reported, not asserted.

The agent is safe but not profitable versus the baseline. A three-cell sweep over (γ, β, Z_whale) gave −47.6, +33.2, −28.8: no stable plateau, so defaults were kept. A re-entry pricing experiment lowered held-out PnL (+26.2 → +12.5) and was reverted.

## 7. Trade-Off Analysis & Scalability Limits
- Heavy BUNKER time: the danger threshold likely triggers too easily; calibrate against markout.
- Size reductions currently cancel/replace (Amend removed to avoid fill races), losing queue priority.
- Not implemented: penalty-lockout escape, rival-freeze sniping; ladder off by default.
- At 10× load the bottleneck is Python per-tick latency; remedy is a compiled hot path (Rust/Cython) with Python as strategy layer.
- Docker build not verified end to end: pip failed with PyPI SSL errors in the Codespace network, though the pinned wheels download on the host and `make run` passes in a venv.

## 8. AI Assistance Audit Log
Tools: Claude (invariants, review), Gemini (harness, quoter), GitHub Copilot (signals, config, telemetry), Kimi (early book draft).

Flaws found and fixed:
1. **Crossed book:** the order book skipped its own resting orders and matched deeper, resting a bid above its own ask. Fixed: cancel-newest self-trade prevention plus a test.
2. **Kill-switch blind spot:** a crash was added to the volatility estimate before the threshold check, raising its own limit so it tripped late. Fixed: test against the prior window, add the new loss afterwards.
3. **Lost cancels:** one malformed action raised mid-filter after earlier actions had updated the ledger, dropping forced cancels and under-counting exposure (agent bought 20 with Q_max 10). Fixed: per-action isolation.
4. **Volatility blow-up:** a whale sweep gap fed the volatility estimator, producing an 8,229-tick half-spread. Fixed: winsorized returns plus a held-mid release rule.
