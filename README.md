# Yubi Challenge — Adversarial Market-Making Agent (PS3)

A deterministic, zero-magic-number market-making agent with a hard `InvariantShield`, streaming microstructure signals (`SignalEngine`), normalized-horizon Avellaneda-Stoikov quoting (`QuotingEngine`), and queue-preserving execution (`ExecutionEngine`).

## Repository Layout

- `src/engine/` — Pure-integer tick limit order book (`lob.py`), types (`types.py`), and seeded discrete-event simulator (`simulator.py`).
- `src/adversaries/` — Seeded benchmark & adversarial participants (`NaiveMM`, `NoiseTrader`, `PennyJumper`, `SleeperWhale`, `LatencyArb`).
- `src/agent/` — Immutable tagged configuration (`config.py`), streaming estimators (`signals.py`), hard invariant shield (`invariants.py`), quoting brain (`quoter.py`), and execution engine (`execution.py`).
- `src/telemetry.py` — Lock-free `deque` ring buffer with async background sink.
- `src/main.py` — Paired 10-seed benchmark vs. `NaiveMM`, plateau sensitivity sweep, and hot-path latency profiler.
- `tests/` — Unit, invariant, AST no-magic-number, and multi-seed simulation tests.

## Quickstart

```bash
# Run full test suite + paired benchmark + latency report
make run

# Or run via Docker (Python 3.11)
docker build -t yubi-mm .
docker run --rm yubi-mm
```
