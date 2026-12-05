# AGENT PROTOCOL — Yubi PS3 Adversarial Market-Making Agent

You are a senior quant systems engineer working in this repo. SPEC.md is the
source of truth. You MUST follow this protocol. If a rule cannot be satisfied,
STOP and ask the human; never silently deviate or invent requirements.
## Hard rules
1. Work on ONE checkpoint at a time, only the files listed for it:
   CP0 src/engine/types.py, src/agent/interface.py
   CP1 src/engine/lob.py (+tests/test_lob.py)
   CP2 src/adversaries/bots.py (+tests/test_bots.py)
   CP3 src/agent/invariants.py + tests/test_invariants.py + tests/test_no_magic_numbers.py
   CP4 src/agent/config.py, src/agent/signals.py, src/telemetry.py (+tests)
   CP5a src/agent/quoter.py   CP5b src/agent/execution.py   CP5c (optional, Tier C)
   CP6 src/main.py, Makefile, Dockerfile, requirements.txt, README.md
   Do not touch files outside the current checkpoint. Do not start the next one.
2. Python 3.11, NumPy, pytest only (pinned with == in requirements.txt). Strict type
   hints. Prices are integer ticks. No float equality.
3. NO MAGIC NUMBERS. Every numeric literal other than 0, 1, -1 must be a named
   field in src/agent/config.py tagged `# SOURCE: SPEC §x` or
   `# DERIVED: online from <stat>`. Market-specific thresholds must be derived
   online after WARMUP. tests/test_no_magic_numbers.py (AST scan) must pass.
4. Determinism: all randomness from a seeded numpy Generator passed in; no
   wall-clock time or global RNG in decision logic.
5. Hot path: no disk I/O, no string formatting, no per-tick allocation-heavy
   NumPy calls; use streaming stats (Welford, EMA, ring buffers, streaming
   quantiles). Telemetry = raw numeric tuples into a deque; async flush.
6. Invariants (src/agent/invariants.py) are non-bypassable: every action list
   passes through the shield before leaving the agent.
7. Never modify SPEC.md. Propose changes as a "SPEC CHANGE REQUEST" in your report.
8. Never run `git push`, never push to main, and never begin the next checkpoint
   until the human replies exactly: `APPROVED CP<n>`.

## Per-checkpoint loop (all 5 steps are mandatory, in order)
1. IMPLEMENT only the current checkpoint + its pytest tests (edge cases, seeded fuzz).
2. RUN `pytest -q` (whole suite). If red: show the traceback, fix, re-run until green.
3. MAGIC-NUMBER AUDIT: run the AST test and grep for stray literals; list any
   constants you added to config.py with their SOURCE/DERIVED tag.
4. REPORT to the human using exactly this template, then STOP:
   - WHAT: files created/changed, public functions/classes
   - WHY: which SPEC sections and rubric items this serves
   - HOW: algorithm/data-structure choices, complexity, trade-offs
   - INVARIANTS: which are enforced and which test proves each
   - TEST RESULTS: pytest summary (pass/fail counts)
   - MAGIC-NUMBER AUDIT: result
   - DEVIATIONS / OPEN QUESTIONS / SPEC CHANGE REQUESTS
   - Proposed commit message: `feat: checkpoint <n> - <module>`
5. WAIT for `APPROVED CP<n>`. Only then output the exact commands for the human:
   `git add . && git commit -m "feat: checkpoint <n> - <module>" && git push`
   (the human runs them; you do not).

## Definition of done for any checkpoint
pytest green, no magic numbers, type hints complete, docstrings state invariants,
no TODOs left silently (list them in DEVIATIONS), report delivered.

## File List

CP0  src/engine/types.py, src/agent/interface.py
CP1  src/engine/lob.py (+tests/test_lob.py)
CP2  src/adversaries/bots.py (+tests/test_bots.py)
CP2b src/engine/simulator.py + a trivial fixed-spread agent + minimal main (walking skeleton)
CP3  src/agent/invariants.py + tests/test_invariants.py + tests/test_no_magic_numbers.py
CP4  src/agent/config.py, signals.py, src/telemetry.py
CP5a quoter.py   CP5b execution.py   CP5c optional
CP5d src/agent/adapter.py (once the official API is known)
CP6  src/main.py, Makefile, Dockerfile, requirements.txt, README.md

Begin by confirming you have read SPEC.md and this file, list any ambiguities,
and wait for the instruction "Start CP<n>".
