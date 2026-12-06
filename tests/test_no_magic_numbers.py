"""AST scan: agent logic may contain no numeric literal except 0, 1, -1 (SPEC §12).

Scope: src/agent/**, excluding config.py (the one place constants live).
"""
import ast
from pathlib import Path
from typing import List, Tuple

ALLOWED = {0, 1, -1}
AGENT_DIR = Path(__file__).resolve().parent.parent / "src" / "agent"


def find_literals(source: str) -> List[Tuple[int, object]]:
    bad = []
    for node in ast.walk(ast.parse(source)):
        if (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
                and not isinstance(node.value, bool) and node.value not in ALLOWED):
            bad.append((node.lineno, node.value))
    return bad


def test_scanner_flags_and_allows():
    assert find_literals("x = 3 * 2.5") == [(1, 3), (1, 2.5)]
    assert find_literals("x = 0 + 1 - 1 + 0.0 + -1") == []
    assert find_literals("x = True; y = 'a2'") == []


def test_agent_code_has_no_magic_numbers():
    offenders = {}
    for path in sorted(AGENT_DIR.rglob("*.py")):
        if path.name == "config.py":
            continue
        bad = find_literals(path.read_text())
        if bad:
            offenders[str(path.relative_to(AGENT_DIR))] = bad
    assert not offenders, offenders
