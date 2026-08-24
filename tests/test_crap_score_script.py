"""Regression tests for the gauntlet's crap_score.py coverage measurement.

Locks in the per-function semantics: coverage comes from coverage.py's
``functions[*].summary.percent_statements_covered`` keyed by ``start_line``;
the physical-line span heuristic is fallback-only; Class blocks are never
scored; and the CLI exits nonzero exactly when a function exceeds the
threshold. Without these, the measurement could silently regress to the
span heuristic, which undercounts any function containing multi-line
literals (a 20-line dict records one executed statement).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / ".claude" / "skills" / "code-quality-gauntlet" / "scripts" / "crap_score.py"

# Line map by construction: def scored=1 ... return -1=10; class Wrapper=13,
# def method=14. The dict literal spans lines 3-7 but is ONE statement.
MODULE_TEXT = '''\
def scored(value):
    """CC 2: one multi-line literal dominates the physical span."""
    mapping = {
        "k00": 0, "k01": 1, "k02": 2,
        "k03": 3, "k04": 4, "k05": 5,
        "k06": 6, "k07": 7, "k08": 8,
    }
    if value in mapping:
        return mapping[value]
    return -1


class Wrapper:
    def method(self):
        return 1
'''


def _load_script():
    spec = importlib.util.spec_from_file_location("crap_score_under_test", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_module(tmp_path: Path) -> Path:
    pkg = tmp_path / "src"
    pkg.mkdir()
    mod = pkg / "mod.py"
    mod.write_text(MODULE_TEXT, encoding="utf-8")
    return mod


def _coverage(mod: Path, with_functions: bool) -> Path:
    """Coverage report where only line 1 executed (the ``def``)."""
    filedata = {"executed_lines": [1]}
    if with_functions:
        filedata["functions"] = {
            "scored": {"start_line": 1, "summary": {"percent_statements_covered": 100.0}},
            "method": {"start_line": 14, "summary": {"percent_statements_covered": 100.0}},
        }
    path = mod.parent / ("functions.json" if with_functions else "no_functions.json")
    path.write_text(json.dumps({"files": {str(mod): filedata}}), encoding="utf-8")
    return path


def test_per_function_coverage_preferred_over_span_heuristic(tmp_path):
    script = _load_script()
    mod = _write_module(tmp_path)

    covered, per_function = script.load_coverage(_coverage(mod, with_functions=True))
    results = script.analyze(str(mod.parent), covered, per_function=per_function)

    scored = next(r for r in results if r["function"] == "scored")
    # Span heuristic would say 10% (one executed physical line of ten);
    # per-function data says 100% because the literal is a single statement.
    assert scored["coverage_pct"] == 100.0
    assert scored["crap"] == pytest.approx(2.0)  # CC 2 fully covered -> score == CC


def test_class_blocks_are_never_scored(tmp_path):
    script = _load_script()
    mod = _write_module(tmp_path)

    covered, per_function = script.load_coverage(_coverage(mod, with_functions=True))
    names = {r["function"] for r in script.analyze(str(mod.parent), covered, per_function)}

    assert names == {"scored", "method"}  # no "Wrapper" pseudo-function


def test_span_heuristic_still_backstops_reports_without_functions(tmp_path):
    script = _load_script()
    mod = _write_module(tmp_path)

    covered, per_function = script.load_coverage(_coverage(mod, with_functions=False))
    assert per_function == {}  # fallback mode engaged

    results = script.analyze(str(mod.parent), covered, per_function=per_function)
    scored = next(r for r in results if r["function"] == "scored")
    assert scored["coverage_pct"] == pytest.approx(10.0, abs=0.1)  # 1 of 10 physical lines


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], capture_output=True, text=True, check=False
    )


def test_cli_exit_codes_enforce_threshold(tmp_path):
    mod = _write_module(tmp_path)

    fully_covered = _run_cli(
        [
            str(mod.parent),
            "--coverage",
            str(_coverage(mod, with_functions=True)),
            "--threshold",
            "5",
        ]
    )
    assert fully_covered.returncode == 0

    uncovered_report = tmp_path / "uncovered.json"
    uncovered_report.write_text(json.dumps({"files": {str(mod): {"executed_lines": []}}}))
    uncovered = _run_cli([str(mod.parent), "--coverage", str(uncovered_report), "--threshold", "1"])
    assert uncovered.returncode == 1
    assert "exceed threshold" in uncovered.stdout
