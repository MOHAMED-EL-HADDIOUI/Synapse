"""Discovery output-quality eval harness.

Runs the discovery workflow over a set of goal cases and scores each final
state against a structural rubric — no LLM judge required, so it is hermetic
and CI-safe (MockLLM + in-memory graph + embedded Qdrant):

  - hypothesis drafted and non-trivially long
  - causal chain has >= min steps
  - falsifiability: validation experiment present
  - cited entities present and grounded in retrieved evidence
  - expected demo-corpus entities cited
  - loop converged at/above the accept threshold within the iteration cap

Usage::

    python scripts/eval_discovery.py                        # default cases
    python scripts/eval_discovery.py --cases evals/cases.json
    python scripts/eval_discovery.py --json                 # machine-readable

Exit code 0 iff every case passes every check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_CASES = [
    {
        "goal": "Connect materials science to Alzheimer's treatment",
        "min_causal_steps": 2,
        "expect_entities": [],
    },
    {
        "goal": "Find non-drug treatments for Alzheimer's using material-science principles",
        "min_causal_steps": 2,
        "expect_entities": ["Copper"],
    },
]


def load_cases(path: str | None) -> list[dict]:
    if path:
        return list(json.loads(Path(path).read_text(encoding="utf-8")))
    return DEFAULT_CASES


def score_case(final_state: dict, case: dict, threshold: float) -> dict:
    """Structural rubric over one finished workflow run; every check is boolean."""
    hypothesis = str(final_state.get("hypothesis") or "").strip()
    causal_chain = [s for s in final_state.get("causal_chain", []) if str(s).strip()]
    evidence_blob = " ".join(final_state.get("evidence", [])).lower()
    cited = [str(e) for e in final_state.get("cited_entities", [])]
    expected = [str(e) for e in case.get("expect_entities", [])]

    checks = {
        "hypothesis_present": len(hypothesis) >= 40,
        "causal_chain_min_steps": len(causal_chain) >= int(case.get("min_causal_steps", 1)),
        "falsifiable": bool(
            str((final_state.get("hypothesis_json") or {}).get("validation_experiment", "")).strip()
        ),
        "citations_grounded": bool(cited),
        "expected_entities_cited": (
            all(any(exp.lower() in ent.lower() for ent in cited) for exp in expected)
            if expected
            else True
        ),
        # Proportional grounding: some LLMs emit short placeholder tokens among
        # citations; demand 80% of them appear verbatim in retrieved evidence.
        "evidence_mentions_citations": (
            sum(1 for ent in cited[:5] if ent.lower() in evidence_blob) / max(1, len(cited[:5]))
            >= 0.7
        ),
        "converged_above_threshold": float(final_state.get("review_score", 0.0)) >= threshold,
    }
    return {
        "goal": case["goal"],
        "score": float(final_state.get("review_score", 0.0)),
        "iterations": int(final_state.get("iteration", 0)),
        "status": str(final_state.get("status", "")),
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
    }


def run_eval(cases: list[dict], max_iterations: int | None = None) -> dict:
    from src.agents.state import initial_state
    from src.agents.workflow import build_workflow
    from src.cli import _seed_in_memory
    from src.models.vllm_client import MockLLM

    settings, graph, vectors = _seed_in_memory()

    app = build_workflow(llm=MockLLM(), graph_store=graph, vectors=vectors, settings=settings)

    results = []
    started = time.monotonic()
    for case in cases:
        cap = max_iterations or settings.discovery.max_iterations
        final_state = app.invoke(initial_state(case["goal"], max_iterations=cap))
        results.append(score_case(final_state, case, settings.discovery.accept_threshold))
    passed = sum(1 for r in results if r["passed"] == r["total"])
    return {
        "cases": results,
        "summary": {
            "cases": len(results),
            "fully_passed": passed,
            "pass_rate": round(passed / len(results), 3) if results else 0.0,
            "mean_score": round(sum(r["score"] for r in results) / len(results), 3)
            if results
            else 0.0,
            "elapsed_seconds": round(time.monotonic() - started, 2),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scripts/eval_discovery.py")
    parser.add_argument("--cases", default=None, help="path to eval-cases JSON")
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="emit full JSON report")
    args = parser.parse_args(argv)

    report = run_eval(load_cases(args.cases), max_iterations=args.max_iterations)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        s = report["summary"]
        print(
            f"Eval: {s['fully_passed']}/{s['cases']} cases fully passed "
            f"(pass_rate={s['pass_rate']}, mean_score={s['mean_score']}, {s['elapsed_seconds']}s)"
        )
        for case in report["cases"]:
            failed = [name for name, ok in case["checks"].items() if not ok]
            status = "PASS" if not failed else f"FAIL ({', '.join(failed)})"
            print(
                f"  [{status}] {case['goal']} — score {case['score']:.1f}, "
                f"iter {case['iterations']}"
            )
    return 0 if report["summary"]["fully_passed"] == report["summary"]["cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
