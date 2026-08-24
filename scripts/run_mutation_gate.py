"""Run the mutation-testing gauntlet across all packages, scoped per test module.

Mirrors the strategy that keeps the gate fast: each source package is mutated
with only its natural test file(s) as the killing suite. Exits nonzero if any
mutant survives, so CI and `make gates-mutation` can both enforce it.

Usage:
    python scripts/run_mutation_gate.py            # all packages
    python scripts/run_mutation_gate.py src/graph  # one scope, same rules
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MUTATION_SCRIPT = (
    REPO_ROOT / ".claude" / "skills" / "code-quality-gauntlet" / "scripts" / "mutation_test.py"
)

# package -> the tests that pin its behavior down (kept hermetic; no services)
SCOPES: dict[str, list[str]] = {
    "src/config": ["tests/test_config.py"],
    "src/models": ["tests/test_models.py"],
    "src/agents": ["tests/test_agents.py"],
    "src/graph": ["tests/test_graph.py"],
    "src/ingestion": ["tests/test_ingestion.py", "tests/test_spark.py"],
    "src/cli.py": ["tests/test_cli.py"],
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scope",
        nargs="*",
        help="subset of packages to check (default: every scope)",
    )
    args = parser.parse_args(argv)

    scopes = {p: t for p, t in SCOPES.items() if not args.scope or p in args.scope}
    unknown = set(args.scope) - set(SCOPES)
    for name in sorted(unknown):
        print(f"unknown scope '{name}' — known scopes:\n  " + "\n  ".join(SCOPES))
    if unknown:
        return 2

    failed = False
    for pkg, test_files in scopes.items():
        # list2cmdline quotes paths containing spaces (e.g. OneDrive checkouts);
        # the double-quoted form is valid for both cmd.exe and POSIX sh.
        test_cmd = subprocess.list2cmdline(
            [sys.executable, "-m", "pytest", *test_files, "-x", "-q"]
        )
        print(f"\n=== mutating {pkg} (killing suite: {' '.join(test_files)}) ===", flush=True)
        result = subprocess.run(
            [sys.executable, str(MUTATION_SCRIPT), str(REPO_ROOT / pkg), "--test-cmd", test_cmd],
            cwd=REPO_ROOT,
            check=False,
        )
        if result.returncode != 0:
            failed = True

    if failed:
        print("\nMUTATION GATE FAILED — strengthen the flagged assertions.")
        return 1
    print("\nMutation gate passed: no surviving mutants in any scope.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
