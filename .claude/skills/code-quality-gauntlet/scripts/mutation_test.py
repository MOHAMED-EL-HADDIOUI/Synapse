#!/usr/bin/env python3
"""
Minimal mutation tester.

Coverage tells you a line *ran*. It doesn't tell you whether a test actually
*asserted* anything meaningful about it. Mutation testing closes that gap: it
flips an operator (== becomes !=, < becomes >=, and becomes or, ...), reruns
your test suite, and expects it to fail. If the suite still passes, that
mutant "survived" — it's a spot where your tests aren't really checking
anything.

This is deliberately simple (AST-level operator flips only, one mutation at a
time, sequential). It's meant to run inside an agent loop overnight or on a
tight module, not as a replacement for a mature tool like `mutmut` or
`cosmic-ray` on a large codebase — reach for those if this file list gets big.

Usage:
    python mutation_test.py src/mymodule.py --test-cmd "pytest tests/ -x -q"

    # scan a whole directory
    python mutation_test.py src/ --test-cmd "pytest tests/ -x -q"

Exit code is nonzero if any mutant survived — wire this into an agent loop:
"keep adding/strengthening tests until this command exits 0".
"""

import argparse
import ast
import copy
import subprocess
import sys
from pathlib import Path

# operator -> mutated operator, grouped by AST node type
CMP_FLIPS = {
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Lt: ast.GtE,
    ast.GtE: ast.Lt,
    ast.Gt: ast.LtE,
    ast.LtE: ast.Gt,
}
BOOL_FLIPS = {ast.And: ast.Or, ast.Or: ast.And}
ARITH_FLIPS = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}


class MutationCollector(ast.NodeVisitor):
    """Finds every mutable operator node and records (node, mutated_type)."""

    def __init__(self):
        self.sites = []  # list of (node, attr_setter) — populated by visiting

    def visit_Compare(self, node):
        for i, op in enumerate(node.ops):
            if type(op) in CMP_FLIPS:
                self.sites.append(("compare", node, i, type(op)))
        self.generic_visit(node)

    def visit_BoolOp(self, node):
        if type(node.op) in BOOL_FLIPS:
            self.sites.append(("bool", node, None, type(node.op)))
        self.generic_visit(node)

    def visit_BinOp(self, node):
        if type(node.op) in ARITH_FLIPS:
            self.sites.append(("binop", node, None, type(node.op)))
        self.generic_visit(node)


def apply_mutation(tree, site):
    """Return a deep-copied, mutated tree for a single mutation site."""
    mutant = copy.deepcopy(tree)
    collector = MutationCollector()
    collector.visit(mutant)
    kind, _, idx, orig_type, occurrence = site
    # find the matching site in the fresh copy by position in traversal order
    same_kind_sites = [s for s in collector.sites if s[0] == kind and s[3] == orig_type]
    target = same_kind_sites[occurrence]
    _, node, i, _ = target
    if kind == "compare":
        node.ops[i] = CMP_FLIPS[orig_type]()
    elif kind == "bool":
        node.op = BOOL_FLIPS[orig_type]()
    elif kind == "binop":
        node.op = ARITH_FLIPS[orig_type]()
    return mutant


def find_sites(tree):
    collector = MutationCollector()
    collector.visit(tree)
    # append a running index per (kind, orig_type) group so apply_mutation can relocate it
    counters = {}
    sites = []
    for kind, node, idx, orig_type in collector.sites:
        key = (kind, orig_type)
        n = counters.get(key, 0)
        sites.append((kind, node, idx, orig_type, n))
        counters[key] = n + 1
    return sites


def run_tests(test_cmd):
    try:
        result = subprocess.run(
            test_cmd, shell=True, capture_output=True, text=True, timeout=120, check=False
        )
    except subprocess.TimeoutExpired:
        # A mutant that hangs the suite can never let it pass: count it as
        # killed (and keep the sweep alive) instead of crashing the whole gate.
        print("  test run exceeded 120s -> counted as killed", flush=True)
        return False
    return result.returncode == 0


def mutate_file(path, test_cmd, verbose):
    source = path.read_text()
    tree = ast.parse(source)
    sites = find_sites(tree)
    if not sites:
        return []

    survivors = []
    backup = path.read_text()
    try:
        for i, site in enumerate(sites):
            mutant_tree = apply_mutation(tree, site)
            ast.fix_missing_locations(mutant_tree)
            mutated_source = ast.unparse(mutant_tree)
            path.write_text(mutated_source)

            passed = run_tests(test_cmd)
            status = "SURVIVED (tests still pass!)" if passed else "killed"
            if verbose:
                msg = (
                    f"  [{i + 1}/{len(sites)}] {site[0]} mutation"
                    f" at line {site[1].lineno} -> {status}"
                )
                print(msg)
            if passed:
                survivors.append({"file": str(path), "line": site[1].lineno, "kind": site[0]})
    finally:
        path.write_text(backup)  # always restore, even on error/timeout

    return survivors


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("path", help="File or directory of .py files to mutate")
    p.add_argument("--test-cmd", required=True, help='e.g. "pytest tests/ -x -q"')
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    src = Path(args.path)
    files = [src] if src.is_file() else sorted(src.rglob("*.py"))
    files = [f for f in files if "test" not in f.name]  # don't mutate the tests themselves

    all_survivors = []
    for f in files:
        print(f"Mutating {f} ...")
        survivors = mutate_file(f, args.test_cmd, args.verbose)
        all_survivors.extend(survivors)

    print(f"\n{len(all_survivors)} surviving mutant(s):")
    for s in all_survivors:
        print(f"  {s['file']}:{s['line']}  ({s['kind']} operator flip went undetected)")

    if all_survivors:
        print(
            "\nEach survivor is a line where a test should exist but doesn't actually "
            "verify behavior at that branch. Add or strengthen assertions there."
        )
        sys.exit(1)
    print("\nNo survivors — every mutation was caught by the test suite.")
    sys.exit(0)


if __name__ == "__main__":
    main()
