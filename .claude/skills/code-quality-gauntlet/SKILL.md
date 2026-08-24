---
name: code-quality-gauntlet
description: Deterministic code-quality loop for AI-written code — CRAP score (complexity + coverage), mutation testing, and module dependency checks, run as a "keep fixing until this passes" gauntlet instead of prose instructions. Use this whenever the user asks Claude to write, implement, or generate non-trivial code, especially when they want it cleaned up, hardened, reviewed for quality, checked for test coverage, or made production-ready. Also use when the user complains that AI-written code is messy, that Claude "makes a mess," that instructions in CLAUDE.md/AGENTS.md aren't being followed, or asks how to keep an agent's code quality high over a long session. Trigger even without the words "CRAP score" or "mutation testing" — phrases like "make sure this is well tested," "clean this up," "review the code quality," or "harden this" all qualify.
---

# Code Quality Gauntlet

## The core idea

Prose instructions ("write clean code," "keep functions small," "cover your
edge cases") degrade the longer a session runs. Once a context window fills
up, instructions from early in the conversation get crowded out — a model
attends much more reliably to the beginning and end of its context than to
the middle, so a 10-page style guide pasted into a system prompt mostly stops
being followed after the first few sentences of it.

Deterministic tools don't have that problem. A script either passes or it
doesn't, and re-reading it costs nothing. So instead of asking an agent (or
yourself) to *remember* to write clean, well-tested, well-structured code,
run code through checks that fail loudly when it isn't — and loop until they
pass. This turns code quality from a request into a gate.

**The loop:**
```
write/change code → run the gauntlet → if it fails, fix and repeat → merge only when it's clean
```

## When to run which check

| Check | What it catches that the others don't | Script |
|---|---|---|
| CRAP score | Branchy code nobody bothered to test | `scripts/crap_score.py` |
| Mutation testing | Tests that run a line but don't actually assert anything meaningful about it | `scripts/mutation_test.py` |
| Dependency check | Modules quietly reaching across a boundary that was only ever stated in prose | `scripts/check_deps.py` |

Run CRAP first (cheap, fast feedback). Run mutation testing after coverage
looks reasonable — it's slower because it reruns the whole suite per mutation.
Run the dependency check any time module structure matters (most projects
past a few files).

Currently these scripts analyze Python (via `ast` and `radon`). The
approach — complexity+coverage scoring, operator-flip mutation, import-graph
policy — carries over to any language; if the project isn't Python, explain
the technique and write equivalent checks using that language's AST/linting
tools rather than trying to force these scripts onto it.

## Step 1: CRAP score (complexity × untested-ness)

```bash
pip install radon --break-system-packages
python scripts/crap_score.py path/to/src --threshold 6
```

CRAP = complexity² × (1 − coverage%)³ + complexity. A simple, fully-tested
function scores low no matter how you slice it. A branchy, untested function
gets punished quadratically. This is far more informative than either
complexity or coverage alone — a function can have 100% coverage from a
single test that never exercises its edge cases, and complexity alone can't
tell "big but simple" from "small but tangled."

Pass `--coverage coverage.json` (generate with `coverage run -m pytest &&
coverage json -o coverage.json`) for a real score. Without it every function
is scored as 0% covered, which is a useful worst-case but not the real
picture.

**On the threshold:** a good starting point is ~4 for code a human is meant
to read closely line-by-line, and ~6–8 for agent-generated code that's
protected by a real test loop and mutation testing behind it — an agent has
a much larger, more reliable working memory for a single function than a
human does, so somewhat higher local complexity is less costly, provided the
tests are solid. Don't take this as license to let complexity run
unbounded — raise it deliberately, watch what breaks, and back off if the
agent (or you) start struggling to reason about a module.

When something's flagged: split the function, turn nested conditionals into
early returns, extract branches into named helpers, then add tests until the
score drops below threshold — don't just raise the threshold to make it go
away.

## Step 2: Mutation testing (do the tests actually check anything?)

```bash
python scripts/mutation_test.py path/to/src --test-cmd "pytest tests/ -x -q"
```

This flips operators one at a time (`==`→`!=`, `<`→`>=`, `and`→`or`, `+`→`-`,
...) and reruns your tests. If tests still pass with the logic inverted,
that's a "surviving mutant" — a line where nothing is really being verified,
even if coverage tools call it "covered." Every survivor printed is a
concrete, specific spot to strengthen: add or sharpen an assertion right
there.

This script is intentionally minimal (single-file operator flips, run
sequentially) so it's easy to read and audit. For a large codebase reach for
`mutmut` or `cosmic-ray` instead — but for hardening a module an agent just
wrote, this is fast enough to run before every merge.

## Step 3: Dependency / architecture check

Messy module boundaries are the thing that eventually makes both agents and
humans start "thrashing" — changing one thing, inadvertently breaking
another, fixing that, breaking a third. A clean, enforced dependency
direction is what keeps a module small enough to hold in your head (or the
model's context) without needing the whole system alongside it.

1. Write a `rules.json` describing your layers and which may import which —
   see the docstring at the top of `scripts/check_deps.py` for the format.
2. Run:
   ```bash
   python scripts/check_deps.py --rules rules.json
   ```
3. When it flags a violation, the fix is almost always one of: invert the
   dependency (have the lower layer define an interface the higher layer
   implements), move the shared code down into something both can depend on,
   or split the offending module.

Keep `rules.json` itself simple and update it deliberately when the
architecture genuinely changes — don't let it become another wall of prose
the model has to remember; it's a gate, not a guideline.

## Wiring this into an agent session

If you're directing an agent (including yourself, mid-task) through this:

1. Implement or change the code.
2. Run all three checks (in the order above).
3. If any fail, fix the *specific* thing the check printed — not a general
   "improve quality" pass — and rerun just that check.
4. Repeat until every check exits 0.
5. Only then consider the change done.

This is worth stating explicitly to whoever (or whatever) is doing the
implementation work: "you must keep working until `crap_score.py`,
`mutation_test.py`, and `check_deps.py` all exit 0" is a much stronger
instruction than "please write clean, well-tested code," because it's
checkable rather than a matter of taste, and it survives being buried in the
middle of a long context window — the model doesn't have to *remember* the
rule, it just has to keep running the command until the command stops
complaining.

For a full multi-stage pipeline (spec → implement → clean → harden → verify)
that uses these checks as gates between stages, see the companion
`agile-agent-pipeline` skill.
