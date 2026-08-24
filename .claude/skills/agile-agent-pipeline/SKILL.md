---
name: agile-agent-pipeline
description: Workflow for building software with an AI agent (including Claude itself) that avoids two common failure modes — heavy upfront "spec-driven" planning that falls apart on contact with implementation, and unfocused single-pass coding that leaves a mess. Breaks work into small stories, each pushed through a specify → implement → clean → harden → verify pipeline, with deliberate context-window hygiene between stages. Use this when the user wants to plan a feature or project before an agent builds it, asks how to structure a multi-step build, mentions "spec-driven development," wants to avoid over-planning or under-planning a build, is starting a new feature/module/app, or asks how to keep long agent sessions from drifting or degrading in quality. Also trigger when the user asks about writing a PRD/spec for an agent to implement, or about running multiple agents/subagents on a coding task.
---

# Agile Agent Pipeline

## The planning trap

The tempting move with an agent is the same one teams fell into with
waterfall in the 70s: spec everything up front in exhaustive detail, then
hand it off for implementation in one shot. It fails for the same reason it
always has — the plan looks perfect on paper and stops matching reality the
moment real code gets written, and by then the cost of revising the plan is
high enough that people push through instead of correcting course.

Agents make the temptation worse, not better: they're very good at writing
long, detailed, good-*looking* plans, which makes it easy to mistake plan
quality for plan correctness. A beautiful 20-page implementation plan is
still guessing at things that only become clear once code exists.

**The alternative is the same one agile always offered:** do a small slice,
look at what actually got built, adjust, do the next slice. The cost of
changing course near-zero — file edits are nearly free — so there's no
longer a reason to pay for expensive upfront certainty. Don't persist heavy
specs as a source of truth either; treat them as scaffolding that's fine to
throw away once the code exists, because the code (plus its tests) becomes
the real specification.

**Practical rule of thumb:** if you're about to write more than about a page
of plan for a single story, the story is too big — split it.

## The pipeline

Push each small story through five focused stages. Each stage has one job,
a narrow context, and a clear handoff to the next:

```
Specifier → Coder → Cleaner → Hardener → QA
```

| Stage | Job | Input | Output |
|---|---|---|---|
| **Specifier** | Turn a short human description into concrete, testable acceptance criteria | One user story, a sentence or two | Gherkin scenarios + a manual QA procedure (see `assets/story-template.md`) |
| **Coder** | Make it work | The spec from above | Working code + unit tests, Gherkin scenarios passing |
| **Cleaner** | Make it good | Working-but-rough code | Same behavior, lower CRAP score, no dead code |
| **Hardener** | Make it trustworthy | Clean code | 100%-ish branch coverage, mutation-tested, no surviving mutants |
| **QA** | Prove it from the outside | The QA procedure | The procedure turned into an executable check, run against the real interface |

Use the **code-quality-gauntlet** skill's scripts (`crap_score.py`,
`mutation_test.py`, `check_deps.py`) as the deterministic gates for the
Cleaner and Hardener stages — "keep going until the script exits 0," not
"please clean this up."

### Why split it into stages at all

Two independent reasons, and both matter:

1. **Parallelism.** Once a few stories have gone through the Specifier, their
   Coder stages can run concurrently.
2. **Context hygiene.** A context window accumulates whatever gets said in
   it, on-topic or not — mention something unrelated partway through a long
   session and everything downstream tends to get colored by it, the same
   way a stray conversation about someone else's day can bleed into an
   unrelated ongoing chat. A stage that's born, does one focused job, and
   ends, never accumulates that drift. It also means you can afford to put a
   few more explicit rules at the top of a narrow stage's prompt, because
   there's less competing for attention and less risk of the instructions
   getting buried once the window fills up.

If you're running this as a single continuous agent/session rather than true
parallel subagents, you can still get most of the context-hygiene benefit:
explicitly close out each stage ("the Coder stage is done, here's the
diff") and start the next stage's instructions clean, rather than letting
five stages' worth of back-and-forth accumulate in one unbroken window.

### A story's trajectory

Within a single stage's context window, watch for **trajectory drift**: once
a session commits to an approach — "let's also check the UI here," "let's
use this particular error-handling pattern" — that choice tends to persist
for the rest of the session even after it's no longer the best call, because
everything downstream gets read in light of it. This isn't unique to any one
stage; it's a reason to keep each stage's window narrow and to start a fresh
one for the next story rather than tacking a new story onto an old,
increasingly cluttered session.

## What to impose on an agent, and what not to

Two different things get called "discipline" and they don't transfer the
same way:

- **Human values transfer.** Correctness, real test coverage, low
  complexity, honoring module boundaries — these are outcomes worth
  requiring regardless of who (or what) is writing the code, and the
  code-quality-gauntlet's checks are how you require them without relying on
  the agent remembering a style guide.
- **Human disciplines don't automatically transfer.** Test-driven
  development's line-by-line red-green-refactor rhythm exists because of how
  human short-term memory works — it's scaffolding for *us*. Forcing an
  agent through the same rhythm one line at a time doesn't obviously make
  its output better, and agents left to their own devices tend to write a
  function and its tests as a unit rather than interleaving line-by-line
  anyway. Don't fight that by default; require the *outcome* (real coverage,
  mutation-tested, gherkin scenarios passing) rather than mandating the
  human *procedure* that produces it.

The general pattern: state the bar the code must clear, verify it with a
tool, and let whoever's implementing — agent or human — pick the process
that gets there.

## Running a story through the pipeline

1. **Pick one small story.** If you can't describe it in a sentence or two,
   split it.
2. **Specifier stage.** Fill out `assets/story-template.md` — Gherkin
   scenarios plus a QA procedure written from the point of view of someone
   operating the real UI/CLI/API, not someone reading the code. Explicitly
   note what's out of scope so the Coder doesn't over-build.
3. **Coder stage.** Implement against the spec. Unit tests plus the Gherkin
   scenarios passing is the bar — polish is not the goal yet.
4. **Cleaner stage.** Run `crap_score.py`. Fix what it flags: split
   functions, extract branches, add tests until the score clears threshold.
5. **Hardener stage.** Run `mutation_test.py`. Strengthen tests at every
   surviving mutant until none remain. Run `check_deps.py` if module
   boundaries are in play.
6. **QA stage.** Turn the manual QA procedure into an executable script that
   drives the real interface (not internal function calls) and produces a
   deterministic pass/fail.
7. **Only after all of that**, look at the resulting module structure. If
   it's tangled, that's the moment to redesign boundaries — before the next
   story builds on top of the mess, not after several more stories have
   compounded it.
8. Repeat for the next story. Don't try to plan story 4 in detail while
   still on story 1 — the details will be wrong by the time you get there.

## When NOT to use this

For a genuine one-shot task — a small script, a quick fix, a single
function — running it through five named stages is bureaucratic overhead
with no payoff. This pipeline earns its cost on stories big enough that
"working" and "good" and "trustworthy" are separately worth checking for.
If in doubt, default to just doing the work; reach for the full pipeline
once a task is big enough that skipping stages would visibly bite later.
