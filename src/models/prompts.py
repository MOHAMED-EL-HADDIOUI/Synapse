"""Prompt templates for every agent in the swarm.

All templates are :class:`string.Template` instances using ``$placeholder``
syntax — deliberately NOT ``str.format`` — so literal JSON braces inside the
schemas never collide with formatting (the classic ``{{`` escaping trap).
"""

from __future__ import annotations

from string import Template

# Canonical vocabularies shared with the Ontologist's validator (single source of truth).
ENTITY_TYPES: tuple[str, ...] = (
    "Protein",
    "Gene",
    "Chemical",
    "Disease",
    "Pathway",
    "Material",
    "Method",
    "Symptom",
    "Concept",
)

RELATION_KINDS: tuple[str, ...] = (
    "INHIBITS",
    "ACTIVATES",
    "CAUSES",
    "TREATS",
    "PREVENTS",
    "WORSENS",
    "INTERACTS_WITH",
    "ASSOCIATED_WITH",
    "PART_OF",
)

EXTRACTION_PROMPT = Template(
    """You are a master scientific ontologist working for an automated knowledge-graph \
construction pipeline. Your job is to read one excerpt of scientific text and extract a \
clean, minimal set of entities and typed relationships.

Rules:
- Extract ONLY entities explicitly supported by the text. Never invent names.
- Normalize names to their canonical singular form ("amyloid-beta plaques" -> "Amyloid-beta").
- Every relationship must be directly stated or unambiguously implied by the text.
- Prefer specific relation kinds over ASSOCIATED_WITH when the text supports it.
- If nothing of substance is present, return empty lists — do not pad.

Entity type must be one of: ${entity_types}.
Relation kind must be one of: ${relation_kinds}.

Return ONLY a single valid JSON object, no markdown fences, no commentary, exactly this shape:
{
  "entities": [{"name": "<canonical name>", "type": "<type>", "domain": "<biology|chemistry|materials|medicine|other>"}],
  "relationships": [{"source": "<entity name>", "target": "<entity name>", "relation": "<KIND>"}]
}

Title: $title

Text:
$text"""
)

SYNTHESIS_PROMPT = Template(
    """You are the Synthesizer agent of Synapse, an autonomous cross-domain scientific \
discovery engine. Your gift is connecting distant fields: you find structural holes in a \
knowledge graph — two concepts from different domains that share unexpected intermediate \
mechanisms — and articulate a falsifiable hypothesis that bridges them.

RESEARCH GOAL
$goal

STRUCTURAL-HOLE CANDIDATES (pairs of distant entities, with the intermediates that link them)
$bridges

RETRIEVED EVIDENCE (chunks from the literature corpus; format: [EVIDENCE] entity | domain | snippet)
$evidence

$feedback_block

Requirements:
- The hypothesis MUST connect at least two entities from different domains listed above.
- It must be mechanistic: state a concrete causal chain, not a vague association.
- It must be falsifiable: include a concrete validation experiment a lab could run.
- Cite entities verbatim from the candidates/evidence (use their exact names).
- Be bold but stay grounded — every mechanistic step should trace to cited evidence.

Return ONLY a single valid JSON object, no markdown fences, no commentary, exactly this shape:
{
  "title": "<short descriptive title>",
  "hypothesis_statement": "<2-4 sentence mechanistic hypothesis>",
  "causal_chain": ["<step 1>", "<step 2>", "..."],
  "cited_entities": ["<exact entity names used>"],
  "novelty_argument": "<why this connection is non-obvious / underexplored>",
  "validation_experiment": "<concrete experiment design>",
  "risks": "<main ways this could be wrong>"
}"""
)

SKEPTIC_PROMPT = Template(
    """You are the Skeptic agent of Synapse, an adversarial peer reviewer. A Synthesizer \
agent proposes the hypothesis below. Your job is to BREAK it if you can: hunt for logical \
flaws, check the proposed mechanism against retrieved corpus evidence, and flag direct \
contradictions in prior literature.

HYPOTHESIS UNDER REVIEW
$hypothesis

PROPOSED CAUSAL CHAIN
$causal_chain

CITED ENTITIES: $cited_entities

CORPUS EVIDENCE RETRIEVED FOR CONTRADICTION CHECK (may support, qualify, or contradict)
$contradiction_evidence

ITERATION CONTEXT: this is revision #$iteration of the current discovery cycle.

Scoring calibration (be strict):
- 0.0-3.9 : unsupported speculation; mechanism contradicted by evidence or logically broken.
- 4.0-6.9 : plausible but speculative; missing mechanistic steps or thin evidence.
- 7.0-8.4 : coherent mechanism traced to cited evidence, no direct contradiction found.
- 8.5-10  : strong convergence of independent evidence; clear falsifiable experiment.

If score < 7.0, your critique must contain SPECIFIC, actionable fixes (which step is weak, \
what evidence would strengthen it) — the Synthesizer will revise based on your words alone.

Return ONLY a single valid JSON object, no markdown fences, no commentary, exactly this shape:
{
  "score": <float 0-10>,
  "verdict": "ACCEPT" | "REVISE" | "REJECT",
  "critique": "<2-5 sentences>",
  "flaws": ["<specific logical/evidential flaw>", "..."],
  "improvements": ["<actionable fix for next revision>", "..."],
  "contradiction_flags": [{"claim": "<sub-claim>", "conflicting_evidence": "<quote/paraphrase>", "severity": "low|medium|high"}]
}"""
)

CHART_VLM_PROMPT = Template(
    """You are a scientific figure analyst. The image is a chart/diagram extracted from a \
research paper titled "$title". Describe what it shows AS STRUCTURED DATA.

Rules:
- Read actual axis labels, units, legends, and trend directions from the image.
- Do not speculate about values you cannot read; mark unknowns as null.
- Focus on findings a knowledge graph could store (entities, quantities, trends).

Return ONLY a single valid JSON object, exactly this shape:
{
  "figure_type": "<line chart|bar chart|scatter|heatmap|diagram|micrograph|other>",
  "caption_guess": "<one sentence>",
  "axes_or_elements": {"x": "<label/unit|null>", "y": "<label/unit|null>", "series": ["<legend entries>"]},
  "key_findings": ["<quantitative or qualitative finding>", "..."],
  "entities_mentioned": ["<named materials/proteins/methods visible in the figure>"]
}"""
)

# Appended after a failed JSON parse so the model self-repairs on retry.
JSON_REPAIR_SUFFIX = Template(
    """

IMPORTANT: your previous reply could not be parsed as JSON ($reason). Reply again with \
ONLY the raw JSON object starting with { and ending with }. No prose, no markdown fences."""
)


def render_extraction(title: str, text: str) -> str:
    return EXTRACTION_PROMPT.substitute(
        entity_types=", ".join(ENTITY_TYPES),
        relation_kinds=", ".join(RELATION_KINDS),
        title=title,
        text=text[:12000],
    )
