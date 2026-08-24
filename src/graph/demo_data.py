"""Synthetic mini-corpus powering ``synapse demo`` / ``synapse seed``.

Ten short "papers" deliberately plant structural holes between **Alzheimer's
research** (medicine/biology) and **materials/colloid science** — exactly the
kind of cross-domain connection Synapse exists to surface. Each entry carries
hand-curated ground-truth ontology so the offline demo builds a rich,
screenshot-worthy Neo4j graph without any GPU or LLM call.
"""

from __future__ import annotations

from src.graph.base import EntityIn, RelationIn

DEMO_DOMAIN = "alzheimers-x-materials"

DEMO_PAPERS: list[dict] = [
    {
        "paper_id": "demo:001",
        "title": "Dyshomeostasis of copper and zinc in Alzheimer's disease brain tissue",
        "domain": "biology",
        "text": (
            "Post-mortem hippocampal tissue from Alzheimer's disease patients shows marked "
            "dyshomeostasis of transition metals. Copper concentration is elevated up to 3-fold "
            "within amyloid plaques, and zinc accumulates in the same extracellular deposits. "
            "In vitro, micromolar copper ions accelerate Amyloid-beta oligomerization by bridging "
            "histidine residues, while zinc promotes rapid amorphous aggregation. Both metals "
            "also catalyze hydrogen peroxide generation from assemblies of the peptide, linking "
            "metal imbalance to oxidative stress. The aggregation kinetics follow a nucleation-"
            "dependent polymerization model analogous to colloidal flocculation."
        ),
    },
    {
        "paper_id": "demo:002",
        "title": "Curcumin binds amyloid-beta and reduces plaque burden in transgenic mice",
        "domain": "medicine",
        "text": (
            "Curcumin, the polyphenolic pigment of turmeric, crosses the blood-brain barrier and "
            "binds Amyloid-beta with sub-micromolar affinity. In APP-transgenic mice, dietary "
            "curcumin lowered plaque burden by 30% and reduced astrocytic inflammatory markers. "
            "Mechanistically, curcumin intercalates into beta-sheet aggregates and inhibits "
            "nucleation of new fibrils. Its two methoxyphenol rings also scavenge reactive oxygen "
            "species, decoupling oxidative stress from plaque growth. These results position "
            "curcumin as both an imaging probe and a lead compound against Alzheimer's disease."
        ),
    },
    {
        "paper_id": "demo:003",
        "title": "Chelation therapy with EDTA mobilizes systemic copper stores",
        "domain": "medicine",
        "text": (
            "EDTA chelation therapy is standard treatment for lead poisoning and mobilizes "
            "systemic copper stores in humans. Clinical monitoring shows urinary copper excretion "
            "rises ten-fold during infusion courses. Because excess copper stabilizes toxic "
            "Amyloid-beta oligomers, restoring metal balance through chelation is a candidate "
            "strategy for neurodegenerative disease, although blood-brain barrier penetration of "
            "hydrophilic chelators remains the central limitation."
        ),
    },
    {
        "paper_id": "demo:004",
        "title": "Graphene oxide as a high-capacity sorbent for heavy-metal ions",
        "domain": "materials",
        "text": (
            "Graphene oxide sheets present dense epoxide and carboxyl groups that coordinate "
            "divalent metal ions with exceptional capacity. Batch experiments show removal of "
            "copper and zinc ions from aqueous solution within minutes, following pseudo-second-"
            "order sorption kinetics. Functionalizing graphene oxide with chelating diamine "
            "ligands raises affinity another order of magnitude. The material is produced at "
            "kilogram scale, making it attractive for water remediation cartridges."
        ),
    },
    {
        "paper_id": "demo:005",
        "title": "Colloidal aggregation kinetics share universality with protein nucleation",
        "domain": "materials",
        "text": (
            "The aggregation kinetics of destabilized colloids obey the same scaling laws as "
            "amyloid fibril nucleation: a lag phase, exponential growth, and saturation. "
            "Secondary nucleation on the surface of existing aggregates controls runaway "
            "flocculation in both systems. Colloid scientists quantify this with fractal "
            "dimension measurements, and the same formalism now describes Amyloid-beta secondary "
            "nucleation. Cross-pollination suggests colloid-stabilizer chemistry could inspire "
            "kinetic inhibitors of protein aggregation."
        ),
    },
    {
        "paper_id": "demo:006",
        "title": "Nanoparticles engineered to cross the blood-brain barrier",
        "domain": "materials",
        "text": (
            "Lipid-coated superparamagnetic nanoparticles conjugated with transferrin achieve "
            "receptor-mediated transcytosis across the blood-brain barrier in rodent models. "
            "Cargo loading reaches 15% by weight, and release profiles are tunable through shell "
            "thickness. Such carriers could deliver chelators or aggregation inhibitors directly "
            "to plaques, concentrating therapy where metal dyshomeostasis and Amyloid-beta "
            "co-localize."
        ),
    },
    {
        "paper_id": "demo:007",
        "title": "Chelating polymers sequester copper under physiological conditions",
        "domain": "materials",
        "text": (
            "Cross-linked hydrogels bearing clioquinol-like 8-hydroxyquinoline groups bind copper "
            "selectively over calcium and magnesium at physiological pH. Swelling-controlled "
            "diffusion releases bound metal slowly over days. Grafting these polymers onto "
            "nanoparticle scaffolds yields injectable depots; in principle such depots could act "
            "as localized ion sinks wherever pathological metal-protein complexes form."
        ),
    },
    {
        "paper_id": "demo:008",
        "title": "Oxidative stress precedes plaque deposition in early Alzheimer's models",
        "domain": "biology",
        "text": (
            "Longitudinal proteomics in APP knock-in mice show redox-proteome shifts preceding "
            "detectable plaque deposition by months. Mitochondrial superoxide drives Fenton "
            "chemistry whenever free copper is available, producing hydroxyl radicals. Dietary "
            "delivery of the metal-ionophore clioquinol restored redox balance and delayed "
            "onset of memory deficits, implicating the copper-oxidative stress axis upstream of "
            "Amyloid-beta accumulation itself."
        ),
    },
    {
        "paper_id": "demo:009",
        "title": "Memantine's unappreciated effect on metal-protein interactions",
        "domain": "medicine",
        "text": (
            "Beyond NMDA-receptor antagonism, memantine shows weak but measurable complexation of "
            "copper ions in vitro. Patients on memantine exhibit slightly lower plasma free "
            "copper. Whether this ancillary property contributes to its clinical benefit in "
            "Alzheimer's disease is unknown, but it suggests repurposing screens should include "
            "metal-binding assays alongside classical receptor panels."
        ),
    },
    {
        "paper_id": "demo:010",
        "title": "Amyloid-beta as an antimicrobial peptide: the infection hypothesis",
        "domain": "biology",
        "text": (
            "Amyloid-beta exhibits antimicrobial activity against Candida and Staphylococcus at "
            "physiological concentrations, and its aggregation protects cultured neurons from "
            "infection. If plaques are an innate immune response, then chronic metal-catalyzed "
            "oxidative stress may convert a protective host-defense peptide into a "
            "neurodegenerative agent. This reframing predicts anti-inflammatory and metal-"
            "normalizing therapies should outperform direct anti-aggregation approaches."
        ),
    },
]

# Ground-truth ontology per paper: {"entities": [(name, type, domain)], "rels": [(src, KIND, tgt)]}
DEMO_ONTOLOGY: dict[str, dict] = {
    "demo:001": {
        "entities": [
            ("Copper", "Chemical", "chemistry"),
            ("Zinc", "Chemical", "chemistry"),
            ("Amyloid-beta", "Protein", "biology"),
            ("Oxidative stress", "Pathway", "biology"),
            ("Alzheimer's Disease", "Disease", "medicine"),
        ],
        "rels": [
            ("Copper", "CAUSES", "Oxidative stress"),
            ("Copper", "INTERACTS_WITH", "Amyloid-beta"),
            ("Zinc", "INTERACTS_WITH", "Amyloid-beta"),
            ("Alzheimer's Disease", "ASSOCIATED_WITH", "Copper"),
            ("Amyloid-beta", "CAUSES", "Oxidative stress"),
        ],
    },
    "demo:002": {
        "entities": [
            ("Curcumin", "Chemical", "medicine"),
            ("Amyloid-beta", "Protein", "biology"),
            ("Alzheimer's Disease", "Disease", "medicine"),
            ("Blood-brain barrier", "Concept", "biology"),
            ("Oxidative stress", "Pathway", "biology"),
        ],
        "rels": [
            ("Curcumin", "INHIBITS", "Amyloid-beta"),
            ("Curcumin", "PREVENTS", "Oxidative stress"),
            ("Curcumin", "TREATS", "Alzheimer's Disease"),
            ("Curcumin", "INTERACTS_WITH", "Blood-brain barrier"),
        ],
    },
    "demo:003": {
        "entities": [
            ("EDTA", "Chemical", "chemistry"),
            ("Copper", "Chemical", "chemistry"),
            ("Amyloid-beta", "Protein", "biology"),
            ("Blood-brain barrier", "Concept", "biology"),
        ],
        "rels": [
            ("EDTA", "INTERACTS_WITH", "Copper"),
            ("EDTA", "INTERACTS_WITH", "Blood-brain barrier"),
            ("Copper", "INTERACTS_WITH", "Amyloid-beta"),
        ],
    },
    "demo:004": {
        "entities": [
            ("Graphene oxide", "Material", "materials"),
            ("Copper", "Chemical", "chemistry"),
            ("Zinc", "Chemical", "chemistry"),
            ("Water remediation", "Method", "materials"),
        ],
        "rels": [
            ("Graphene oxide", "INTERACTS_WITH", "Copper"),
            ("Graphene oxide", "INTERACTS_WITH", "Zinc"),
            ("Graphene oxide", "PART_OF", "Water remediation"),
        ],
    },
    "demo:005": {
        "entities": [
            ("Colloidal aggregation", "Pathway", "materials"),
            ("Protein aggregation", "Pathway", "biology"),
            ("Amyloid-beta", "Protein", "biology"),
        ],
        "rels": [
            ("Colloidal aggregation", "ASSOCIATED_WITH", "Protein aggregation"),
            ("Amyloid-beta", "PART_OF", "Protein aggregation"),
        ],
    },
    "demo:006": {
        "entities": [
            ("Nanoparticles", "Material", "materials"),
            ("Blood-brain barrier", "Concept", "biology"),
            ("Drug delivery", "Method", "medicine"),
        ],
        "rels": [
            ("Nanoparticles", "PART_OF", "Drug delivery"),
            ("Nanoparticles", "INTERACTS_WITH", "Blood-brain barrier"),
            ("Drug delivery", "TREATS", "Alzheimer's Disease"),
        ],
    },
    "demo:007": {
        "entities": [
            ("Clioquinol", "Chemical", "chemistry"),
            ("Copper", "Chemical", "chemistry"),
            ("Nanoparticles", "Material", "materials"),
        ],
        "rels": [
            ("Clioquinol", "INTERACTS_WITH", "Copper"),
            ("Clioquinol", "PART_OF", "Nanoparticles"),
        ],
    },
    "demo:008": {
        "entities": [
            ("Oxidative stress", "Pathway", "biology"),
            ("Copper", "Chemical", "chemistry"),
            ("Clioquinol", "Chemical", "chemistry"),
            ("Amyloid-beta", "Protein", "biology"),
        ],
        "rels": [
            ("Copper", "CAUSES", "Oxidative stress"),
            ("Clioquinol", "PREVENTS", "Oxidative stress"),
            ("Oxidative stress", "CAUSES", "Amyloid-beta"),
        ],
    },
    "demo:009": {
        "entities": [
            ("Memantine", "Chemical", "medicine"),
            ("Copper", "Chemical", "chemistry"),
            ("Alzheimer's Disease", "Disease", "medicine"),
        ],
        "rels": [
            ("Memantine", "INTERACTS_WITH", "Copper"),
            ("Memantine", "TREATS", "Alzheimer's Disease"),
        ],
    },
    "demo:010": {
        "entities": [
            ("Amyloid-beta", "Protein", "biology"),
            ("Oxidative stress", "Pathway", "biology"),
            ("Antimicrobial defense", "Pathway", "biology"),
        ],
        "rels": [
            ("Amyloid-beta", "PART_OF", "Antimicrobial defense"),
            ("Oxidative stress", "WORSENS", "Amyloid-beta"),
        ],
    },
}


def demo_entities(paper_id: str) -> list[EntityIn]:
    return [
        EntityIn(name=name, type=etype, domain=edomain)
        for name, etype, edomain in DEMO_ONTOLOGY[paper_id]["entities"]  # type: ignore[index]
    ]


def demo_relationships(paper_id: str) -> list[RelationIn]:
    return [
        RelationIn(source=src, target=tgt, kind=kind)
        for src, kind, tgt in DEMO_ONTOLOGY[paper_id]["rels"]  # type: ignore[index]
    ]
