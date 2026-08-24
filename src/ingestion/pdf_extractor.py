"""PDF -> clean text/figures extraction (the Archivist's toolbelt).

Text backends, best-first:
1. ``unstructured`` (``pip install unstructured[pdf]``) — layout-aware partitioning.
2. ``pypdf`` (core dep) — plain but dependable text layer extraction.

Figure/chart understanding (optional ``[vlm]`` extra) renders pages with
PyMuPDF and asks a vision-language model (Qwen-VL / LLaVA behind an
OpenAI-compatible endpoint) to turn each figure into structured JSON.
"""

from __future__ import annotations

import base64
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from src.models.prompts import CHART_VLM_PROMPT

logger = logging.getLogger(__name__)

_DEHYPHENATE_RE = re.compile(r"([a-z])-\n([a-z])")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(slots=True)
class ExtractedDocument:
    paper_id: str
    source_path: str
    title: str
    text: str
    figures: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "paper_id": self.paper_id,
            "title": self.title,
            "domain": "other",
            "text": self.text,
            "figures": self.figures,
            "warnings": self.warnings,
        }


def clean_text(raw: str) -> str:
    """De-hyphenate line breaks, collapse runs of whitespace/newlines."""
    text = _DEHYPHENATE_RE.sub(r"\1\2", raw)
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    return _MULTI_NEWLINE_RE.sub("\n\n", text).strip()


def _repeated_header_footer_lines(text: str, pages: int) -> set[str]:
    counts = Counter(text.splitlines())
    threshold = max(3, int(pages * 0.4))
    return {line for line, count in counts.items() if count >= threshold and len(line) < 100}


def drop_repeated_lines(text: str, pages: int) -> str:
    """Remove page headers/footers: any line repeating on >40% of pages."""
    if pages < 4:
        return text
    junk = _repeated_header_footer_lines(text, pages)
    if not junk:
        return text
    return "\n".join(line for line in text.splitlines() if line not in junk)


def extract_text_pypdf(path: Path) -> tuple[str, list[str]]:
    reader = PdfReader(str(path))
    warnings: list[str] = []
    page_texts: list[str] = []
    for i, page in enumerate(reader.pages):
        try:
            page_texts.append(page.extract_text() or "")
        except Exception as exc:  # noqa: BLE001 - corrupt page must not kill the doc
            warnings.append(f"page {i + 1}: extract_text failed ({exc})")
    text = drop_repeated_lines("\n".join(page_texts), pages=len(reader.pages))
    return clean_text(text), warnings


def extract_text(path: Path) -> tuple[str, list[str]]:
    """Best-available PDF text extraction; falls back through the backend ladder."""
    try:
        from unstructured.partition.pdf import partition_pdf  # type: ignore[import-not-found]

        elements = partition_pdf(filename=str(path))
        return clean_text("\n".join(str(el) for el in elements)), []
    except ImportError:
        logger.debug("unstructured not installed; using pypdf for %s", path.name)
    return extract_text_pypdf(path)


# --------------------------------------------------------------------------- #
# Multi-modal figure extraction (optional: pip install ".[vlm]")
# --------------------------------------------------------------------------- #


def render_page_png_b64(path: Path, page_number: int = 0, zoom: float = 2.0) -> str:
    """Rasterize one PDF page to base64 PNG via PyMuPDF ([vlm] extra)."""
    import fitz  # PyMuPDF  # noqa: PLC0415

    with fitz.open(str(path)) as doc:
        pix = doc[page_number].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        return base64.b64encode(pix.tobytes("png")).decode("ascii")


def describe_figures(
    path: Path,
    llm: object,
    title: str,
    max_pages: int = 5,
) -> list[dict]:
    """Ask a VLM to convert each early page's main figure into structured JSON."""
    figures: list[dict] = []
    for page_number in range(min(max_pages, _page_count(path))):
        prompt = CHART_VLM_PROMPT.substitute(title=title)
        try:
            image_b64 = render_page_png_b64(path, page_number=page_number)
            response = llm.invoke_vision(prompt, image_b64)  # type: ignore[attr-defined]
            parsed = _parse_or_warn(response.content)
            parsed["page"] = page_number
            figures.append(parsed)
        except ImportError as exc:
            logger.warning("VLM extras missing (%s); skipping figure extraction", exc)
            break
        except Exception as exc:  # noqa: BLE001
            logger.warning("Figure extraction failed on page %d: %s", page_number, exc)
    return figures


def _parse_or_warn(content: str) -> dict:
    from src.models.vllm_client import parse_json_block

    try:
        return parse_json_block(content)
    except ValueError:
        return {"caption_guess": content[:200], "key_findings": [], "entities_mentioned": []}


def _page_count(path: Path) -> int:
    try:
        return len(PdfReader(str(path)).pages)
    except Exception:  # noqa: BLE001
        return 0


# --------------------------------------------------------------------------- #
# Top-level document extraction
# --------------------------------------------------------------------------- #


def _figure_appendix(figures: list[dict]) -> str:
    """Markdown block summarizing VLM figure analyses (empty when none)."""
    if not figures:
        return ""
    body = "\n".join(
        f"- p{fig.get('page')}: {fig.get('caption_guess', '')} "
        f"Findings: {'; '.join(fig.get('key_findings', [])[:3])}"
        for fig in figures
    )
    return f"\n\n## Figure Analyses (VLM)\n{body}"


def _guess_title(text: str, doc_id: str) -> str:
    """First plausible title line (15-150 chars); fall back to the document id."""
    return next((line for line in text.splitlines() if 15 < len(line) < 150), doc_id)[:150]


def extract_document(
    path: str | Path,
    paper_id: str | None = None,
    use_vlm: bool = False,
    vlm_llm: object | None = None,
) -> ExtractedDocument:
    """Full Archivist pass over one PDF: text (+ optional VLM figure analysis)."""
    pdf_path = Path(path)
    doc_id = paper_id or pdf_path.stem
    text, warnings = extract_text(pdf_path)
    if not text:
        raise ValueError(f"no extractable text in {pdf_path.name} (scanned image PDF?)")

    figures: list[dict] = []
    if use_vlm and vlm_llm is not None:
        figures = describe_figures(pdf_path, vlm_llm, title=text[:80])
        text += _figure_appendix(figures)

    return ExtractedDocument(
        paper_id=doc_id,
        source_path=str(pdf_path),
        title=_guess_title(text, doc_id),
        text=text,
        figures=figures,
        warnings=warnings,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(name)s | %(message)s")
    if len(sys.argv) != 2:
        print("usage: python -m src.ingestion.pdf_extractor <file.pdf>")
        sys.exit(2)
    extracted = extract_document(sys.argv[1], use_vlm=False)
    print(extracted.text[:3000])
