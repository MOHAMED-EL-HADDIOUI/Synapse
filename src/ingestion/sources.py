"""Open-access metadata fetchers: arXiv, PubMed, OpenAlex.

Each adapter returns normalized :class:`PaperRecord` objects ready for the
Kafka ``raw_papers`` topic. All three APIs request a contact address
(``ingestion.mailto``) — set it, they throttle abusers and help everyone.
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

ARXIV_API = "http://export.arxiv.org/api/query"
PUBMED_ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_ESUMMARY = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
OPENALEX_API = "https://api.openalex.org/works"

_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}


@dataclass(slots=True)
class PaperRecord:
    """Normalized paper metadata crossing the Kafka boundary."""

    paper_id: str
    source: str
    title: str
    abstract: str
    published: str
    url: str
    authors: list[str] = field(default_factory=list)
    pdf_url: str = ""
    domain: str = "other"

    def to_dict(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "source": self.source,
            "title": self.title,
            "abstract": self.abstract,
            "published": self.published,
            "url": self.url,
            "authors": self.authors,
            "pdf_url": self.pdf_url,
            "domain": self.domain,
        }


def _client(mailto: str) -> httpx.Client:
    return httpx.Client(
        timeout=30.0,
        headers={"User-Agent": f"SynapseEngine/0.1 (mailto:{mailto})"},
    )


# --------------------------------------------------------------------------- #
# arXiv (Atom XML)
# --------------------------------------------------------------------------- #


def _arxiv_record(entry: Any) -> PaperRecord:
    """Project one Atom <entry> into a normalized record."""
    arxiv_id = entry.findtext("atom:id", "", _ATOM_NS).rsplit("/", 1)[-1]
    pdf_link = next(
        (
            link.attrib.get("href", "")
            for link in entry.findall("atom:link", _ATOM_NS)
            if link.attrib.get("title") == "pdf"
        ),
        "",
    )
    return PaperRecord(
        paper_id=f"arxiv:{arxiv_id}",
        source="arxiv",
        title=" ".join((entry.findtext("atom:title", "", _ATOM_NS) or "").split()),
        abstract=" ".join((entry.findtext("atom:summary", "", _ATOM_NS) or "").split()),
        published=entry.findtext("atom:published", "", _ATOM_NS)[:10],
        url=f"https://arxiv.org/abs/{arxiv_id}",
        authors=[
            author.findtext("atom:name", "", _ATOM_NS)
            for author in entry.findall("atom:author", _ATOM_NS)
        ],
        pdf_url=pdf_link,
    )


def fetch_arxiv(
    query: str, max_records: int = 100, mailto: str = "", **_: Any
) -> list[PaperRecord]:
    records: list[PaperRecord] = []
    with _client(mailto) as client:
        for start in range(0, max_records, 50):
            response = client.get(
                ARXIV_API,
                params={
                    "search_query": f"all:{query}",
                    "start": start,
                    "max_results": min(50, max_records - start),
                    "sortBy": "relevance",
                },
            )
            response.raise_for_status()
            root = ET.fromstring(response.text)
            records.extend(_arxiv_record(entry) for entry in root.findall("atom:entry", _ATOM_NS))
            time.sleep(3.0)  # arXiv etiquette: >= 1 req / 3s
    return records[:max_records]


# --------------------------------------------------------------------------- #
# PubMed (E-utilities JSON)
# --------------------------------------------------------------------------- #


def _pubmed_record(pmid: str, doc: dict) -> PaperRecord:
    """Project one esummary result entry into a normalized record."""
    doi = next(
        (item["value"] for item in doc.get("articleids", []) if item.get("idtype") == "doi"),
        "",
    )
    return PaperRecord(
        paper_id=f"pubmed:{pmid}",
        source="pubmed",
        title=str(doc.get("title", "")).rstrip("."),
        abstract="",  # esummary carries no abstract; full text arrives via Archivist
        published=str(doc.get("pubdate", ""))[:10],
        url=f"https://doi.org/{doi}" if doi else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        authors=[a.get("name", "") for a in doc.get("authors", [])][:10],
        pdf_url="",
    )


def fetch_pubmed(
    query: str, max_records: int = 100, mailto: str = "", **_: Any
) -> list[PaperRecord]:
    records: list[PaperRecord] = []
    with _client(mailto) as client:
        search = client.get(
            PUBMED_ESEARCH,
            params={
                "db": "pubmed",
                "term": query,
                "retmode": "json",
                "retmax": max_records,
                "sort": "relevance",
            },
        )
        search.raise_for_status()
        pmids = search.json().get("esearchresult", {}).get("idlist", [])
        if not pmids:
            return []

        summary = client.get(
            PUBMED_ESUMMARY,
            params={"db": "pubmed", "id": ",".join(pmids), "retmode": "json"},
        )
        summary.raise_for_status()
        result = summary.json().get("result", {})
        uids = result.get("uids", [])
        records.extend(_pubmed_record(pmid, result.get(pmid, {})) for pmid in uids)
        time.sleep(0.4)  # <= 3 req/s without API key
    return records[:max_records]


# --------------------------------------------------------------------------- #
# OpenAlex (REST JSON)
# --------------------------------------------------------------------------- #


def _abstract_from_inverted_index(index: dict[str, list[int]] | None) -> str:
    """Reconstruct OpenAlex's inverted-index abstract into readable text."""
    if not index:
        return ""
    positions: dict[int, str] = {}
    for word, idx_list in index.items():
        for position in idx_list:
            positions[position] = word
    return " ".join(positions[i] for i in sorted(positions))


def _openalex_title(work: dict) -> str:
    return str(work.get("title") or work.get("display_name", ""))


def _openalex_urls(work: dict, primary: dict, oa_location: dict) -> tuple[str, str]:
    url = work.get("doi") or primary.get("landing_page_url", "")
    pdf_url = oa_location.get("oa_url") or primary.get("pdf_url", "")
    return url, pdf_url


def _openalex_record(work: dict) -> PaperRecord:
    """Project one OpenAlex work into a normalized record (missing fields tolerated)."""
    oa_location = work.get("open_access") or {}
    primary = work.get("primary_location") or {}
    url, pdf_url = _openalex_urls(work, primary, oa_location)
    return PaperRecord(
        paper_id=f"openalex:{str(work.get('id', '')).rsplit('/', 1)[-1]}",
        source="openalex",
        title=_openalex_title(work),
        abstract=_abstract_from_inverted_index(work.get("abstract_inverted_index")),
        published=str(work.get("publication_date", ""))[:10],
        url=url,
        authors=[a.get("author", {}).get("display_name", "") for a in work.get("authorships", [])][
            :10
        ],
        pdf_url=pdf_url,
    )


def fetch_openalex(
    query: str, max_records: int = 100, mailto: str = "", **_: Any
) -> list[PaperRecord]:
    records: list[PaperRecord] = []
    with _client(mailto) as client:
        cursor = "*"
        while len(records) < max_records and cursor:
            response = client.get(
                OPENALEX_API,
                params={
                    "search": query,
                    "per-page": min(100, max_records - len(records)),
                    "cursor": cursor,
                    "mailto": mailto,
                },
            )
            response.raise_for_status()
            payload = response.json()
            cursor = payload.get("meta", {}).get("next_cursor") or ""
            records.extend(_openalex_record(work) for work in payload.get("results", []))
            time.sleep(0.2)
    return records[:max_records]


SOURCES: dict[str, Callable[..., list[PaperRecord]]] = {
    "arxiv": fetch_arxiv,
    "pubmed": fetch_pubmed,
    "openalex": fetch_openalex,
}
