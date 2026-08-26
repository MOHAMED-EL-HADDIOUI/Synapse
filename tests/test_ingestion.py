"""Ingestion: source adapters (mocked HTTP), spool fallback, PDF text cleaning."""

from __future__ import annotations

import json
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import pytest

from src.config import Settings
from src.ingestion.kafka_producer import SpoolWriter, fetch_all, publish
from src.ingestion.pdf_extractor import clean_text, drop_repeated_lines
from src.ingestion.sources import PaperRecord, _abstract_from_inverted_index

# --------------------------------------------------------------------------- #
# Normalization helpers
# --------------------------------------------------------------------------- #


def test_inverted_index_reconstruction():
    inverted = {"amyloid": [0, 2], "plaques": [1], "form": [3]}
    assert _abstract_from_inverted_index(inverted) == "amyloid plaques amyloid form"


def test_paper_record_serializes():
    record = PaperRecord(
        paper_id="arxiv:1234",
        source="arxiv",
        title="T",
        abstract="A",
        published="2026-01-01",
        url="https://arxiv.org/abs/1234",
        authors=["X Y"],
        pdf_url="",
        domain="biology",
    )
    payload = record.to_dict()
    assert json.loads(json.dumps(payload))["paper_id"] == "arxiv:1234"


# --------------------------------------------------------------------------- #
# arXiv / PubMed / OpenAlex adapters against mocked HTTP transport
# --------------------------------------------------------------------------- #

ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2601.00001v1</id>
    <title>  Metal ions in\n    neurodegeneration </title>
    <summary> We study copper and zinc in plaques. </summary>
    <published>2026-02-01T00:00:00Z</published>
    <author><name>Alice Author</name></author>
    <link title="pdf" href="https://arxiv.org/pdf/2601.00001v1"/>
  </entry>
</feed>
"""

PUBMED_SEARCH = '{"esearchresult": {"idlist": ["111", "222"]}}'
PUBMED_SUMMARY = """
{"result": {"uids": ["111"], "111": {
  "title": "Copper and Alzheimer's.", "pubdate": "2026 Jan",
  "authors": [{"name": "Bob B."}],
  "articleids": [{"idtype": "doi", "value": "10.1/x"}]}}}
"""

OPENALEX_JSON = """
{
  "meta": {"next_cursor": null},
  "results": [{
    "id": "https://openalex.org/W123", "title": "Open science works",
    "publication_date": "2026-03-03",
    "abstract_inverted_index": {"graphene": [0], "oxide": [1]},
    "open_access": {"oa_url": "https://oa.example/pdf"},
    "primary_location": {"landing_page_url": "https://example/paper"},
    "authorships": [{"author": {"display_name": "Carol C."}}]
  }]
}
"""


def test_fetch_arxiv_parses_atom(monkeypatch: pytest.MonkeyPatch):
    from src.ingestion import sources

    def fake_client(mailto: str):
        return httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, text=ARXIV_ATOM))
        )

    monkeypatch.setattr(sources, "_client", fake_client)
    records = sources.fetch_arxiv("metals brain", max_records=5)
    assert len(records) == 1
    assert records[0].paper_id == "arxiv:2601.00001v1"
    assert records[0].title == "Metal ions in neurodegeneration"
    assert records[0].pdf_url.startswith("https://arxiv.org/pdf/")
    assert records[0].authors == ["Alice Author"]


def test_fetch_pubmed_two_step(monkeypatch: pytest.MonkeyPatch):
    from src.ingestion import sources

    def handler(request: httpx.Request) -> httpx.Response:
        if "esearch" in str(request.url):
            return httpx.Response(200, text=PUBMED_SEARCH)
        return httpx.Response(200, text=PUBMED_SUMMARY)

    monkeypatch.setattr(
        sources, "_client", lambda mailto: httpx.Client(transport=httpx.MockTransport(handler))
    )
    records = sources.fetch_pubmed("copper alzheimer")
    assert [r.paper_id for r in records] == ["pubmed:111"]
    assert records[0].url == "https://doi.org/10.1/x"


def test_fetch_openalex_cursor_walk(monkeypatch: pytest.MonkeyPatch):
    from src.ingestion import sources

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=OPENALEX_JSON)

    monkeypatch.setattr(
        sources, "_client", lambda mailto: httpx.Client(transport=httpx.MockTransport(handler))
    )
    records = sources.fetch_openalex("open science", max_records=10)
    assert records[0].paper_id == "openalex:W123"
    assert records[0].abstract == "graphene oxide"
    assert records[0].pdf_url.startswith("https://oa.example")


def test_fetch_all_unknown_source_raises(settings: Settings):
    with pytest.raises(ValueError, match="unknown sources"):
        fetch_all(["scifihub"], "q", settings)


def test_fetch_all_stamps_domain(monkeypatch: pytest.MonkeyPatch, settings: Settings):
    from src.ingestion import kafka_producer

    def fake_arxiv(query, max_records=100, mailto="", **_):
        return [
            PaperRecord(
                paper_id="arxiv:1",
                source="arxiv",
                title="t",
                abstract="a",
                published="2026",
                url="u",
            )
        ]

    monkeypatch.setitem(kafka_producer.SOURCES, "arxiv", fake_arxiv)
    settings.ingestion.max_records = 10
    records = kafka_producer.fetch_all(["arxiv"], "query", settings, domain="alzheimers")
    assert records[0].domain == "alzheimers"


def test_fetch_all_survives_one_dead_source(monkeypatch: pytest.MonkeyPatch, settings: Settings):
    from src.ingestion import kafka_producer

    def dead_source(query, max_records=100, mailto="", **_):
        raise httpx.ConnectError("boom")

    def live_source(query, max_records=100, mailto="", **_):
        return [
            PaperRecord(
                paper_id="openalex:1",
                source="openalex",
                title="t",
                abstract="a",
                published="d",
                url="u1",
            )
        ]

    monkeypatch.setitem(kafka_producer.SOURCES, "arxiv", dead_source)
    monkeypatch.setitem(kafka_producer.SOURCES, "openalex", live_source)
    settings.ingestion.max_records = 10
    records = kafka_producer.fetch_all(["arxiv", "openalex"], "q", settings)
    assert [r.paper_id for r in records] == ["openalex:1"]


def test_fetch_all_dedupes_across_sources(monkeypatch: pytest.MonkeyPatch, settings: Settings):
    """Same DOI surfaced by two adapters must appear once."""
    from src.ingestion import kafka_producer

    def src_a(query, max_records=100, mailto="", **_):
        return [
            PaperRecord(
                paper_id="arxiv:1",
                source="arxiv",
                title="T",
                abstract="a",
                published="d",
                url="https://doi.org/10.1/same",
            )
        ]

    def src_b(query, max_records=100, mailto="", **_):
        return [
            PaperRecord(
                paper_id="pubmed:9",
                source="pubmed",
                title="T copy",
                abstract="a",
                published="d",
                url="https://doi.org/10.1/same/",
            ),
            PaperRecord(
                paper_id="pubmed:10",
                source="pubmed",
                title="Other",
                abstract="a",
                published="d",
                url="u-other",
            ),
        ]

    monkeypatch.setitem(kafka_producer.SOURCES, "arxiv", src_a)
    monkeypatch.setitem(kafka_producer.SOURCES, "pubmed", src_b)
    settings.ingestion.max_records = 10
    records = kafka_producer.fetch_all(["arxiv", "pubmed"], "q", settings)
    assert sorted(r.paper_id for r in records) == ["arxiv:1", "pubmed:10"]


def test_fetch_all_resume_skips_seen_ids(monkeypatch: pytest.MonkeyPatch, settings: Settings):
    from src.ingestion import kafka_producer

    def fake_arxiv(query, max_records=100, mailto="", **_):
        return [
            PaperRecord(
                paper_id=f"arxiv:{i}",
                source="arxiv",
                title="t",
                abstract="a",
                published="d",
                url=f"u{i}",
            )
            for i in range(4)
        ]

    monkeypatch.setitem(kafka_producer.SOURCES, "arxiv", fake_arxiv)
    settings.ingestion.max_records = 10
    records = kafka_producer.fetch_all(["arxiv"], "q", settings, resume_seen={"arxiv:0", "arxiv:2"})
    assert [r.paper_id for r in records] == ["arxiv:1", "arxiv:3"]


def test_spool_seen_ids_tolerates_torn_line(tmp_path: Path):
    from src.ingestion.kafka_producer import _spool_seen_ids

    spool = tmp_path / "raw_papers.jsonl"
    spool.write_text(
        '{"paper_id": "x:1"}\n{"paper_id": "x:2"}\n{"paper_id": "x:3"',
        encoding="utf-8",
    )
    seen = _spool_seen_ids(spool)
    assert seen == {"x:1", "x:2"}  # torn last line ignored
    assert _spool_seen_ids(tmp_path / "missing.jsonl") == set()


# --------------------------------------------------------------------------- #
# Spool fallback (Kafka-less pipeline)
# --------------------------------------------------------------------------- #


def test_publish_spools_to_jsonl_when_forced(tmp_path: Path):
    settings = Settings()
    settings.kafka.spool_dir = str(tmp_path / "spool")

    record = PaperRecord(
        paper_id="x:1", source="t", title="T", abstract="A", published="d", url="u"
    )
    count, mode = publish([record], settings, force_spool=True)

    assert (count, mode) == (1, "spool")
    spool_file = tmp_path / "spool" / "raw_papers.jsonl"
    lines = spool_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["paper_id"] == "x:1"


def test_spool_writer_appends(tmp_path: Path):
    writer = SpoolWriter(tmp_path / "out.jsonl")
    writer.send({"a": 1})
    writer.send({"b": 2})
    writer.flush()
    writer.close()
    content = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(content) == 2


# --------------------------------------------------------------------------- #
# PDF text cleaning
# --------------------------------------------------------------------------- #


def test_clean_text_dehyphenates_and_collapses():
    raw = "neuro-\ndegeneration is a\n\n\n\nmajor challenge."
    cleaned = clean_text(raw)
    assert "neurodegeneration" in cleaned
    assert "\n\n\n" not in cleaned


def test_drop_repeated_headers():
    pages = 5
    header = "Nature Reviews | Neurology"
    body = "\n".join(
        f"{header}\nPage {i} unique experimental findings about metals in the brain here."
        for i in range(pages)
    )
    kept = drop_repeated_lines(body, pages=pages)
    assert header not in kept
    assert "unique experimental findings" in kept


def test_drop_repeated_keeps_short_docs_untouched():
    text = "header\nheader\nreal content line one"
    assert drop_repeated_lines(text, pages=2) == text  # heuristic only fires on multi-page docs


# --------------------------------------------------------------------------- #
# Gauntlet hardening: adapter fallback branches
# --------------------------------------------------------------------------- #

from src.ingestion import pdf_extractor as pdfx  # noqa: E402
from src.ingestion import sources as src_sources  # noqa: E402


def _mock_client(monkeypatch: pytest.MonkeyPatch, handler) -> None:
    monkeypatch.setattr(
        src_sources,
        "_client",
        lambda mailto: httpx.Client(transport=httpx.MockTransport(handler)),
    )


def test_fetch_arxiv_paginates_and_tolerates_missing_pdf_link(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(int(request.url.params["start"]))
        if int(request.url.params["start"]) == 0:
            return httpx.Response(200, text=ARXIV_ATOM)
        pdf_tag = ' <link title="pdf" href="https://arxiv.org/pdf/2601.00001v1"/>'
        return httpx.Response(200, text=ARXIV_ATOM.replace(pdf_tag, ""))

    def fake_sleep(_seconds: float) -> None:
        return None  # keep the 3s etiquette delay out of tests

    monkeypatch.setattr(src_sources.time, "sleep", fake_sleep)
    _mock_client(monkeypatch, handler)

    records = src_sources.fetch_arxiv("metals", max_records=60)
    assert calls == [0, 50]  # two pages requested
    assert len(records) == 2
    assert records[1].pdf_url == ""  # entry without a pdf <link>
    assert records[0].published == "2026-02-01"


def test_fetch_pubmed_empty_result_set_short_circuits(monkeypatch: pytest.MonkeyPatch):
    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, text='{"esearchresult": {"idlist": []}}')

    _mock_client(monkeypatch, handler)
    assert src_sources.fetch_pubmed("nothing matches") == []
    assert len(requested) == 1  # esummary never called


def test_fetch_pubmed_doi_fallback_and_author_cap(monkeypatch: pytest.MonkeyPatch):
    many_authors = {"authors": [{"name": f"A{i}"} for i in range(15)]}
    doc = {
        "uids": ["9"],
        "9": {
            "title": "No DOI here..",
            "pubdate": "2025 Dec 1",
            **many_authors,
            "articleids": [{"idtype": "pmc", "value": "PMC1"}],
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "esearch" in str(request.url):
            return httpx.Response(200, text='{"esearchresult": {"idlist": ["9"]}}')
        return httpx.Response(200, text=json.dumps({"result": doc}))

    monkeypatch.setattr(src_sources.time, "sleep", lambda _s: None)
    _mock_client(monkeypatch, handler)

    records = src_sources.fetch_pubmed("q")
    (record,) = records
    assert record.url == "https://pubmed.ncbi.nlm.nih.gov/9/"  # no DOI -> landing page
    assert record.title == "No DOI here"  # single trailing dot stripped
    assert len(record.authors) == 10  # capped


def test_fetch_openalex_walks_cursor_pages(monkeypatch: pytest.MonkeyPatch):
    pages = [
        {"meta": {"next_cursor": "cur-2"}, "results": [_openalex_work("W1")]},
        {"meta": {"next_cursor": None}, "results": [_openalex_work("W2")]},
    ]
    seen_cursors: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_cursors.append(request.url.params.get("cursor", ""))
        return httpx.Response(200, text=json.dumps(pages[len(seen_cursors) - 1]))

    monkeypatch.setattr(src_sources.time, "sleep", lambda _s: None)
    _mock_client(monkeypatch, handler)

    records = src_sources.fetch_openalex("q", max_records=10)
    assert [r.paper_id for r in records] == ["openalex:W1", "openalex:W2"]
    assert seen_cursors == ["*", "cur-2"]


def _openalex_work(work_id: str) -> dict:
    return {
        "id": f"https://openalex.org/{work_id}",
        "title": f"Work {work_id}",
        "abstract_inverted_index": {"hello": [0]},
        "publication_date": "2026-01-30T00:00:00",
        "doi": f"https://doi.org/10.1/{work_id}",
        "open_access": {"oa_url": "https://oa/x"},
        "primary_location": {"landing_page_url": "https://lp/x"},
        "authorships": [{"author": {"display_name": "A"}}],
    }


def test_openalex_record_survives_missing_optional_fields():
    work = {"id": "https://openalex.org/W99", "display_name": "Bare work"}
    record = src_sources._openalex_record(work)
    assert record.title == "Bare work"  # title -> display_name fallback
    assert record.abstract == ""  # no inverted index
    assert record.pdf_url == "" and record.authors == []


def test_arxiv_record_builder_from_element():
    entry = ET.fromstring(ARXIV_ATOM).find("atom:entry", src_sources._ATOM_NS)
    record = src_sources._arxiv_record(entry)
    assert record.paper_id == "arxiv:2601.00001v1"
    assert record.abstract == "We study copper and zinc in plaques."


# --------------------------------------------------------------------------- #
# Gauntlet hardening: Kafka producer branches
# --------------------------------------------------------------------------- #

from src.ingestion import kafka_producer as kp  # noqa: E402
from src.ingestion.spark_processor import _collect_stats, _process_partition  # noqa: E402


class FakeKafkaProducer:
    instances: list[FakeKafkaProducer] = []

    def __init__(self, **_config):
        self.sent: list[tuple[str, dict, str]] = []
        self.flushed = self.closed = False
        FakeKafkaProducer.instances.append(self)

    def send(self, topic, value, key=None):
        self.sent.append((topic, value, str(key)))

    def flush(self):
        self.flushed = True

    def close(self):
        self.closed = True


def _one_record() -> PaperRecord:
    return PaperRecord(
        paper_id="arxiv:77", source="arxiv", title="T", abstract="A", published="2026", url="u"
    )


def test_publish_uses_kafka_when_broker_available(monkeypatch: pytest.MonkeyPatch, settings):
    FakeKafkaProducer.instances.clear()
    fake_module = types.ModuleType("kafka")
    fake_module.KafkaProducer = FakeKafkaProducer
    monkeypatch.setitem(sys.modules, "kafka", fake_module)

    count, mode = kp.publish([_one_record()], settings)
    assert (count, mode) == (1, "kafka")
    producer = FakeKafkaProducer.instances[-1]
    assert producer.sent[0][0] == settings.kafka.topic_raw
    assert producer.sent[0][2] == "arxiv:77"
    assert producer.flushed and producer.closed


def test_make_producer_falls_back_when_broker_unreachable(monkeypatch: pytest.MonkeyPatch):
    class FakeKafkaError(Exception):
        pass

    class NoBrokersProducer:
        def __init__(self, **_kw):
            raise FakeKafkaError("NoBrokersAvailable")

    fake_module = types.ModuleType("kafka")
    fake_module.KafkaProducer = NoBrokersProducer
    monkeypatch.setitem(sys.modules, "kafka", fake_module)

    producer, mode = kp._make_producer(Settings())
    assert producer is None and mode == "spool"


def test_publish_spools_without_kafka_installed(monkeypatch, tmp_path, settings):
    monkeypatch.setitem(sys.modules, "kafka", None)  # simulates ImportError on `from kafka import`
    settings.kafka.spool_dir = str(tmp_path / "s")
    count, mode = kp.publish([_one_record()], settings, force_spool=False)
    assert mode == "spool" and count == 1


def test_producer_main_reports_published(monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setattr(kp, "fetch_all", lambda *a, **k: [_one_record()])
    captured = {}

    def fake_publish(records, s, force_spool=False):
        captured["force"] = force_spool
        return len(records), "spool"

    monkeypatch.setattr(kp, "publish", fake_publish)
    assert kp.main(["--query", "q", "--spool"]) == 0
    assert json.loads(capsys.readouterr().out) == {"published": 1, "mode": "spool"}
    assert captured["force"] is True


def test_producer_main_returns_error_when_nothing_fetched(monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setattr(kp, "fetch_all", lambda *a, **k: [])
    assert kp.main(["--query", "q"]) == 1
    assert "no records fetched" in capsys.readouterr().out


def test_read_documents_skips_blanks_and_honors_limit(tmp_path):
    spool = tmp_path / "docs.jsonl"
    rows = [{"paper_id": str(i), "text": "t"} for i in range(4)]
    spool.write_text(
        "\n".join([""] + [json.dumps(r) for r in rows[:2]] + ["", json.dumps(rows[2])]),
        encoding="utf-8",
    )
    from src.graph.ontologist import read_documents

    assert [d["paper_id"] for d in read_documents(spool)] == ["0", "1", "2"]
    assert read_documents(spool, limit=1)[0]["paper_id"] == "0"


# --------------------------------------------------------------------------- #
# Gauntlet hardening: Spark ETL pieces that run without a cluster
# --------------------------------------------------------------------------- #


def test_process_partition_yields_docs_and_error_records(monkeypatch, tmp_path):
    from src.ingestion import pdf_extractor

    class FakeDoc:
        @staticmethod
        def to_dict():
            return {"paper_id": "good"}

    def flaky_extract(path: str):
        if Path(path).name == "bad.pdf":
            raise ValueError("scanned image PDF")
        return FakeDoc()

    monkeypatch.setattr(pdf_extractor, "extract_document", flaky_extract)

    lines = list(_process_partition(["/data/good.pdf", "/data/bad.pdf"]))
    payloads = [json.loads(line) for line in lines]
    assert payloads[0]["paper_id"] == "good"
    assert "__error__" in payloads[1] and "scanned" in payloads[1]["reason"]


def test_collect_stats_counts_good_and_failed(tmp_path):
    part_a = tmp_path / "part-a.json"
    part_a.write_text('{"paper_id": "ok"}\n{"__error__": "x"}\n', encoding="utf-8")
    part_b = tmp_path / "part-b.json"
    part_b.write_text('{"paper_id": "ok2"}\n', encoding="utf-8")

    stats = _collect_stats(str(tmp_path))
    assert stats == {"processed": 2, "failed": 1, "output": str(tmp_path)}


def test_run_spark_requires_pyspark():
    try:
        import pyspark.sql  # noqa: F401

        pytest.skip("pyspark installed; the missing-extra branch cannot be exercised")
    except ImportError:
        pass
    with pytest.raises(SystemExit, match="PySpark missing"):
        from src.ingestion.spark_processor import run_spark

        run_spark(Path("."), Path("out"))


# --------------------------------------------------------------------------- #
# Gauntlet hardening: PDF extraction ladder
# --------------------------------------------------------------------------- #


def _build_pdf(path: Path, lines: list[str]) -> None:
    """Assemble a tiny but valid one-page PDF with computed xref offsets."""
    content_lines = ["BT", "/F1 14 Tf", "72 720 Td", "16 TL"]
    for i, raw_line in enumerate(lines):
        safe = raw_line.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
        prefix = "T*" if i else ""
        content_lines.append(f"{prefix} ({safe}) Tj".strip())
    content_lines.append("ET")
    stream = "\n".join(content_lines).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    blob = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(blob))
        blob += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(blob)
    blob += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        blob += f"{offset:010d} 00000 n \n".encode()
    blob += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n"
    ).encode()
    path.write_bytes(bytes(blob))


def test_extract_text_pypdf_reads_generated_pdf(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _build_pdf(pdf, ["Metal Dyshomeostasis in Aging Brains", "Copper accumulates in plaques."])

    text, warnings = pdfx.extract_text_pypdf(pdf)
    assert "Metal Dyshomeostasis" in text
    assert warnings == []


def test_extract_text_pypdf_warns_on_corrupt_page(tmp_path, monkeypatch):
    pdf = tmp_path / "flaky.pdf"
    _build_pdf(pdf, ["first page fine"])

    class CorruptPage:
        def extract_text(self):
            raise RuntimeError("corrupt xref")

    class FakeReader:
        def __init__(self, _path):
            pass

        @property
        def pages(self):
            return [CorruptPage(), CorruptPage()]

    monkeypatch.setattr(pdfx, "PdfReader", FakeReader)

    text, warnings = pdfx.extract_text_pypdf(pdf)
    assert text == ""
    assert warnings == [
        "page 1: extract_text failed (corrupt xref)",
        "page 2: extract_text failed (corrupt xref)",
    ]


def test_extract_text_ladder_falls_back_to_pypdf(tmp_path):
    pdf = tmp_path / "doc.pdf"
    _build_pdf(pdf, ["Ladder fallback check with enough length"])

    text, warnings = pdfx.extract_text(pdf)  # unstructured not installed here
    assert "Ladder fallback" in text
    assert warnings == []


def test_extract_document_full_pass_with_title_guess(tmp_path, monkeypatch):
    pdf = tmp_path / "2026-zinc-study.pdf"
    _build_pdf(
        pdf,
        ["Zinc Oxide Nanostructures for Drug Delivery", "Methods and results follow here."],
    )

    doc = pdfx.extract_document(pdf)
    assert doc.paper_id == "2026-zinc-study"  # stem used when no id given
    assert "Nanostructures" in doc.title
    assert doc.warnings == []


def test_extract_document_rejects_scanned_pdf(tmp_path, monkeypatch):
    pdf = tmp_path / "scan.pdf"
    _build_pdf(pdf, ["anything"])
    monkeypatch.setattr(pdfx, "extract_text", lambda p: ("", []))

    with pytest.raises(ValueError, match="no extractable text"):
        pdfx.extract_document(pdf)


def test_extract_document_appends_vlm_figure_analyses(tmp_path, monkeypatch):
    pdf = tmp_path / "figs.pdf"
    _build_pdf(pdf, ["Figure-heavy study"])
    monkeypatch.setattr(
        pdfx,
        "extract_text",
        lambda p: ("Title line long enough to win.\nBody text.", []),
    )
    fake_llm = types.SimpleNamespace(invoke_vision=lambda prompt, img: None)
    monkeypatch.setattr(
        pdfx,
        "describe_figures",
        lambda path, llm, title: [
            {"page": 0, "caption_guess": "Aggregation curve", "key_findings": ["f1", "f2"]}
        ],
    )

    doc = pdfx.extract_document(pdf, use_vlm=True, vlm_llm=fake_llm)
    assert doc.figures and "## Figure Analyses (VLM)" in doc.text
    assert "Aggregation curve" in doc.text


def test_describe_figures_parses_warns_and_continues(tmp_path, monkeypatch):
    pdf = tmp_path / "charts.pdf"
    _build_pdf(pdf, ["chart page"])

    replies = [
        ValueError("render exploded"),  # page 0: generic failure -> skipped, loop continues
        "not json at all",  # page 1: unparseable -> caption_guess fallback
        '{"caption_guess": "phase diagram", "key_findings": ["k"]}',  # page 2: parsed
    ]

    class FakeVisionLLM:
        def invoke_vision(self, prompt, image_b64):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            from src.models.vllm_client import LLMResponse

            return LLMResponse(content=reply)

    monkeypatch.setattr(pdfx, "_page_count", lambda p: 3)
    monkeypatch.setattr(pdfx, "render_page_png_b64", lambda p, page_number=0, zoom=2.0: "img")

    figures = pdfx.describe_figures(pdf, FakeVisionLLM(), title="t")
    assert len(figures) == 2
    assert figures[0]["caption_guess"].startswith("not json")
    assert figures[1]["caption_guess"] == "phase diagram"


def test_describe_figures_stops_when_vlm_extras_missing(tmp_path, monkeypatch):
    pdf = tmp_path / "novlm.pdf"
    _build_pdf(pdf, ["no pymupdf here"])

    def no_fitz(*_a, **_kw):
        raise ImportError("fitz missing")

    monkeypatch.setattr(pdfx, "_page_count", lambda p: 2)
    monkeypatch.setattr(pdfx, "render_page_png_b64", no_fitz)

    assert pdfx.describe_figures(pdf, object(), title="t") == []


# --------------------------------------------------------------------------- #
# Gauntlet survivors: timing log, VLM gate, CLI arity, per-page request math
# --------------------------------------------------------------------------- #


def test_fetch_all_logs_elapsed_per_source(monkeypatch, settings: Settings, caplog):
    from src.ingestion import kafka_producer

    monkeypatch.setitem(kafka_producer.SOURCES, "arxiv", lambda **_: [])
    ticks = iter([100.0, 102.5])
    monkeypatch.setattr(kafka_producer.time, "monotonic", lambda: next(ticks))

    with caplog.at_level("INFO", logger="src.ingestion.kafka_producer"):
        kafka_producer.fetch_all(["arxiv"], "query", settings)

    assert "arxiv: 0 records in 2.5s" in caplog.text


def test_extract_document_vlm_gate_requires_flag_and_model(tmp_path, monkeypatch):
    """describe_figures runs only when use_vlm AND a model are both present."""
    pdf = tmp_path / "paper.pdf"
    _build_pdf(pdf, ["Copper chelation disaggregates amyloid plaques in vitro."])

    def fake_describe(_path, _llm, title=""):
        return [{"caption_guess": "phase diagram"}]

    monkeypatch.setattr(pdfx, "describe_figures", fake_describe)

    base = pdfx.extract_document(pdf)
    gated_off = pdfx.extract_document(pdf, use_vlm=False, vlm_llm=object())
    no_model = pdfx.extract_document(pdf, use_vlm=True, vlm_llm=None)
    for doc in (gated_off, no_model):
        assert doc.figures == []
        assert doc.text == base.text  # figure appendix appended only when the gate opens
    assert base.figures == []


def test_pdf_extractor_cli_rejects_wrong_arg_count():
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, "-m", "src.ingestion.pdf_extractor"],
        capture_output=True,
        text=True,
        cwd=str(repo_root),
        timeout=60,
        check=False,
    )
    assert proc.returncode == 2
    assert "usage:" in proc.stdout + proc.stderr


def test_fetch_arxiv_requests_exact_remaining_per_page(monkeypatch):
    from src.ingestion import sources

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, text=ARXIV_ATOM)

    monkeypatch.setattr(
        sources, "_client", lambda mailto: httpx.Client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(sources.time, "sleep", lambda _s: None)

    sources.fetch_arxiv("metals brain", max_records=80)  # pages at offsets 0 and 50

    assert [p["max_results"] for p in seen] == ["50", "30"]


def test_openalex_url_prefers_doi_then_landing_page():
    from src.ingestion.sources import _openalex_record

    work = {
        "id": "https://openalex.org/W9",
        "title": "No DOI here",
        "abstract_inverted_index": {"plaques": [0]},
        "primary_location": {"landing_page_url": "https://example/landing"},
        "open_access": {},
        "authorships": [],
    }
    record = _openalex_record(work)
    assert record.url == "https://example/landing"
    assert record.pdf_url == ""  # oa_url absent -> empty primary pdf fallback too

    with_doi = {**work, "doi": "https://doi.org/10.1/abc"}
    assert _openalex_record(with_doi).url == "https://doi.org/10.1/abc"


def test_fetch_openalex_requests_exact_remaining_per_page(monkeypatch):
    from src.ingestion import sources

    pages = [
        {
            "meta": {"next_cursor": "c2"},
            "results": [
                {
                    "id": f"https://openalex.org/W{i}",
                    "title": f"t{i}",
                    "abstract_inverted_index": {"a": [0]},
                }
                for i in range(3)
            ],
        },
        {
            "meta": {"next_cursor": None},
            "results": [
                {
                    "id": "https://openalex.org/W9",
                    "title": "t9",
                    "abstract_inverted_index": {"b": [0]},
                }
            ],
        },
    ]
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        return httpx.Response(200, json=pages.pop(0))

    monkeypatch.setattr(
        sources, "_client", lambda mailto: httpx.Client(transport=httpx.MockTransport(handler))
    )
    monkeypatch.setattr(sources.time, "sleep", lambda _s: None)

    records = sources.fetch_openalex("open science", max_records=10)

    assert [p["per-page"] for p in seen] == ["10", "7"]  # page 2 shrinks to the remainder
    assert len(records) == 4
