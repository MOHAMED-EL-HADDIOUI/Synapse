"""run_spark end-to-end against a fake SparkSession — no PySpark/JVM required."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from src.ingestion import spark_processor


class FakeRDD:
    def __init__(self, items: list, numSlices=None) -> None:  # noqa: N803
        self.items = items
        self.numSlices = numSlices  # noqa: N803 - mirrors pyspark's camelCase API
        self.records: list[dict] = []

    def mapPartitions(self, fn):  # noqa: N802 - mirrors pyspark's camelCase API
        self.records = list(fn(iter(self.items)))
        return self

    def saveAsTextFile(self, path: str) -> None:
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "part-00000").write_text(
            "\n".join(json.dumps(rec) for rec in self.records), encoding="utf-8"
        )


class FakeSparkContext:
    defaultParallelism = 2

    def parallelize(self, items, numSlices=None):  # noqa: N803
        rdd = FakeRDD(list(items), numSlices=numSlices)  # noqa: N803
        self.last_rdd = rdd
        return rdd


class FakeSession:
    def __init__(self) -> None:
        self.stopped = False
        self.sparkContext = FakeSparkContext()

    def stop(self) -> None:
        self.stopped = True


_session = FakeSession()


class FakeBuilder:
    def master(self, _master: str) -> FakeBuilder:
        return self

    def appName(self, _name: str) -> FakeBuilder:  # noqa: N802
        return self

    def getOrCreate(self) -> FakeSession:
        return _session


def _install_fake_pyspark(monkeypatch: pytest.MonkeyPatch) -> None:
    pyspark = types.ModuleType("pyspark")
    sql = types.ModuleType("pyspark.sql")
    sql.SparkSession = type("SparkSession", (), {"builder": FakeBuilder()})
    pyspark.sql = sql
    monkeypatch.setitem(sys.modules, "pyspark", pyspark)
    monkeypatch.setitem(sys.modules, "pyspark.sql", sql)


def test_run_spark_without_pyspark_exits(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "pyspark", None)  # forces ImportError on import
    with pytest.raises(SystemExit, match="PySpark missing"):
        spark_processor.run_spark(Path("in"), Path("out"))


def test_run_spark_without_pdfs_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _install_fake_pyspark(monkeypatch)
    with pytest.raises(SystemExit, match="no PDFs found"):
        spark_processor.run_spark(tmp_path, tmp_path / "out")


def test_run_spark_processes_files_and_collects_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_fake_pyspark(monkeypatch)
    input_dir = tmp_path / "pdfs"
    input_dir.mkdir()
    (input_dir / "a.pdf").write_bytes(b"%PDF-not-real")
    (input_dir / "b.pdf").write_bytes(b"%PDF-not-real")
    output_dir = tmp_path / "cleaned"

    stats = spark_processor.run_spark(input_dir, output_dir, num_slices=1)

    # The fake RDD feeds real paths through the real per-file extractor; both
    # stubs fail to parse, so each lands in an __error__ record.
    assert stats["failed"] == 2
    assert stats["processed"] == 0
    assert stats["output"] == str(output_dir)
    parts = list(output_dir.glob("part-*"))
    assert len(parts) == 1
    payloads = [json.loads(line) for line in parts[0].read_text(encoding="utf-8").splitlines()]
    assert all("__error__" in p for p in payloads)
    assert _session.stopped


def test_run_spark_default_slices_cap_at_twice_parallelism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_fake_pyspark(monkeypatch)
    input_dir = tmp_path / "pdfs"
    input_dir.mkdir()
    for i in range(20):
        (input_dir / f"{i}.pdf").write_bytes(b"%PDF-not-real")

    monkeypatch.setattr(_session.sparkContext, "defaultParallelism", 6)
    spark_processor.run_spark(input_dir, tmp_path / "out")

    # min(pdf_count, parallelism * 2); mutation flips degrade to +2 arithmetic or None.
    assert _session.sparkContext.last_rdd.numSlices == 12
