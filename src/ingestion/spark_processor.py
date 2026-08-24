"""Distributed bulk-PDF ETL with Apache Spark ([bigdata] extra).

Driver lists PDF paths, workers read their local files and run the Archivist's
extractor, emitting one JSON line per document to ``output_dir/part-*``
(readable by :func:`src.graph.ontologist.read_documents`). Per-file failures
become ``{"__error__": ...}`` records instead of killing the job.

Requires Java 11/17 on the host (``JAVA_HOME``); on Windows also install
Hadoop winutils.exe. For single-machine runs under ~10k PDFs, plain
``python -m src.ingestion.pdf_extractor`` loops are usually faster than Spark
startup overhead — scale up when you cross into terabyte territory.

Usage::

    spark-submit --master "local[*]" src/ingestion/spark_processor.py \
        --input ./pdfs --output ./lake/cleaned
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path


def _process_partition(paths):
    """Worker-side mapPartitions body: extract each PDF, yield JSON lines."""
    import traceback

    from src.ingestion.pdf_extractor import extract_document

    for path in paths:
        try:
            doc = extract_document(path)
            yield json.dumps(doc.to_dict())
        except Exception as exc:  # noqa: BLE001 - keep one bad PDF from killing the partition
            yield json.dumps(
                {"__error__": str(path), "reason": str(exc), "trace": traceback.format_exc(limit=2)}
            )


def _collect_stats(output_dir: str) -> dict:
    """Count good vs failed records across the written part files."""
    good = bad = 0
    for part in sorted(glob.glob(output_dir + "/part-*")):
        for line in Path(part).read_text(encoding="utf-8").splitlines():
            payload = json.loads(line)
            if "__error__" in payload:
                bad += 1
            else:
                good += 1
    return {"processed": good, "failed": bad, "output": output_dir}


def run_spark(
    input_dir: Path, output_dir: Path, master: str = "local[*]", num_slices: int | None = None
):
    try:
        from pyspark.sql import SparkSession  # lazy: extra [bigdata]
    except ImportError as exc:
        raise SystemExit(
            "PySpark missing. Install it with: pip install -e '.[bigdata]' "
            "(and ensure JAVA_HOME points at Java 11/17)"
        ) from exc

    pdf_paths = sorted(glob.glob(str(input_dir / "**" / "*.pdf"), recursive=True))
    if not pdf_paths:
        raise SystemExit(f"no PDFs found under {input_dir}")

    session = SparkSession.builder.master(master).appName("synapse-pdf-etl").getOrCreate()
    sc = session.sparkContext
    slices = num_slices or min(len(pdf_paths), sc.defaultParallelism * 2)

    rdd = sc.parallelize(pdf_paths, numSlices=slices).mapPartitions(_process_partition)
    rdd.saveAsTextFile(str(output_dir))
    session.stop()

    return _collect_stats(str(output_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.ingestion.spark_processor")
    parser.add_argument("--input", required=True, help="directory containing PDF dumps")
    parser.add_argument("--output", required=True, help="output dir for cleaned JSONL parts")
    parser.add_argument("--master", default="local[*]", help="Spark master URL")
    parser.add_argument("--num-slices", type=int, default=None)
    args = parser.parse_args(argv)

    stats = run_spark(
        Path(args.input), Path(args.output), master=args.master, num_slices=args.num_slices
    )
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
