"""Stage-level benchmark across increasing data volumes.

Answers two questions the README should not have to guess at: where the time
actually goes, and at what volume this design stops being the right one.

The harness measures each stage separately rather than the pipeline as a
whole, because a single end-to-end number tells you nothing about what to fix.
It writes to a local directory lake and skips the warehouse load by default, so
a run needs no services.

    python -m scripts.benchmark --scales 2000 10000 50000
    python -m scripts.benchmark --scales 2000 10000 --engine duckdb
    python -m scripts.benchmark --scales 2000 10000 --json results.json

Volumes are expressed as orders per partition; the other five feeds scale with
it (roughly 1.9 line items and 1 payment per order, plus a customer and
product snapshot that do not grow with order volume).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import resource
import shutil
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from src import bronze, gold, silver
from src.config import SOURCE_DATASETS, GeneratorConfig, StorageConfig
from src.generate_source_data import build_all
from src.storage import LocalStorage

log = logging.getLogger(__name__)

INGEST_DATE = "2024-09-17"


@dataclass
class StageTiming:
    scale: int
    stage: str
    seconds: float
    rows: int
    peak_mb: float = 0.0

    @property
    def rows_per_second(self) -> float:
        return self.rows / self.seconds if self.seconds else 0.0


def peak_rss_mb() -> float:
    """Peak resident set size for the process, in MB.

    ru_maxrss is a high-water mark that never falls, so it answers the
    question that matters for a batch job: how much memory did this need at
    its worst, and would it survive on a box with less.
    """
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


class Timer:
    def __init__(self) -> None:
        self.elapsed = 0.0

    def __enter__(self) -> Timer:
        gc.collect()
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._start


def run_scale(orders_per_day: int, engine: str, repeats: int = 1) -> list[StageTiming]:
    """Time each stage at one volume.

    Each repeat gets a fresh lake directory so no measurement benefits from a
    previous run's page cache more than any other.
    """
    per_repeat: dict[str, list[tuple[float, int]]] = {}

    for _ in range(repeats):
        root = Path(tempfile.mkdtemp(prefix="bench-lake-"))
        try:
            storage = LocalStorage(StorageConfig(backend="local"), root=str(root))
            storage.ensure_bucket()

            cfg = GeneratorConfig(
                customer_pool=max(2_000, orders_per_day // 2),
                products=2_000,
                orders_per_day=orders_per_day,
            )

            with Timer() as t:
                frames = build_all(INGEST_DATE, cfg)
            source_rows = sum(len(f) for f in frames.values())
            per_repeat.setdefault("generate", []).append((t.elapsed, source_rows))

            from src.config import raw_key

            for dataset in SOURCE_DATASETS:
                storage.write_parquet(frames[dataset], raw_key(dataset, INGEST_DATE))

            with Timer() as t:
                bronze_frames = bronze.run(storage, INGEST_DATE)
            per_repeat.setdefault("bronze", []).append((t.elapsed, source_rows))

            with Timer() as t:
                silver_frames, _ = silver.run(
                    storage, bronze_frames, INGEST_DATE, enforce=False
                )
            silver_rows = sum(len(f) for f in silver_frames.values())
            per_repeat.setdefault("silver", []).append((t.elapsed, silver_rows))

            with Timer() as t:
                models = gold.run(storage, silver_frames, INGEST_DATE, engine=engine)
            gold_rows = sum(len(f) for f in models.values())
            per_repeat.setdefault("gold", []).append((t.elapsed, gold_rows))

            per_repeat.setdefault("_peak_mb", []).append((peak_rss_mb(), 0))

            del frames, bronze_frames, silver_frames, models
        finally:
            shutil.rmtree(root, ignore_errors=True)

    peak = max(v for v, _ in per_repeat.pop("_peak_mb", [(0.0, 0)]))
    return [
        StageTiming(
            scale=orders_per_day,
            stage=stage,
            seconds=statistics.median(s for s, _ in samples),
            rows=samples[0][1],
            peak_mb=peak,
        )
        for stage, samples in per_repeat.items()
    ]


def render(timings: list[StageTiming]) -> str:
    frame = pd.DataFrame([asdict(t) for t in timings])
    frame["rows_per_second"] = (frame["rows"] / frame["seconds"]).round(0).astype(int)
    frame["seconds"] = frame["seconds"].round(3)

    lines = []
    for scale, group in frame.groupby("scale"):
        total = group["seconds"].sum()
        peak = group["peak_mb"].max()
        lines.append(
            f"\n  {scale:,} orders/partition — {total:.2f}s total, peak RSS {peak:,.0f} MB"
        )
        lines.append(f"    {'stage':<10} {'seconds':>9} {'share':>7} {'rows':>10} {'rows/s':>10}")
        for row in group.itertuples():
            share = 100 * row.seconds / total if total else 0
            lines.append(
                f"    {row.stage:<10} {row.seconds:>9.3f} {share:>6.1f}% "
                f"{row.rows:>10,} {row.rows_per_second:>10,}"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the pipeline stages.")
    parser.add_argument(
        "--scales",
        type=int,
        nargs="+",
        default=[2_000, 10_000, 50_000],
        help="Orders per partition to measure.",
    )
    parser.add_argument("--engine", default="pandas", choices=("pandas", "duckdb"))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--json", help="Write raw timings to this path.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)

    timings: list[StageTiming] = []
    for scale in args.scales:
        print(f"measuring {scale:,} orders/partition ({args.engine}) ...", flush=True)
        timings.extend(run_scale(scale, args.engine, args.repeats))

    print(render(timings))

    if args.json:
        Path(args.json).write_text(
            json.dumps(
                {"engine": args.engine, "timings": [asdict(t) for t in timings]}, indent=2
            )
        )
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
