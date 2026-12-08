"""End-to-end runner: raw -> bronze -> silver -> gold -> warehouse.

Airflow calls the individual stage functions as separate tasks so that a
failure is isolated to one stage and can be cleared and retried. This module
runs the same stages in one process, which is what the test suite, the Makefile
and anyone exploring the repo locally use::

    python -m src.pipeline --ingest-date 2024-09-17
    python -m src.pipeline --ingest-date 2024-09-17 --skip-warehouse
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
import uuid
from collections.abc import Sequence

import pandas as pd

from src import bronze, gold, silver
from src.config import STORAGE, WAREHOUSE, layer_key
from src.load_warehouse import load_models, load_quality_audit, load_run_log
from src.storage import Storage, get_storage
from src.warehouse import get_warehouse

log = logging.getLogger(__name__)


def read_layer(
    storage: Storage, layer: str, datasets: Sequence[str], ingest_date: str
) -> dict[str, pd.DataFrame]:
    """Read a whole medallion layer back from storage.

    Airflow runs each stage as a separate task in a separate process, so stages
    hand off through the lake rather than through XCom. XCom is a metadata
    store; putting frames of this size through it would be both slow and a
    misuse of the database behind it.
    """
    return {
        dataset: storage.read_parquet(layer_key(layer, dataset, ingest_date))
        for dataset in datasets
    }


def run_pipeline(
    ingest_date: str,
    *,
    skip_warehouse: bool = False,
    enforce_quality: bool = True,
) -> dict[str, int]:
    """Run every stage and return the row count of each Gold model."""
    run_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()

    storage = get_storage()
    log.info("run %s | storage: %s", run_id, storage.describe())

    bronze_frames = bronze.run(storage, ingest_date)
    silver_frames, reports = silver.run(
        storage, bronze_frames, ingest_date, enforce=enforce_quality
    )
    gold_models = gold.run(storage, silver_frames, ingest_date)

    row_counts = {name: len(frame) for name, frame in gold_models.items()}

    if not skip_warehouse:
        warehouse = get_warehouse()
        log.info("run %s | warehouse: %s", run_id, warehouse.describe())
        load_models(warehouse, gold_models, ingest_date)
        load_quality_audit(warehouse, reports, run_id, ingest_date)
        load_run_log(
            warehouse,
            run_id,
            ingest_date,
            row_counts,
            status="success",
            duration_seconds=time.perf_counter() - started,
        )

    elapsed = time.perf_counter() - started
    log.info(
        "run %s complete in %.1fs | %s",
        run_id, elapsed,
        ", ".join(f"{k}={v}" for k, v in sorted(row_counts.items())),
    )
    return row_counts


def run_backfill(
    start: str,
    end: str,
    *,
    skip_warehouse: bool = False,
    enforce_quality: bool = True,
) -> dict[str, dict[str, int]]:
    """Process a closed date range, oldest first.

    Running forward matters: each day's dimension snapshot supersedes the last,
    so processing out of order would leave the dimensions reflecting an earlier
    date than the facts. The facts themselves are partition-scoped and would be
    fine either way.
    """
    dates = [d.date().isoformat() for d in pd.date_range(start, end, freq="D")]
    log.info("backfilling %d partition(s): %s -> %s", len(dates), dates[0], dates[-1])

    results: dict[str, dict[str, int]] = {}
    for day in dates:
        results[day] = run_pipeline(
            day, skip_warehouse=skip_warehouse, enforce_quality=enforce_quality
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the lakehouse pipeline end to end.")
    parser.add_argument("--ingest-date", help="Single partition date (YYYY-MM-DD).")
    parser.add_argument("--start", help="First date of a backfill range.")
    parser.add_argument("--end", help="Last date of a backfill range, inclusive.")
    parser.add_argument(
        "--skip-warehouse",
        action="store_true",
        help="Build the lake layers but do not load the warehouse.",
    )
    parser.add_argument(
        "--no-enforce",
        action="store_true",
        help="Report quality failures without failing the run.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)-24s %(message)s",
        datefmt="%H:%M:%S",
    )
    log.info("storage backend=%s | warehouse backend=%s", STORAGE.backend, WAREHOUSE.backend)

    if args.start and args.end:
        run_backfill(
            args.start,
            args.end,
            skip_warehouse=args.skip_warehouse,
            enforce_quality=not args.no_enforce,
        )
    else:
        run_pipeline(
            args.ingest_date or dt.date.today().isoformat(),
            skip_warehouse=args.skip_warehouse,
            enforce_quality=not args.no_enforce,
        )


if __name__ == "__main__":
    main()
