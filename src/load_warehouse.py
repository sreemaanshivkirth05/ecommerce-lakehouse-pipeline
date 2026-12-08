"""Load the Gold models, the quality audit and the run log into the warehouse.

Three schemas are written:

``analytics``      the star schema that dbt and BI tools read
``audit``          one row per quality check per run, kept across runs
``ops``            one row per pipeline run, for freshness and row-count trends

The audit and ops tables are appended rather than replaced. A single run's
check results are not very interesting; the same check's failure count over
thirty runs is what tells you a source system changed.
"""

from __future__ import annotations

import datetime as dt
import logging
from collections.abc import Sequence

import pandas as pd

from src import scd2
from src.config import PARTITION_COLUMN, PARTITIONED_MODELS
from src.quality.checks import QualityReport, combine

log = logging.getLogger(__name__)

ANALYTICS_SCHEMA = "analytics"
AUDIT_SCHEMA = "audit"
OPS_SCHEMA = "ops"

#: Dimensions that accumulate members, keyed by their natural key.
#:
#: These cannot be replaced wholesale. Each day's source snapshot quarantines a
#: slightly different set of rows, so replacing with a later snapshot can drop
#: a member that an earlier fact partition still references. Accumulating keeps
#: every member ever seen addressable, which is what a dimension owes its
#: facts. ``dim_date`` is absent deliberately: it is a static calendar with
#: nothing to accumulate.
ACCUMULATING_DIMENSIONS = {
    "dim_products": ("product_id",),
}

#: Dimensions kept with full Type 2 history.
#:
#: Only dim_customers, because only its attributes are asked about
#: historically: "what tier were they when they ordered" is a real question,
#: "what was this product's name last March" is not. Versioning a dimension
#: nobody queries historically is cost without benefit.
SCD2_DIMENSIONS = ("dim_customers",)


def load_models(
    warehouse,
    models: dict[str, pd.DataFrame],
    ingest_date: str,
    schema: str = ANALYTICS_SCHEMA,
) -> dict[str, int]:
    """Load each Gold model by the rule appropriate to its kind.

    Partitioned facts are merged one partition at a time, so rerunning a date
    replaces exactly that date and leaves every other partition untouched.
    Snapshot dimensions are replaced wholesale, because a snapshot *is* the
    current state and there is nothing to accumulate.
    """
    warehouse.ensure_schema(schema)
    loaded: dict[str, int] = {}

    for name, frame in models.items():
        if name in PARTITIONED_MODELS:
            loaded[name] = warehouse.merge_partition(
                frame, schema, name, PARTITION_COLUMN, ingest_date
            )
        elif name in SCD2_DIMENSIONS:
            result = scd2.load(warehouse, frame, schema, name, ingest_date)
            loaded[name] = len(result.new_versions)
        elif name in ACCUMULATING_DIMENSIONS:
            loaded[name] = warehouse.upsert(
                frame,
                schema,
                name,
                key_columns=ACCUMULATING_DIMENSIONS[name],
                watermark_column="snapshot_date",
            )
        else:
            loaded[name] = warehouse.replace_table(frame, schema, name)

    return loaded


def _append(warehouse, frame: pd.DataFrame, schema: str, table: str) -> int:
    """Append to a table, creating it on first use.

    A true ``INSERT``: the existing history is never read back, and the table is
    never dropped, so cost stays proportional to the new rows and grants and
    indexes survive. These are the two tables designed to grow across every
    run, which is exactly where rewriting the full history each night would
    hurt most.
    """
    if frame.empty:
        return 0

    warehouse.ensure_schema(schema)
    return warehouse.append_rows(frame, schema, table)


def load_quality_audit(
    warehouse,
    reports: Sequence[QualityReport],
    run_id: str,
    ingest_date: str,
) -> int:
    """Persist every check result from this run."""
    frame = combine(reports)
    if frame.empty:
        return 0

    frame.insert(0, "run_id", run_id)
    frame.insert(1, "ingest_date", ingest_date)
    frame.insert(2, "checked_at", pd.Timestamp(dt.datetime.now(dt.UTC)).tz_localize(None))

    _append(warehouse, frame, AUDIT_SCHEMA, "quality_checks")
    log.info("audit: recorded %d check result(s)", len(frame))
    return len(frame)


def load_run_log(
    warehouse,
    run_id: str,
    ingest_date: str,
    row_counts: dict[str, int],
    status: str,
    duration_seconds: float,
) -> None:
    """Record one row per model per run, for freshness and volume monitoring."""
    rows: list[dict] = [
        {
            "run_id": run_id,
            "ingest_date": ingest_date,
            "model": model,
            "row_count": count,
            "status": status,
            "duration_seconds": round(duration_seconds, 3),
            "completed_at": pd.Timestamp(dt.datetime.now(dt.UTC)).tz_localize(None),
        }
        for model, count in sorted(row_counts.items())
    ]
    _append(warehouse, pd.DataFrame(rows), OPS_SCHEMA, "pipeline_runs")
    log.info("ops: recorded run %s (%s)", run_id, status)
