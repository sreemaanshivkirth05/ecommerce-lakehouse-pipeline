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

from src.quality.checks import QualityReport, combine

log = logging.getLogger(__name__)

ANALYTICS_SCHEMA = "analytics"
AUDIT_SCHEMA = "audit"
OPS_SCHEMA = "ops"


def load_models(warehouse, models: dict[str, pd.DataFrame], schema: str = ANALYTICS_SCHEMA) -> dict[str, int]:
    """Replace each Gold model in the warehouse, returning rows loaded."""
    warehouse.ensure_schema(schema)
    loaded: dict[str, int] = {}
    for name, frame in models.items():
        loaded[name] = warehouse.replace_table(frame, schema, name)
    return loaded


def _append(warehouse, frame: pd.DataFrame, schema: str, table: str) -> None:
    """Append to a table, creating it on first use.

    Implemented as read-existing + concat + replace. That is the honest trade:
    it keeps one code path across Postgres and Snowflake and these tables are
    small, but it would need replacing with a true append before this ran at
    any real volume.
    """
    warehouse.ensure_schema(schema)
    existing = pd.DataFrame()
    try:
        existing = warehouse.query(f'SELECT * FROM "{schema}"."{table}"')
    except Exception:
        log.debug("%s.%s does not exist yet; creating", schema, table)

    if not existing.empty:
        existing.columns = [str(c).lower() for c in existing.columns]
        frame = pd.concat([existing, frame], ignore_index=True)

    warehouse.replace_table(frame, schema, table)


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
