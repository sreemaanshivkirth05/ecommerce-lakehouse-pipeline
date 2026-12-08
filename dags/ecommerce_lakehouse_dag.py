"""Airflow DAG: raw -> bronze -> silver -> gold -> warehouse -> dbt.

Design notes
------------
*Stages hand off through the lake, not through XCom.* Each task re-reads the
layer it needs from object storage. XCom is backed by the metadata database and
is meant for small values; pushing frames of this size through it would be slow
and would couple task success to database size.

*The quality gate is its own task.* Validation could live inside the Silver
task, but splitting it means the Airflow UI shows "silver_build succeeded,
quality_gate failed", which says immediately whether the problem is the
transform or the data. It also lets an operator clear just the gate after
accepting a threshold change, without recomputing Silver.

*dbt test is a separate task from dbt run.* A failed test leaves the built
tables in place for inspection rather than rolling back work that may be fine.

The ``ingest_date`` is taken from the DAG run's logical date, so a backfill
reprocesses the correct partitions rather than today's.
"""

from __future__ import annotations

import logging
import os
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

try:
    # Airflow 3.x exposes the authoring API through airflow.sdk.
    from airflow.sdk import dag, task
except ImportError:  # pragma: no cover - Airflow 2.x fallback
    from airflow.decorators import dag, task

try:
    # Airflow 3.x: BashOperator ships in the standard provider package.
    from airflow.providers.standard.operators.bash import BashOperator
except ImportError:  # pragma: no cover - Airflow 2.x fallback
    from airflow.operators.bash import BashOperator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import bronze, gold, silver  # noqa: E402
from src.config import SILVER, SOURCE_DATASETS  # noqa: E402
from src.load_warehouse import (  # noqa: E402
    load_models,
    load_quality_audit,
    load_run_log,
)
from src.pipeline import read_layer  # noqa: E402
from src.storage import get_storage  # noqa: E402
from src.warehouse import get_warehouse  # noqa: E402

log = logging.getLogger(__name__)

DBT_DIR = REPO_ROOT / "dbt" / "ecommerce"

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=30),
    "depends_on_past": False,
    "email_on_failure": False,
}


@dag(
    dag_id="ecommerce_lakehouse",
    description="Medallion pipeline for the six e-commerce source feeds.",
    schedule="0 2 * * *",
    start_date=datetime(2024, 9, 1),
    # Catchup is on because each run now owns a partition: a missed day is a
    # missing partition, and backfilling it reproduces exactly that slice.
    catchup=True,
    # One run at a time. The fact merges are partition-scoped and would be
    # safe in parallel, but the dimension snapshots are not: two runs would
    # race to replace them and the winner would be whichever finished last.
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["ecommerce", "medallion", "dbt", "data-quality"],
    doc_md=__doc__,
)
def ecommerce_lakehouse():

    @task
    def generate_sources(ds: str = None) -> str:
        """Stand in for the extract step.

        In production this task would pull from the operational databases and
        the payment provider's API for the window the run covers. Here it
        synthesises the same six feeds, seeded off ``ds``, so a backfilled run
        regenerates exactly the slice that date would have produced.
        """
        from src.generate_source_data import land

        storage = get_storage()
        storage.ensure_bucket()

        total = land(storage, ds)
        log.info("landed %d rows for %s", total, ds)
        return ds

    @task
    def build_bronze(ingest_date: str) -> str:
        """Land each raw file in Bronze with ingestion lineage attached."""
        storage = get_storage()
        frames = bronze.run(storage, ingest_date)
        log.info("bronze rows: %d", sum(len(f) for f in frames.values()))
        return ingest_date

    @task
    def build_silver(ingest_date: str) -> dict:
        """Conform and quarantine. Reports findings without enforcing them.

        Enforcement is deliberately deferred to ``quality_gate`` so the two
        failure modes stay distinguishable in the UI.
        """
        storage = get_storage()
        bronze_frames = read_layer(storage, "bronze", SOURCE_DATASETS, ingest_date)
        silver_frames, reports = silver.run(
            storage, bronze_frames, ingest_date, enforce=False
        )

        return {
            "ingest_date": ingest_date,
            "row_counts": {k: len(v) for k, v in silver_frames.items()},
            "reports": [
                [r.as_dict() for r in report.results] for report in reports
            ],
        }

    @task
    def quality_gate(silver_result: dict) -> str:
        """Fail the run if the quarantine rate or schema drift crosses the line.

        Rebuilds the report objects from the serialised results rather than
        re-running the checks, so the gate judges exactly what Silver saw.
        """
        from src.quality.checks import reports_from_records

        reports = reports_from_records(silver_result["reports"])
        silver.gate(reports)
        log.info("quality gate passed across %d dataset report(s)", len(reports))
        return silver_result["ingest_date"]

    @task
    def build_gold(ingest_date: str) -> str:
        """Build the conformed star schema from validated Silver."""
        storage = get_storage()
        silver_frames = read_layer(storage, SILVER, SOURCE_DATASETS, ingest_date)
        models = gold.run(storage, silver_frames, ingest_date)
        log.info("gold models: %s", ", ".join(f"{k}={len(v)}" for k, v in models.items()))
        return ingest_date

    @task
    def load_to_warehouse(ingest_date: str, silver_result: dict) -> str:
        """Load Gold, the quality audit and the run log into the warehouse."""
        from src.quality.checks import reports_from_records

        started = time.perf_counter()
        run_id = uuid.uuid4().hex[:12]

        storage = get_storage()
        warehouse = get_warehouse()
        log.info("loading into %s", warehouse.describe())

        models = read_layer(storage, "gold", gold.GOLD_MODELS, ingest_date)
        row_counts = load_models(warehouse, models, ingest_date)

        reports = reports_from_records(silver_result["reports"])
        load_quality_audit(warehouse, reports, run_id, ingest_date)
        load_run_log(
            warehouse,
            run_id,
            ingest_date,
            row_counts,
            status="success",
            duration_seconds=time.perf_counter() - started,
        )
        return ingest_date

    dbt_env = {
        "DBT_PROFILES_DIR": str(DBT_DIR),
        "DBT_TARGET": os.environ.get("DBT_TARGET", "postgres"),
        "PATH": os.environ.get("PATH", ""),
        **{
            key: os.environ[key]
            for key in (
                "POSTGRES_HOST", "POSTGRES_PORT", "POSTGRES_USER",
                "POSTGRES_PASSWORD", "POSTGRES_DB",
                "SNOWFLAKE_ACCOUNT", "SNOWFLAKE_USER", "SNOWFLAKE_PASSWORD",
                "SNOWFLAKE_ROLE", "SNOWFLAKE_WAREHOUSE", "SNOWFLAKE_DATABASE",
                "SNOWFLAKE_SCHEMA",
            )
            if key in os.environ
        },
    }

    dbt_run = BashOperator(
        task_id="dbt_run",
        bash_command=f"cd {DBT_DIR} && dbt run --no-write-json",
        env=dbt_env,
        append_env=True,
    )

    dbt_test = BashOperator(
        task_id="dbt_test",
        bash_command=f"cd {DBT_DIR} && dbt test --no-write-json",
        env=dbt_env,
        append_env=True,
    )

    raw = generate_sources()
    bronze_done = build_bronze(raw)
    silver_result = build_silver(bronze_done)
    gated = quality_gate(silver_result)
    gold_done = build_gold(gated)
    loaded = load_to_warehouse(gold_done, silver_result)

    loaded >> dbt_run >> dbt_test


ecommerce_lakehouse()
