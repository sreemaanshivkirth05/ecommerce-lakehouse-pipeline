"""Airflow DAG: cross-run monitoring of freshness, volume and quality drift.

Separate from the pipeline DAG on purpose. A monitor that runs as the last task
of the pipeline cannot detect the pipeline not running, which is the failure it
most needs to catch — and that failure is invisible from inside the warehouse,
because every table is still there and every row still valid.

It runs hourly against a 26-hour freshness SLA. Hourly because the point is to
notice a gap quickly; 26 hours because the pipeline is daily and a tighter
window would fire on ordinary jitter.

Three tasks rather than one, so the Airflow UI says which SLA broke without
anyone opening a log.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow.sdk import dag, task
except ImportError:  # pragma: no cover - Airflow 2.x fallback
    from airflow.decorators import dag, task

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import monitoring  # noqa: E402
from src.warehouse import get_warehouse  # noqa: E402

log = logging.getLogger(__name__)

DEFAULT_ARGS = {
    "owner": "data-engineering",
    "retries": 1,
    "retry_delay": timedelta(minutes=2),
    "email_on_failure": False,
}


@dag(
    dag_id="ecommerce_monitoring",
    description="Freshness, volume and quality-drift monitoring.",
    schedule="@hourly",
    start_date=datetime(2024, 9, 1),
    catchup=False,
    max_active_runs=1,
    default_args=DEFAULT_ARGS,
    tags=["ecommerce", "monitoring", "sla"],
    doc_md=__doc__,
)
def ecommerce_monitoring():

    @task
    def freshness() -> dict:
        """Fail if the warehouse has gone stale.

        This is the task that catches the pipeline having silently stopped.
        """
        warehouse = get_warehouse()
        runs, _ = monitoring.load_history(warehouse)

        report = monitoring.MonitorReport()
        report.extend(monitoring.check_freshness(runs))
        log.info("\n%s", report.render())

        report.raise_for_breaches()
        return {"checked": len(report.findings)}

    @task
    def volume() -> dict:
        """Fail if a partition's row count departs from its trailing median.

        Catches the half-finished upstream export, which passes every
        row-level check because the rows it did deliver are all valid.
        """
        warehouse = get_warehouse()
        runs, _ = monitoring.load_history(warehouse)

        report = monitoring.MonitorReport()
        report.extend(monitoring.check_volume(runs))
        log.info("\n%s", report.render())

        report.raise_for_breaches()
        return {"checked": len(report.findings)}

    @task
    def drift() -> dict:
        """Fail if a quality check is failing more than it used to.

        The quarantine gate fires at an absolute threshold. This catches a
        feed degrading toward it, while there is still time to ask why.
        """
        warehouse = get_warehouse()
        _, checks = monitoring.load_history(warehouse)

        report = monitoring.MonitorReport()
        report.extend(monitoring.check_drift(checks))
        log.info("\n%s", report.render())

        report.raise_for_breaches()
        return {"checked": len(report.findings)}

    @task(trigger_rule="all_done")
    def record() -> int:
        """Persist every finding, including the ones that just failed a task.

        ``all_done`` because the findings from a breached SLA are the ones
        most worth keeping, and a task that only ran on success would drop
        exactly those.
        """
        warehouse = get_warehouse()
        report = monitoring.run(warehouse, persist=True)
        log.info("recorded %d finding(s)", len(report.findings))
        return len(report.findings)

    [freshness(), volume(), drift()] >> record()


ecommerce_monitoring()
