"""Cross-run monitoring tests (issue #6).

Each monitor exists to catch a failure that every within-run check passes, so
each test constructs exactly that situation: a pipeline that stopped, a
partition that arrived half-empty, a feed degrading toward a threshold it has
not crossed yet.
"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src import monitoring
from src.monitoring import BREACH, OK

NOW = dt.datetime(2024, 9, 20, 12, 0, 0)


def runs_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def healthy_runs(n: int = 8, model: str = "fct_orders", row_count: int = 2000):
    return runs_frame(
        [
            {
                "run_id": f"r{i}",
                "model": model,
                "row_count": row_count,
                "status": "success",
                "completed_at": NOW - dt.timedelta(days=n - i),
            }
            for i in range(n)
        ]
    )


# --------------------------------------------------------------------------
# Freshness
# --------------------------------------------------------------------------

def test_recent_run_is_fresh():
    runs = runs_frame(
        [{"run_id": "r1", "model": "fct_orders", "row_count": 10,
          "status": "success", "completed_at": NOW - dt.timedelta(hours=2)}]
    )

    (finding,) = monitoring.check_freshness(runs, now=NOW)

    assert finding.status == OK


def test_stale_warehouse_is_a_breach():
    """The pipeline stopped. Every table is still there and still valid."""
    runs = runs_frame(
        [{"run_id": "r1", "model": "fct_orders", "row_count": 10,
          "status": "success", "completed_at": NOW - dt.timedelta(hours=72)}]
    )

    (finding,) = monitoring.check_freshness(runs, now=NOW)

    assert finding.status == BREACH
    assert "72.0h ago" in finding.detail


def test_no_runs_at_all_is_a_breach():
    (finding,) = monitoring.check_freshness(pd.DataFrame(), now=NOW)
    assert finding.status == BREACH


def test_only_failed_runs_is_a_breach():
    """A failing pipeline is not a fresh one."""
    runs = runs_frame(
        [{"run_id": "r1", "model": "fct_orders", "row_count": 0,
          "status": "failed", "completed_at": NOW - dt.timedelta(minutes=5)}]
    )

    (finding,) = monitoring.check_freshness(runs, now=NOW)

    assert finding.status == BREACH


def test_freshness_is_judged_per_model():
    runs = runs_frame(
        [
            {"run_id": "r1", "model": "fct_orders", "row_count": 10,
             "status": "success", "completed_at": NOW - dt.timedelta(hours=1)},
            {"run_id": "r1", "model": "dim_customers", "row_count": 10,
             "status": "success", "completed_at": NOW - dt.timedelta(hours=96)},
        ]
    )

    findings = {f.subject: f for f in monitoring.check_freshness(runs, now=NOW)}

    assert findings["fct_orders"].status == OK
    assert findings["dim_customers"].status == BREACH


def test_sla_boundary():
    runs = runs_frame(
        [{"run_id": "r1", "model": "m", "row_count": 1, "status": "success",
          "completed_at": NOW - dt.timedelta(hours=25)}]
    )

    assert monitoring.check_freshness(runs, now=NOW, sla_hours=26)[0].status == OK
    assert monitoring.check_freshness(runs, now=NOW, sla_hours=24)[0].status == BREACH


# --------------------------------------------------------------------------
# Volume
# --------------------------------------------------------------------------

def test_steady_volume_passes():
    (finding,) = monitoring.check_volume(healthy_runs())
    assert finding.status == OK


def test_half_empty_partition_is_a_breach():
    """Every row valid, far too few of them. No row-level check sees this."""
    runs = healthy_runs()
    runs.loc[runs.index[-1], "row_count"] = 900

    (finding,) = monitoring.check_volume(runs)

    assert finding.status == BREACH
    assert "-55" in finding.detail


def test_unexpected_surge_is_also_a_breach():
    """A doubled partition usually means the feed was loaded twice."""
    runs = healthy_runs()
    runs.loc[runs.index[-1], "row_count"] = 4200

    (finding,) = monitoring.check_volume(runs)

    assert finding.status == BREACH


def test_volume_is_silent_without_enough_history():
    """Judging against one prior run is theatre."""
    runs = healthy_runs(n=2)
    assert monitoring.check_volume(runs) == []


def test_baseline_uses_median_not_mean():
    """One freak day must not move the baseline it is judged against.

    With a mean baseline, a single 10x partition drags the expectation up so
    far that the next *normal* day looks like a collapse.
    """
    runs = healthy_runs(n=8)
    runs.loc[runs.index[-2], "row_count"] = 20_000  # yesterday was a freak

    (finding,) = monitoring.check_volume(runs)

    assert finding.status == OK, "a median baseline absorbs one outlier"
    assert finding.expected == 2000


def test_volume_tolerance_is_configurable():
    runs = healthy_runs()
    runs.loc[runs.index[-1], "row_count"] = 2600  # +30%

    assert monitoring.check_volume(runs, tolerance=0.4)[0].status == OK
    assert monitoring.check_volume(runs, tolerance=0.2)[0].status == BREACH


# --------------------------------------------------------------------------
# Drift
# --------------------------------------------------------------------------

def checks_frame(rates: list[float], dataset="orders", check="not_null"):
    return pd.DataFrame(
        [
            {
                "run_id": f"r{i}",
                "dataset": dataset,
                "check_name": check,
                "failure_rate": rate,
                "checked_at": NOW - dt.timedelta(days=len(rates) - i),
            }
            for i, rate in enumerate(rates)
        ]
    )


def test_stable_failure_rate_passes():
    (finding,) = monitoring.check_drift(checks_frame([0.015] * 8))
    assert finding.status == OK


def test_gradual_degradation_is_caught_before_the_absolute_gate():
    """1.5% -> 7% still passes the 8% quarantine gate. Drift catches it."""
    (finding,) = monitoring.check_drift(checks_frame([0.015] * 7 + [0.07]))

    assert finding.status == BREACH
    assert "+5.50pp" in finding.detail


def test_improvement_is_not_a_breach():
    """A feed getting cleaner is not a problem."""
    (finding,) = monitoring.check_drift(checks_frame([0.05] * 7 + [0.001]))
    assert finding.status == OK


def test_drift_is_silent_without_enough_history():
    assert monitoring.check_drift(checks_frame([0.01, 0.02])) == []


def test_drift_is_judged_per_check():
    stable = checks_frame([0.01] * 8, dataset="orders", check="not_null")
    degrading = checks_frame([0.01] * 7 + [0.09], dataset="reviews", check="value_range")

    findings = {
        f.subject: f for f in monitoring.check_drift(pd.concat([stable, degrading]))
    }

    assert findings["orders.not_null"].status == OK
    assert findings["reviews.value_range"].status == BREACH


def test_empty_history_yields_no_findings():
    assert monitoring.check_drift(pd.DataFrame()) == []


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def test_report_raises_on_breach():
    report = monitoring.MonitorReport()
    report.extend(monitoring.check_freshness(pd.DataFrame(), now=NOW))

    with pytest.raises(monitoring.MonitoringBreach, match="SLA breach"):
        report.raise_for_breaches()


def test_report_is_quiet_when_healthy():
    report = monitoring.MonitorReport()
    report.extend(monitoring.check_volume(healthy_runs()))

    assert report.ok
    report.raise_for_breaches()


def test_report_renders_every_finding():
    report = monitoring.MonitorReport()
    report.extend(monitoring.check_freshness(healthy_runs(), now=NOW))
    report.extend(monitoring.check_volume(healthy_runs()))

    rendered = report.render()

    assert "freshness" in rendered
    assert "volume" in rendered


def test_findings_serialise_for_persistence():
    report = monitoring.MonitorReport()
    report.extend(monitoring.check_volume(healthy_runs()))

    frame = report.to_frame()

    assert {"kind", "subject", "status", "observed", "expected", "detail"} <= set(
        frame.columns
    )
    assert len(frame) == len(report.findings)


# --------------------------------------------------------------------------
# Against real accumulated history
# --------------------------------------------------------------------------

@pytest.mark.integration
def test_monitoring_reads_real_pipeline_history(tmp_path, monkeypatch):
    """End to end: run the pipeline several times, then monitor it.

    The monitors are only worth anything if they work on the shape of data the
    pipeline actually writes, rather than on frames constructed to suit them.
    """
    import os

    from src import bronze, gold, silver
    from src.config import GeneratorConfig, StorageConfig, WarehouseConfig
    from src.generate_source_data import land
    from src.load_warehouse import load_models, load_quality_audit, load_run_log
    from src.storage import LocalStorage
    from src.warehouse import PostgresWarehouse

    wh = PostgresWarehouse(
        WarehouseConfig(
            backend="postgres",
            pg_host=os.environ.get("POSTGRES_HOST", "localhost"),
            pg_port=int(os.environ.get("POSTGRES_PORT", "5432")),
            pg_db=os.environ.get("POSTGRES_DB", "warehouse"),
            pg_user=os.environ.get("POSTGRES_USER", "warehouse"),
            pg_password=os.environ.get("POSTGRES_PASSWORD", "warehouse"),
        )
    )
    try:
        with wh.connect():
            pass
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no Postgres reachable: {exc}")

    for schema in ("mon_analytics", "mon_ops", "mon_audit"):
        wh.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')

    monkeypatch.setattr("src.load_warehouse.OPS_SCHEMA", "mon_ops")
    monkeypatch.setattr("src.load_warehouse.AUDIT_SCHEMA", "mon_audit")

    storage = LocalStorage(StorageConfig(backend="local"), root=str(tmp_path))
    storage.ensure_bucket()
    cfg = GeneratorConfig(customer_pool=300, products=80, orders_per_day=200, seed=3)

    try:
        days = [f"2024-09-{d:02d}" for d in range(1, 8)]
        for i, day in enumerate(days):
            land(storage, day, cfg)
            bronze_frames = bronze.run(storage, day)
            silver_frames, reports = silver.run(storage, bronze_frames, day, enforce=False)
            models = gold.run(storage, silver_frames, day)

            load_models(wh, models, day, schema="mon_analytics")
            load_quality_audit(wh, reports, f"run-{i}", day)
            load_run_log(
                wh, f"run-{i}", day,
                {k: len(v) for k, v in models.items()},
                status="success", duration_seconds=1.0,
            )

        runs, checks = monitoring.load_history(wh, ops_schema="mon_ops", audit_schema="mon_audit")

        assert not runs.empty, "the pipeline should have written a run log"
        assert not checks.empty, "the pipeline should have written check results"

        volume = monitoring.check_volume(runs)
        assert volume, "seven runs is enough history to judge volume"
        assert all(f.status == OK for f in volume), [f.detail for f in volume if not f.ok]

        drift = monitoring.check_drift(checks)
        assert all(f.status == OK for f in drift), [f.detail for f in drift if not f.ok]

        # completed_at records when the run finished, not which partition it
        # covered, so freshness tracks the pipeline's heartbeat rather than
        # the age of the data. These runs just finished, so it passes.
        fresh = monitoring.check_freshness(runs)
        assert fresh and all(f.status == OK for f in fresh)

        # And it breaches once that heartbeat stops.
        stalled = runs.copy()
        stalled["completed_at"] = stalled["completed_at"] - pd.Timedelta(days=3)
        stale = monitoring.check_freshness(stalled)
        assert stale and all(f.status == BREACH for f in stale)
    finally:
        for schema in ("mon_analytics", "mon_ops", "mon_audit"):
            wh.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


@pytest.mark.integration
def test_findings_persist_across_monitor_runs(tmp_path):
    import os

    from src.config import WarehouseConfig
    from src.warehouse import PostgresWarehouse

    wh = PostgresWarehouse(
        WarehouseConfig(
            backend="postgres",
            pg_host=os.environ.get("POSTGRES_HOST", "localhost"),
            pg_port=int(os.environ.get("POSTGRES_PORT", "5432")),
            pg_db=os.environ.get("POSTGRES_DB", "warehouse"),
            pg_user=os.environ.get("POSTGRES_USER", "warehouse"),
            pg_password=os.environ.get("POSTGRES_PASSWORD", "warehouse"),
        )
    )
    try:
        with wh.connect():
            pass
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"no Postgres reachable: {exc}")

    wh.execute('DROP SCHEMA IF EXISTS "mon_persist" CASCADE')
    wh.ensure_schema("mon_persist")
    try:
        report = monitoring.MonitorReport()
        report.extend(monitoring.check_volume(healthy_runs()))
        wh.append_rows(report.to_frame(), "mon_persist", "monitor_findings")
        wh.append_rows(report.to_frame(), "mon_persist", "monitor_findings")

        rows = wh.query('SELECT * FROM "mon_persist"."monitor_findings"')
        assert len(rows) == 2 * len(report.findings)
    finally:
        wh.execute('DROP SCHEMA IF EXISTS "mon_persist" CASCADE')
