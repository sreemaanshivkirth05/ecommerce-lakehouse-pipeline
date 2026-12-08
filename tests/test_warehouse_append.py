"""Tests for the audit/ops append path (issue #1).

These run against a real Postgres when one is reachable and skip otherwise, so
the suite still works with no services running. CI provides the service
container, which is where the guarantees below actually get exercised.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.config import WarehouseConfig
from src.load_warehouse import load_quality_audit, load_run_log
from src.warehouse import PostgresWarehouse

pytestmark = pytest.mark.integration


def _config() -> WarehouseConfig:
    return WarehouseConfig(
        backend="postgres",
        pg_host=os.environ.get("POSTGRES_HOST", "localhost"),
        pg_port=int(os.environ.get("POSTGRES_PORT", "5432")),
        pg_db=os.environ.get("POSTGRES_DB", "warehouse"),
        pg_user=os.environ.get("POSTGRES_USER", "warehouse"),
        pg_password=os.environ.get("POSTGRES_PASSWORD", "warehouse"),
    )


@pytest.fixture()
def warehouse():
    wh = PostgresWarehouse(_config())
    try:
        with wh.connect():
            pass
    except Exception as exc:  # pragma: no cover - depends on the environment
        pytest.skip(f"no Postgres reachable: {exc}")
    return wh


@pytest.fixture()
def scratch_schema(warehouse):
    schema = "test_append"
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    warehouse.ensure_schema(schema)
    yield schema
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def _rows(run_id: str, n: int = 3) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": [run_id] * n,
            "check_name": [f"check_{i}" for i in range(n)],
            "failed_rows": list(range(n)),
            "passed": [True, False, True][:n],
        }
    )


def test_table_exists_is_false_before_and_true_after(warehouse, scratch_schema):
    assert not warehouse.table_exists(scratch_schema, "widgets")

    warehouse.append_rows(_rows("r1"), scratch_schema, "widgets")

    assert warehouse.table_exists(scratch_schema, "widgets")


def test_append_accumulates_across_runs(warehouse, scratch_schema):
    warehouse.append_rows(_rows("r1"), scratch_schema, "widgets")
    warehouse.append_rows(_rows("r2"), scratch_schema, "widgets")
    warehouse.append_rows(_rows("r3"), scratch_schema, "widgets")

    result = warehouse.query(f'SELECT run_id FROM "{scratch_schema}"."widgets"')

    assert len(result) == 9
    assert set(result["run_id"]) == {"r1", "r2", "r3"}


def test_append_does_not_recreate_the_table(warehouse, scratch_schema):
    """An index added by hand must survive subsequent appends.

    This is the regression that matters: the previous implementation dropped
    and recreated the table on every run, silently discarding grants and
    indexes.
    """
    warehouse.append_rows(_rows("r1"), scratch_schema, "widgets")
    warehouse.execute(
        f'CREATE INDEX widgets_run_id_idx ON "{scratch_schema}"."widgets" (run_id)'
    )

    warehouse.append_rows(_rows("r2"), scratch_schema, "widgets")

    indexes = warehouse.query(
        "SELECT indexname FROM pg_indexes WHERE schemaname = %s AND tablename = %s",
        (scratch_schema, "widgets"),
    )
    assert "widgets_run_id_idx" in set(indexes["indexname"])


def test_append_is_a_noop_on_an_empty_frame(warehouse, scratch_schema):
    assert warehouse.append_rows(pd.DataFrame(), scratch_schema, "widgets") == 0
    assert not warehouse.table_exists(scratch_schema, "widgets")


def test_append_preserves_nulls(warehouse, scratch_schema):
    frame = pd.DataFrame({"run_id": ["r1", "r2"], "amount": [1.5, None]})

    warehouse.append_rows(frame, scratch_schema, "widgets")
    result = warehouse.query(
        f'SELECT amount FROM "{scratch_schema}"."widgets" ORDER BY run_id'
    )

    assert result["amount"].iloc[0] == pytest.approx(1.5)
    assert pd.isna(result["amount"].iloc[1])


def test_quality_audit_accumulates_across_runs(warehouse, monkeypatch):
    """The end-to-end path, through load_quality_audit rather than the adapter."""
    import src.load_warehouse as lw
    from src.quality.checks import CheckResult, QualityReport

    monkeypatch.setattr(lw, "AUDIT_SCHEMA", "test_append_audit")
    warehouse.execute('DROP SCHEMA IF EXISTS "test_append_audit" CASCADE')

    report = QualityReport(dataset="customers")
    report.add(
        CheckResult(
            dataset="customers", check="not_null", column="email",
            passed=False, severity="ERROR", failed_rows=2, total_rows=10,
        )
    )

    try:
        first = load_quality_audit(warehouse, [report], "run-1", "2024-09-17")
        second = load_quality_audit(warehouse, [report], "run-2", "2024-09-17")

        assert first == second == 1
        total = warehouse.query(
            'SELECT run_id FROM "test_append_audit"."quality_checks"'
        )
        assert len(total) == 2
        assert set(total["run_id"]) == {"run-1", "run-2"}
    finally:
        warehouse.execute('DROP SCHEMA IF EXISTS "test_append_audit" CASCADE')


def test_run_log_accumulates_across_runs(warehouse, monkeypatch):
    import src.load_warehouse as lw

    monkeypatch.setattr(lw, "OPS_SCHEMA", "test_append_ops")
    warehouse.execute('DROP SCHEMA IF EXISTS "test_append_ops" CASCADE')

    try:
        load_run_log(warehouse, "run-1", "2024-09-17", {"fct_orders": 10}, "success", 1.0)
        load_run_log(warehouse, "run-2", "2024-09-17", {"fct_orders": 12}, "success", 1.1)

        rows = warehouse.query('SELECT run_id, row_count FROM "test_append_ops"."pipeline_runs"')
        assert len(rows) == 2
        assert sorted(rows["row_count"]) == [10, 12]
    finally:
        warehouse.execute('DROP SCHEMA IF EXISTS "test_append_ops" CASCADE')
