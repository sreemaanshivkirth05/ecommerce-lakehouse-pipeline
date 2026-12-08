"""Tests for the Gold-model load path (issue #2).

The guarantee under test: reloading a table must not destroy objects that
depend on it. dbt materialises its staging models as views over the Gold
tables, so a load that drops them breaks the warehouse until the next dbt run.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.config import WarehouseConfig
from src.warehouse import PostgresWarehouse

pytestmark = pytest.mark.integration


@pytest.fixture()
def warehouse():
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
    except Exception as exc:  # pragma: no cover - depends on the environment
        pytest.skip(f"no Postgres reachable: {exc}")
    return wh


@pytest.fixture()
def scratch_schema(warehouse):
    schema = "test_replace"
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
    warehouse.ensure_schema(schema)
    yield schema
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def _facts(ids: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"order_sk": ids, "net_revenue": [float(i) * 10 for i in ids]})


def test_replace_creates_the_table_when_absent(warehouse, scratch_schema):
    rows = warehouse.replace_table(_facts([1, 2, 3]), scratch_schema, "fct_orders")

    assert rows == 3
    assert warehouse.table_exists(scratch_schema, "fct_orders")


def test_replace_swaps_contents_rather_than_accumulating(warehouse, scratch_schema):
    warehouse.replace_table(_facts([1, 2, 3]), scratch_schema, "fct_orders")
    warehouse.replace_table(_facts([4, 5]), scratch_schema, "fct_orders")

    result = warehouse.query(f'SELECT order_sk FROM "{scratch_schema}"."fct_orders"')

    assert sorted(result["order_sk"]) == [4, 5]


def test_dependent_view_survives_a_reload(warehouse, scratch_schema):
    """The regression this issue was about.

    Before the fix, the second replace_table raised DependentObjectsStillExist
    because a view depended on the table.
    """
    warehouse.replace_table(_facts([1, 2, 3]), scratch_schema, "fct_orders")
    warehouse.execute(
        f'CREATE VIEW "{scratch_schema}"."stg_orders" AS '
        f'SELECT order_sk, net_revenue FROM "{scratch_schema}"."fct_orders"'
    )

    # Must not raise.
    warehouse.replace_table(_facts([7, 8]), scratch_schema, "fct_orders")

    through_view = warehouse.query(f'SELECT order_sk FROM "{scratch_schema}"."stg_orders"')
    assert sorted(through_view["order_sk"]) == [7, 8], "view must see the new data"


def test_repeated_reloads_with_a_view_stay_stable(warehouse, scratch_schema):
    """Simulates the daily schedule: load, dbt, load, dbt, ..."""
    warehouse.replace_table(_facts([1]), scratch_schema, "fct_orders")
    warehouse.execute(
        f'CREATE VIEW "{scratch_schema}"."stg_orders" AS '
        f'SELECT * FROM "{scratch_schema}"."fct_orders"'
    )

    for day in range(2, 6):
        warehouse.replace_table(_facts(list(range(1, day + 1))), scratch_schema, "fct_orders")

    result = warehouse.query(f'SELECT order_sk FROM "{scratch_schema}"."stg_orders"')
    assert sorted(result["order_sk"]) == [1, 2, 3, 4, 5]


def test_table_is_preserved_when_shape_is_unchanged(warehouse, scratch_schema):
    """An index must survive a reload, which proves TRUNCATE rather than DROP."""
    warehouse.replace_table(_facts([1, 2]), scratch_schema, "fct_orders")
    warehouse.execute(
        f'CREATE INDEX fct_orders_sk_idx ON "{scratch_schema}"."fct_orders" (order_sk)'
    )

    warehouse.replace_table(_facts([3, 4]), scratch_schema, "fct_orders")

    indexes = warehouse.query(
        "SELECT indexname FROM pg_indexes WHERE schemaname = %s AND tablename = %s",
        (scratch_schema, "fct_orders"),
    )
    assert "fct_orders_sk_idx" in set(indexes["indexname"])


def test_table_is_recreated_when_columns_change(warehouse, scratch_schema):
    """A genuine schema change still rebuilds the table."""
    warehouse.replace_table(_facts([1, 2]), scratch_schema, "fct_orders")

    widened = _facts([1, 2]).assign(channel=["web", "ios"])
    warehouse.replace_table(widened, scratch_schema, "fct_orders")

    assert warehouse.column_names(scratch_schema, "fct_orders") == [
        "order_sk", "net_revenue", "channel",
    ]
    result = warehouse.query(f'SELECT channel FROM "{scratch_schema}"."fct_orders"')
    assert sorted(result["channel"]) == ["ios", "web"]
