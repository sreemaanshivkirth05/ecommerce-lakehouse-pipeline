"""Idempotency and backfill guarantees (issue #3).

The properties under test are the ones that make a partitioned batch pipeline
trustworthy, and none of them held before:

1. a date always generates the same data,
2. different dates generate different data,
3. reprocessing a date replaces exactly that date,
4. processing dates forward accumulates them,
5. a backfill produces the same warehouse as running the days one at a time.

Properties 1-4 run anywhere. Property 5 needs a warehouse and skips without
one.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src import bronze, gold, silver
from src.config import PARTITION_COLUMN, GeneratorConfig, WarehouseConfig
from src.generate_source_data import build_all, land
from src.load_warehouse import load_models
from src.warehouse import PostgresWarehouse

DAY_ONE = "2024-09-17"
DAY_TWO = "2024-09-18"


@pytest.fixture()
def cfg() -> GeneratorConfig:
    return GeneratorConfig(customer_pool=400, products=100, orders_per_day=250, seed=11)


# --------------------------------------------------------------------------
# Determinism of the source slices
# --------------------------------------------------------------------------

def test_a_date_always_generates_the_same_rows(cfg):
    first = build_all(DAY_ONE, cfg)
    second = build_all(DAY_ONE, cfg)

    for dataset in first:
        pd.testing.assert_frame_equal(
            first[dataset], second[dataset], check_dtype=True,
            obj=f"{dataset} differed between two generations of the same date",
        )


def test_different_dates_generate_different_rows(cfg):
    one = build_all(DAY_ONE, cfg)["orders"]
    two = build_all(DAY_TWO, cfg)["orders"]

    assert len(one) == len(two), "volume should be comparable"
    assert set(one["order_id"]).isdisjoint(set(two["order_id"])), (
        "order ids must not collide across partitions"
    )


def test_orders_fall_on_their_own_partition_date(cfg):
    orders = build_all(DAY_ONE, cfg)["orders"]
    days = pd.to_datetime(orders["ordered_at"]).dt.date.unique()

    assert len(days) == 1
    assert str(days[0]) == DAY_ONE


def test_customer_snapshot_grows_over_time(cfg):
    early = build_all("2023-06-01", cfg)["customers"]
    later = build_all("2025-06-01", cfg)["customers"]

    assert len(later) > len(early), "later snapshots should include more signups"
    assert set(early["customer_id"]) <= set(later["customer_id"]), (
        "a customer present earlier must still be present later"
    )


def test_customer_tiers_change_over_time(cfg):
    """There must be real history for the Type 2 dimension to capture."""
    early = build_all("2023-06-01", cfg)["customers"].drop_duplicates("customer_id")
    later = build_all("2025-06-01", cfg)["customers"].drop_duplicates("customer_id")

    merged = early.merge(
        later, on="customer_id", suffixes=("_early", "_late")
    )
    changed = merged["lifetime_value_tier_early"] != merged["lifetime_value_tier_late"]

    assert changed.any(), "no customer changed tier; SCD2 would have nothing to track"


# --------------------------------------------------------------------------
# Lake-level partition isolation
# --------------------------------------------------------------------------

def _process(storage, day: str, cfg: GeneratorConfig) -> dict:
    land(storage, day, cfg)
    bronze_frames = bronze.run(storage, day)
    silver_frames, _ = silver.run(storage, bronze_frames, day, enforce=False)
    return gold.run(storage, silver_frames, day)


def test_reprocessing_a_day_reproduces_identical_gold(lake, cfg):
    first = _process(lake, DAY_ONE, cfg)["fct_orders"]
    second = _process(lake, DAY_ONE, cfg)["fct_orders"]

    pd.testing.assert_frame_equal(
        first.sort_values("order_sk").reset_index(drop=True),
        second.sort_values("order_sk").reset_index(drop=True),
    )


def test_each_gold_partition_is_tagged_with_its_own_date(lake, cfg):
    one = _process(lake, DAY_ONE, cfg)["fct_orders"]
    two = _process(lake, DAY_TWO, cfg)["fct_orders"]

    assert one[PARTITION_COLUMN].unique().tolist() == [DAY_ONE]
    assert two[PARTITION_COLUMN].unique().tolist() == [DAY_TWO]


def test_surrogate_keys_do_not_collide_across_partitions(lake, cfg):
    one = _process(lake, DAY_ONE, cfg)["fct_orders"]
    two = _process(lake, DAY_TWO, cfg)["fct_orders"]

    assert set(one["order_sk"]).isdisjoint(set(two["order_sk"]))


def test_a_customer_keeps_one_surrogate_key_across_partitions(lake, cfg):
    """Hashed keys must be stable, or facts would point at the wrong customer."""
    one = _process(lake, DAY_ONE, cfg)
    two = _process(lake, DAY_TWO, cfg)

    merged = one["dim_customers"][["customer_id", "customer_sk"]].merge(
        two["dim_customers"][["customer_id", "customer_sk"]],
        on="customer_id",
        suffixes=("_one", "_two"),
    )
    assert (merged["customer_sk_one"] == merged["customer_sk_two"]).all()


# --------------------------------------------------------------------------
# Warehouse-level merge behaviour
# --------------------------------------------------------------------------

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
def schema(warehouse):
    name = "test_incremental"
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')
    warehouse.ensure_schema(name)
    yield name
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')


pytestmark_integration = pytest.mark.integration


@pytest.mark.integration
def test_partitions_accumulate_in_the_warehouse(warehouse, schema, lake, cfg):
    for day in (DAY_ONE, DAY_TWO):
        load_models(warehouse, _process(lake, day, cfg), day, schema=schema)

    result = warehouse.query(
        f'SELECT "{PARTITION_COLUMN}" AS p, count(*) AS n '
        f'FROM "{schema}"."fct_orders" GROUP BY 1 ORDER BY 1'
    )

    assert result["p"].tolist() == [DAY_ONE, DAY_TWO]
    assert all(n > 0 for n in result["n"])


@pytest.mark.integration
def test_reprocessing_a_day_does_not_duplicate_it(warehouse, schema, lake, cfg):
    """The guarantee that was absent before: rerunning is safe."""
    load_models(warehouse, _process(lake, DAY_ONE, cfg), DAY_ONE, schema=schema)
    before = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."fct_orders"')["n"][0]

    for _ in range(3):
        load_models(warehouse, _process(lake, DAY_ONE, cfg), DAY_ONE, schema=schema)

    after = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."fct_orders"')["n"][0]
    assert after == before, "reprocessing must replace the partition, not append to it"


@pytest.mark.integration
def test_reprocessing_one_day_leaves_other_partitions_untouched(
    warehouse, schema, lake, cfg
):
    load_models(warehouse, _process(lake, DAY_ONE, cfg), DAY_ONE, schema=schema)
    load_models(warehouse, _process(lake, DAY_TWO, cfg), DAY_TWO, schema=schema)

    day_two_before = warehouse.query(
        f'SELECT order_sk FROM "{schema}"."fct_orders" '
        f'WHERE "{PARTITION_COLUMN}" = %s ORDER BY order_sk',
        (DAY_TWO,),
    )

    load_models(warehouse, _process(lake, DAY_ONE, cfg), DAY_ONE, schema=schema)

    day_two_after = warehouse.query(
        f'SELECT order_sk FROM "{schema}"."fct_orders" '
        f'WHERE "{PARTITION_COLUMN}" = %s ORDER BY order_sk',
        (DAY_TWO,),
    )

    pd.testing.assert_frame_equal(day_two_before, day_two_after)


@pytest.mark.integration
def test_backfill_matches_running_days_forward(warehouse, schema, lake, cfg):
    """Order of processing must not change the result.

    A backfill that produced a different warehouse from running the same days
    one at a time would make every historical number suspect.
    """
    days = [DAY_ONE, DAY_TWO, "2024-09-19"]

    for day in days:
        load_models(warehouse, _process(lake, day, cfg), day, schema=schema)
    forward = warehouse.query(
        f'SELECT "{PARTITION_COLUMN}" AS p, count(*) AS n, '
        f'sum(net_revenue) AS revenue FROM "{schema}"."fct_orders" GROUP BY 1 ORDER BY 1'
    )

    warehouse.execute(f'TRUNCATE TABLE "{schema}"."fct_orders"')
    for day in reversed(days):
        load_models(warehouse, _process(lake, day, cfg), day, schema=schema)
    backwards = warehouse.query(
        f'SELECT "{PARTITION_COLUMN}" AS p, count(*) AS n, '
        f'sum(net_revenue) AS revenue FROM "{schema}"."fct_orders" GROUP BY 1 ORDER BY 1'
    )

    pd.testing.assert_frame_equal(forward, backwards)


@pytest.mark.integration
def test_dimensions_accumulate_without_duplicating(warehouse, schema, lake, cfg):
    """Upsert, not append: two runs must not double the rows."""
    load_models(warehouse, _process(lake, DAY_ONE, cfg), DAY_ONE, schema=schema)
    first = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."dim_products"')["n"][0]

    load_models(warehouse, _process(lake, DAY_TWO, cfg), DAY_TWO, schema=schema)
    second = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."dim_products"')["n"][0]

    assert first == second == cfg.products

    duplicates = warehouse.query(
        f'SELECT product_id FROM "{schema}"."dim_products" '
        f"GROUP BY product_id HAVING count(*) > 1"
    )
    assert duplicates.empty


@pytest.mark.integration
def test_dimension_never_shrinks_when_an_old_date_is_reprocessed(
    warehouse, schema, lake, cfg
):
    """Reprocessing an old date must not shrink the dimension.

    Replacing the dimension wholesale installed that date's smaller snapshot
    and orphaned every fact partition loaded since.
    """
    load_models(warehouse, _process(lake, "2024-09-17", cfg), "2024-09-17", schema=schema)
    current = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."dim_customers"')["n"][0]

    old_day = "2023-06-01"
    load_models(warehouse, _process(lake, old_day, cfg), old_day, schema=schema)

    after = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."dim_customers"')["n"][0]
    assert after >= current, "the dimension must not lose members"


@pytest.mark.integration
def test_old_partition_does_not_roll_back_attributes(warehouse, schema, lake, cfg):
    """The watermark guard: an old snapshot must not overwrite newer values."""
    load_models(warehouse, _process(lake, "2025-06-01", cfg), "2025-06-01", schema=schema)
    before = warehouse.query(
        f'SELECT customer_id, lifetime_value_tier FROM "{schema}"."dim_customers" '
        f"ORDER BY customer_id"
    )

    load_models(warehouse, _process(lake, "2023-06-01", cfg), "2023-06-01", schema=schema)
    after = warehouse.query(
        f'SELECT customer_id, lifetime_value_tier FROM "{schema}"."dim_customers" '
        f"WHERE customer_id IN (SELECT customer_id FROM \"{schema}\".\"dim_customers\") "
        f"ORDER BY customer_id"
    )

    merged = before.merge(after, on="customer_id", suffixes=("_before", "_after"))
    assert (
        merged["lifetime_value_tier_before"] == merged["lifetime_value_tier_after"]
    ).all(), "an older snapshot rolled attributes backwards"


@pytest.mark.integration
def test_facts_still_load_when_their_snapshot_is_skipped(warehouse, schema, lake, cfg):
    """Skipping the dimension must not skip the partition."""
    load_models(warehouse, _process(lake, "2024-09-17", cfg), "2024-09-17", schema=schema)

    old_day = "2023-06-01"
    load_models(warehouse, _process(lake, old_day, cfg), old_day, schema=schema)

    rows = warehouse.query(
        f'SELECT count(*) AS n FROM "{schema}"."fct_orders" WHERE "{PARTITION_COLUMN}" = %s',
        (old_day,),
    )
    assert rows["n"][0] > 0


@pytest.mark.integration
def test_every_fact_customer_resolves_in_the_dimension(warehouse, schema, lake, cfg):
    """The referential guarantee dbt also asserts, at the Python layer."""
    for day in ("2024-09-17", "2024-09-18"):
        load_models(warehouse, _process(lake, day, cfg), day, schema=schema)
    load_models(warehouse, _process(lake, "2023-06-01", cfg), "2023-06-01", schema=schema)

    orphans = warehouse.query(
        f'''SELECT count(*) AS n FROM "{schema}"."fct_orders" f
            LEFT JOIN "{schema}"."dim_customers" d ON f.customer_sk = d.customer_sk
            WHERE d.customer_sk IS NULL'''
    )
    assert orphans["n"][0] == 0
