"""Type 2 dimension tests (issue #4).

The planning step is pure, so most of this needs no warehouse. The cases that
matter are the ones that quietly corrupt history rather than raising:
reprocessing creating a duplicate version, an out-of-order backfill reopening
closed history, and a Type 1 correction manufacturing a change that never
happened in the business.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src import scd2
from src.config import WarehouseConfig
from src.warehouse import PostgresWarehouse


def customers(tier="bronze", country="US", opt_in=True, ids=("C1", "C2")) -> pd.DataFrame:
    n = len(ids)
    return pd.DataFrame(
        {
            "customer_id": list(ids),
            "email": [f"{c.lower()}@example.com" for c in ids],
            "full_name": [f"Name {c}" for c in ids],
            "country": [country] * n,
            "signup_date": pd.to_datetime(["2023-01-01"] * n),
            "marketing_opt_in": [opt_in] * n,
            "lifetime_value_tier": [tier] * n,
        }
    )


def open_versions_from(plan: scd2.Scd2Plan) -> pd.DataFrame:
    """The shape ``plan`` expects back from the warehouse."""
    return plan.new_versions[
        ["customer_id", "customer_version_sk", "attribute_hash", "version", "valid_from"]
    ].copy()


# --------------------------------------------------------------------------
# First load
# --------------------------------------------------------------------------

def test_first_load_opens_version_one_for_everyone():
    result = scd2.plan(customers(), pd.DataFrame(), "2024-09-01")

    assert len(result.new_versions) == 2
    assert result.new_versions["version"].tolist() == [1, 1]
    assert result.new_versions["is_current"].all()
    assert result.new_versions["valid_to"].isna().all()
    assert result.new_versions["valid_from"].unique().tolist() == ["2024-09-01"]
    assert not result.close_keys


def test_durable_key_is_shared_by_all_versions_of_a_customer():
    first = scd2.plan(customers(tier="bronze"), pd.DataFrame(), "2024-09-01")
    second = scd2.plan(
        customers(tier="gold"), open_versions_from(first), "2024-09-02"
    )

    durable_first = first.new_versions.set_index("customer_id")["customer_sk"]
    durable_second = second.new_versions.set_index("customer_id")["customer_sk"]

    assert (durable_first.loc[durable_second.index] == durable_second).all()


def test_version_key_differs_between_versions():
    first = scd2.plan(customers(tier="bronze"), pd.DataFrame(), "2024-09-01")
    second = scd2.plan(
        customers(tier="gold"), open_versions_from(first), "2024-09-02"
    )

    assert set(first.new_versions["customer_version_sk"]).isdisjoint(
        set(second.new_versions["customer_version_sk"])
    )


# --------------------------------------------------------------------------
# Change detection
# --------------------------------------------------------------------------

def test_tracked_attribute_change_opens_a_new_version_and_closes_the_old():
    first = scd2.plan(customers(tier="bronze"), pd.DataFrame(), "2024-09-01")
    second = scd2.plan(customers(tier="gold"), open_versions_from(first), "2024-09-05")

    assert len(second.new_versions) == 2
    assert second.new_versions["version"].tolist() == [2, 2]
    assert len(second.close_keys) == 2
    assert set(second.close_keys) == set(first.new_versions["customer_version_sk"])


def test_unchanged_snapshot_does_nothing():
    first = scd2.plan(customers(), pd.DataFrame(), "2024-09-01")
    second = scd2.plan(customers(), open_versions_from(first), "2024-09-02")

    assert second.new_versions.empty
    assert not second.close_keys
    assert second.unchanged == 2


@pytest.mark.parametrize(
    "kwargs", [{"tier": "gold"}, {"country": "CA"}, {"opt_in": False}]
)
def test_every_tracked_attribute_triggers_a_version(kwargs):
    first = scd2.plan(customers(), pd.DataFrame(), "2024-09-01")
    second = scd2.plan(customers(**kwargs), open_versions_from(first), "2024-09-02")

    assert len(second.new_versions) == 2, f"{kwargs} should have opened a version"


def test_untracked_attribute_does_not_trigger_a_version():
    """A corrected email is not a historical fact."""
    first = scd2.plan(customers(), pd.DataFrame(), "2024-09-01")

    corrected = customers()
    corrected["email"] = ["fixed@example.com", "also-fixed@example.com"]
    second = scd2.plan(corrected, open_versions_from(first), "2024-09-02")

    assert second.new_versions.empty, "an email fix must not version the row"
    assert len(second.overwrites) == 2, "it should be applied in place instead"


def test_new_customer_joins_at_version_one_alongside_existing_ones():
    first = scd2.plan(customers(ids=("C1",)), pd.DataFrame(), "2024-09-01")
    second = scd2.plan(
        customers(ids=("C1", "C2")), open_versions_from(first), "2024-09-02"
    )

    assert second.new_versions["customer_id"].tolist() == ["C2"]
    assert second.new_versions["version"].tolist() == [1]
    assert not second.close_keys


# --------------------------------------------------------------------------
# Idempotency and ordering
# --------------------------------------------------------------------------

def test_reprocessing_the_same_date_creates_no_duplicate_version():
    first = scd2.plan(customers(tier="gold"), pd.DataFrame(), "2024-09-01")
    again = scd2.plan(customers(tier="gold"), open_versions_from(first), "2024-09-01")

    assert again.new_versions.empty
    assert not again.close_keys


def test_an_older_snapshot_cannot_reopen_closed_history():
    """Backfilling an old date must not rewrite what later dates established."""
    first = scd2.plan(customers(tier="bronze"), pd.DataFrame(), "2024-09-10")
    stale = scd2.plan(
        customers(tier="silver"), open_versions_from(first), "2024-09-01"
    )

    assert stale.new_versions.empty
    assert not stale.close_keys
    assert stale.skipped_stale == 2


def test_duplicate_rows_in_the_snapshot_yield_one_version():
    """The source sends some customers twice; that is not two versions."""
    doubled = pd.concat([customers(), customers()], ignore_index=True)

    result = scd2.plan(doubled, pd.DataFrame(), "2024-09-01")

    assert len(result.new_versions) == 2


def test_attribute_hash_is_order_independent_but_value_sensitive():
    a = scd2.attribute_hash(customers(tier="gold"))
    b = scd2.attribute_hash(customers(tier="gold"))
    c = scd2.attribute_hash(customers(tier="silver"))

    assert a.tolist() == b.tolist()
    assert a.tolist() != c.tolist()


# --------------------------------------------------------------------------
# Against a real warehouse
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
    name = "test_scd2"
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')
    warehouse.ensure_schema(name)
    yield name
    warehouse.execute(f'DROP SCHEMA IF EXISTS "{name}" CASCADE')


@pytest.mark.integration
def test_history_accumulates_in_the_warehouse(warehouse, schema):
    scd2.load(warehouse, customers(tier="bronze"), schema, "dim_customers", "2024-09-01")
    scd2.load(warehouse, customers(tier="silver"), schema, "dim_customers", "2024-09-05")
    scd2.load(warehouse, customers(tier="gold"), schema, "dim_customers", "2024-09-09")

    rows = warehouse.query(
        f'SELECT customer_id, version, lifetime_value_tier, valid_from, valid_to, is_current '
        f'FROM "{schema}"."dim_customers" WHERE customer_id = %s ORDER BY version',
        ("C1",),
    )

    assert rows["version"].tolist() == [1, 2, 3]
    assert rows["lifetime_value_tier"].tolist() == ["bronze", "silver", "gold"]
    # The closed versions carry the date their successor opened; the open one
    # has SQL NULL, which pandas surfaces as NaN.
    assert rows["valid_to"].tolist()[:2] == ["2024-09-05", "2024-09-09"]
    assert pd.isna(rows["valid_to"].iloc[2])
    assert rows["is_current"].tolist() == [False, False, True]


@pytest.mark.integration
def test_exactly_one_open_version_per_customer(warehouse, schema):
    for day, tier in [("2024-09-01", "bronze"), ("2024-09-04", "silver"), ("2024-09-07", "gold")]:
        scd2.load(warehouse, customers(tier=tier), schema, "dim_customers", day)

    offenders = warehouse.query(
        f'SELECT customer_id, count(*) AS n FROM "{schema}"."dim_customers" '
        f"WHERE is_current GROUP BY customer_id HAVING count(*) <> 1"
    )
    assert offenders.empty


@pytest.mark.integration
def test_validity_ranges_are_contiguous_and_non_overlapping(warehouse, schema):
    for day, tier in [("2024-09-01", "bronze"), ("2024-09-04", "silver"), ("2024-09-07", "gold")]:
        scd2.load(warehouse, customers(tier=tier), schema, "dim_customers", day)

    rows = warehouse.query(
        f'SELECT valid_from, valid_to FROM "{schema}"."dim_customers" '
        f"WHERE customer_id = %s ORDER BY version",
        ("C1",),
    )

    for i in range(len(rows) - 1):
        assert rows["valid_to"][i] == rows["valid_from"][i + 1], (
            "a gap or overlap between versions makes point-in-time joins wrong"
        )


@pytest.mark.integration
def test_reloading_the_same_day_is_a_warehouse_noop(warehouse, schema):
    scd2.load(warehouse, customers(tier="gold"), schema, "dim_customers", "2024-09-01")
    before = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."dim_customers"')["n"][0]

    for _ in range(3):
        scd2.load(warehouse, customers(tier="gold"), schema, "dim_customers", "2024-09-01")

    after = warehouse.query(f'SELECT count(*) AS n FROM "{schema}"."dim_customers"')["n"][0]
    assert after == before


@pytest.mark.integration
def test_point_in_time_lookup_returns_the_tier_of_the_day(warehouse, schema):
    """The question the whole dimension exists to answer."""
    scd2.load(warehouse, customers(tier="bronze"), schema, "dim_customers", "2024-09-01")
    scd2.load(warehouse, customers(tier="gold"), schema, "dim_customers", "2024-09-10")

    as_of = warehouse.query(
        f'''SELECT lifetime_value_tier FROM "{schema}"."dim_customers"
            WHERE customer_id = %s
              AND valid_from <= %s
              AND (valid_to IS NULL OR valid_to > %s)''',
        ("C1", "2024-09-05", "2024-09-05"),
    )

    assert as_of["lifetime_value_tier"].tolist() == ["bronze"], (
        "an order placed on the 5th must see the tier held on the 5th"
    )


@pytest.mark.integration
def test_type_one_correction_applies_to_every_version(warehouse, schema):
    scd2.load(warehouse, customers(tier="bronze"), schema, "dim_customers", "2024-09-01")
    scd2.load(warehouse, customers(tier="gold"), schema, "dim_customers", "2024-09-05")

    corrected = customers(tier="gold")
    corrected["email"] = ["corrected@example.com", "other@example.com"]
    scd2.load(warehouse, corrected, schema, "dim_customers", "2024-09-06")

    emails = warehouse.query(
        f'SELECT DISTINCT email FROM "{schema}"."dim_customers" WHERE customer_id = %s',
        ("C1",),
    )
    assert emails["email"].tolist() == ["corrected@example.com"], (
        "a correction must reach historical versions too"
    )


# --------------------------------------------------------------------------
# Surrogate-key precision
# --------------------------------------------------------------------------

def test_version_keys_survive_a_join_that_finds_no_match():
    """Regression: 19-digit keys must not pass through float64.

    A left join that misses promotes the key column to float64, which holds
    only 53 bits exactly. The key came back a few dozen off, so the UPDATE
    that closes the previous version matched nothing, and every subsequent day
    opened another version while the first stayed open.
    """
    first = scd2.plan(customers(ids=("C1",)), pd.DataFrame(), "2024-09-01")
    existing = open_versions_from(first)
    original = int(existing["customer_version_sk"].iloc[0])

    # C2 is new, so its join finds no match and introduces NA into the column.
    second = scd2.plan(
        customers(tier="gold", ids=("C1", "C2")), existing, "2024-09-02"
    )

    assert second.close_keys == [original], (
        f"close key {second.close_keys} does not match stored key {original}"
    )


def test_keys_are_large_enough_to_expose_the_precision_problem():
    """Guards the guard: if keys were small, the test above would pass for
    the wrong reason."""
    result = scd2.plan(customers(), pd.DataFrame(), "2024-09-01")
    keys = result.new_versions["customer_version_sk"].tolist()

    assert all(k > 2**53 for k in keys), (
        "keys below 2**53 round-trip through float64, so the regression test "
        "above would not actually test anything"
    )


def test_written_dtypes_do_not_depend_on_pandas_inference():
    """The warehouse schema must be a property of this module.

    Mapping over a text column yields int64 under pandas 3's StringDtype and
    object under pandas 2's. Inferred object becomes a TEXT column, so the
    same code produced a BIGINT customer_sk on one machine and TEXT on
    another, and the join against it failed with
    "operator does not exist: text = bigint".
    """
    result = scd2.plan(customers(), pd.DataFrame(), "2024-09-01")
    shaped = scd2._shape(result.new_versions)

    assert shaped["customer_sk"].dtype == "int64"
    assert shaped["customer_version_sk"].dtype == "int64"
    assert shaped["version"].dtype == "int64"
    assert str(shaped["is_current"].dtype) == "boolean"
    assert str(shaped["valid_from"].dtype) in {"string", "object"}


def test_shape_survives_object_dtype_input():
    """What pandas 2 hands over: plain object columns throughout."""
    result = scd2.plan(customers(), pd.DataFrame(), "2024-09-01")
    degraded = result.new_versions.astype(object)

    shaped = scd2._shape(degraded)

    assert shaped["customer_sk"].dtype == "int64"
    assert shaped["customer_version_sk"].dtype == "int64"
