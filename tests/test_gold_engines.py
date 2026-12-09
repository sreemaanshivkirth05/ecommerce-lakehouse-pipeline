"""The two Gold engines must agree (issue #5).

Keeping a second execution engine is only defensible if it is provably
interchangeable with the first. These tests compare the full output of the
pandas and DuckDB engines on identical input — every column, including the
surrogate keys, which are comparable because both derive them through
``src.keys``.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src import bronze, gold, silver
from src.config import GeneratorConfig
from src.generate_source_data import land
from src.keys import duckdb_expression, surrogate_key

duckdb = pytest.importorskip("duckdb")

INGEST_DATE = "2024-09-17"


@pytest.fixture()
def cfg() -> GeneratorConfig:
    return GeneratorConfig(customer_pool=600, products=150, orders_per_day=400, seed=5)


@pytest.fixture()
def silver_frames(lake, cfg):
    land(lake, INGEST_DATE, cfg)
    bronze_frames = bronze.run(lake, INGEST_DATE)
    frames, _ = silver.run(lake, bronze_frames, INGEST_DATE, enforce=False)
    return frames


def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort rows and columns, and align dtypes that differ only in width."""
    out = frame.sort_index(axis=1).copy()
    key = out.columns[0]
    out = out.sort_values(list(out.columns[:2])).reset_index(drop=True)

    for column in out.columns:
        if pd.api.types.is_integer_dtype(out[column]):
            out[column] = out[column].astype("int64")
        elif pd.api.types.is_float_dtype(out[column]):
            out[column] = out[column].round(2)
        elif pd.api.types.is_bool_dtype(out[column]):
            out[column] = out[column].astype("boolean")
        else:
            out[column] = out[column].astype("string")
    assert key is not None
    return out


# --------------------------------------------------------------------------
# Key parity
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "prefix,value",
    [
        ("order", "O20240917000001"),
        ("customer", "C0001171"),
        ("product", "P000042"),
        ("order_item", "OI202409170000001"),
    ],
)
def test_python_and_duckdb_derive_the_same_key(prefix, value):
    conn = duckdb.connect()
    try:
        got = conn.execute(f"SELECT {duckdb_expression(prefix, repr(value))}").fetchone()[0]
    finally:
        conn.close()

    assert got == surrogate_key(prefix, value)


def test_keys_stay_inside_a_signed_bigint():
    keys = [surrogate_key("order", f"O{i:08d}") for i in range(500)]

    assert all(0 < k <= 2**63 - 1 for k in keys)
    assert len(set(keys)) == len(keys), "collision in 500 keys"


def test_gold_and_scd2_agree_on_the_customer_key():
    """The fact and the dimension must land on the same integer.

    gold writes customer_sk onto the facts and scd2 writes it onto the
    dimension. They were separate implementations of the same hash; if they
    ever diverge the join between facts and customers returns nothing, and
    nothing raises.
    """
    from src.gold import _surrogate_key
    from src.scd2 import _durable_key

    ids = pd.Series(["C0000001", "C0001171", "C9999999"], dtype="string")
    from_gold = _surrogate_key(ids, "customer").tolist()
    from_scd2 = [_durable_key(c) for c in ids]

    assert from_gold == from_scd2


# --------------------------------------------------------------------------
# Engine equality
# --------------------------------------------------------------------------

@pytest.fixture()
def both_engines(lake, silver_frames):
    pandas_models = gold.run(lake, silver_frames, INGEST_DATE, engine="pandas")
    duckdb_models = gold.run(lake, silver_frames, INGEST_DATE, engine="duckdb")
    return pandas_models, duckdb_models


def test_both_engines_build_the_same_models(both_engines):
    pandas_models, duckdb_models = both_engines
    assert set(pandas_models) == set(duckdb_models)


@pytest.mark.parametrize("model", ["fct_orders", "fct_order_items"])
def test_fact_row_counts_match(both_engines, model):
    pandas_models, duckdb_models = both_engines
    assert len(pandas_models[model]) == len(duckdb_models[model])


@pytest.mark.parametrize("model", ["fct_orders", "fct_order_items"])
def test_fact_keys_match_exactly(both_engines, model):
    pandas_models, duckdb_models = both_engines
    key = "order_sk" if model == "fct_orders" else "order_item_sk"

    assert set(pandas_models[model][key]) == set(duckdb_models[model][key])


@pytest.mark.parametrize("model", ["fct_orders", "fct_order_items"])
def test_fact_contents_match_column_for_column(both_engines, model):
    pandas_models, duckdb_models = both_engines

    left = _normalise(pandas_models[model])
    right = _normalise(duckdb_models[model])

    assert list(left.columns) == list(right.columns)
    pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-6)


def test_revenue_totals_match(both_engines):
    """The number anyone would actually check first."""
    pandas_models, duckdb_models = both_engines

    assert pandas_models["fct_orders"]["net_revenue"].sum() == pytest.approx(
        duckdb_models["fct_orders"]["net_revenue"].sum(), abs=0.01
    )
    assert pandas_models["fct_order_items"]["line_total"].sum() == pytest.approx(
        duckdb_models["fct_order_items"]["line_total"].sum(), abs=0.01
    )


def test_unknown_engine_is_rejected(lake, silver_frames):
    with pytest.raises(ValueError, match="unknown engine"):
        gold.run(lake, silver_frames, INGEST_DATE, engine="spark")


# --------------------------------------------------------------------------
# The streaming path
# --------------------------------------------------------------------------

def test_streaming_writes_the_same_facts_as_pandas(lake, silver_frames):
    """run_streaming never materialises the facts, so it is checked on disk."""
    from src import gold_duckdb
    from src.config import GOLD, layer_key

    expected = gold.run(lake, silver_frames, INGEST_DATE, engine="pandas")
    counts = gold_duckdb.run_streaming(lake, silver_frames, INGEST_DATE)

    for model in ("fct_orders", "fct_order_items"):
        assert counts[model] == len(expected[model])

        written = lake.read_parquet(layer_key(GOLD, model, INGEST_DATE))
        assert len(written) == len(expected[model])
        assert set(written.columns) == set(expected[model].columns)

        key = "order_sk" if model == "fct_orders" else "order_item_sk"
        assert set(written[key]) == set(expected[model][key])


def test_streaming_revenue_matches_pandas(lake, silver_frames):
    from src import gold_duckdb
    from src.config import GOLD, layer_key

    expected = gold.run(lake, silver_frames, INGEST_DATE, engine="pandas")
    gold_duckdb.run_streaming(lake, silver_frames, INGEST_DATE)
    written = lake.read_parquet(layer_key(GOLD, "fct_orders", INGEST_DATE))

    assert written["net_revenue"].sum() == pytest.approx(
        expected["fct_orders"]["net_revenue"].sum(), abs=0.01
    )


def test_streaming_returns_counts_not_frames(lake, silver_frames):
    """Returning frames would undo the point of streaming."""
    from src import gold_duckdb

    counts = gold_duckdb.run_streaming(lake, silver_frames, INGEST_DATE)

    assert all(isinstance(v, int) for v in counts.values())
