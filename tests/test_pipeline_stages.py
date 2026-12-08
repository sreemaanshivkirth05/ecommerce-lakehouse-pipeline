"""Stage-level tests: Bronze lineage, Silver contracts, Gold grain and totals."""

from __future__ import annotations

import pandas as pd
import pytest

from src import bronze, gold, silver
from src.config import BRONZE, GOLD, SILVER, SOURCE_DATASETS, layer_key, raw_key
from src.quality.checks import DataQualityError


@pytest.fixture()
def landed(lake, frames):
    """Raw zone populated with the six small feeds."""
    for dataset, frame in frames.items():
        lake.write_parquet(frame, raw_key(dataset, "2024-09-17"))
    return lake


# --------------------------------------------------------------------------
# Bronze
# --------------------------------------------------------------------------

def test_bronze_preserves_every_row(landed, frames):
    result = bronze.run(landed, "2024-09-17")

    for dataset in SOURCE_DATASETS:
        assert len(result[dataset]) == len(frames[dataset]), dataset


def test_bronze_adds_lineage_without_touching_source_columns(landed, frames):
    result = bronze.run(landed, "2024-09-17")
    customers = result["customers"]

    for column in bronze.LINEAGE_COLUMNS:
        assert column in customers.columns

    original = set(frames["customers"].columns)
    assert original <= set(customers.columns)
    assert customers["_source_dataset"].unique().tolist() == ["customers"]
    assert customers["_ingest_date"].unique().tolist() == ["2024-09-17"]


def test_bronze_fails_loudly_on_missing_raw_file(lake):
    with pytest.raises(FileNotFoundError, match="no raw file"):
        bronze.ingest_dataset(lake, "customers", "2099-01-01")


def test_bronze_writes_to_the_expected_key(landed):
    bronze.run(landed, "2024-09-17")
    assert landed.exists(layer_key(BRONZE, "orders", "2024-09-17"))


# --------------------------------------------------------------------------
# Silver
# --------------------------------------------------------------------------

@pytest.fixture()
def silver_result(landed):
    bronze_frames = bronze.run(landed, "2024-09-17")
    return landed, silver.run(landed, bronze_frames, "2024-09-17", enforce=False)


def test_silver_removes_duplicate_primary_keys(silver_result):
    _, (frames, _) = silver_result

    for dataset, frame in frames.items():
        from src.quality.contracts import get_contract

        keys = list(get_contract(dataset).primary_key)
        assert not frame.duplicated(subset=keys).any(), dataset


def test_silver_leaves_no_orphans_in_children(silver_result):
    _, (frames, _) = silver_result

    valid_orders = set(frames["orders"]["order_id"])
    assert set(frames["order_items"]["order_id"]) <= valid_orders
    assert set(frames["payments"]["order_id"]) <= valid_orders

    valid_customers = set(frames["customers"]["customer_id"])
    assert set(frames["orders"]["customer_id"]) <= valid_customers


def test_silver_output_reconciles_on_revenue(silver_result):
    _, (frames, _) = silver_result
    items = frames["order_items"]

    expected = items["quantity"].astype("float64") * items["unit_price"]
    assert ((items["line_total"] - expected).abs() <= 0.01).all()


def test_silver_writes_quarantine_alongside_clean(silver_result):
    storage, (frames, _) = silver_result

    assert storage.exists(layer_key(SILVER, "customers", "2024-09-17"))
    quarantined = storage.list_keys("quarantine/")
    assert quarantined, "the generator emits dirty rows, so quarantine must be written"


def test_silver_casts_types_per_contract(silver_result):
    _, (frames, _) = silver_result

    assert pd.api.types.is_numeric_dtype(frames["products"]["list_price"])
    assert pd.api.types.is_datetime64_any_dtype(frames["orders"]["ordered_at"])
    assert pd.api.types.is_numeric_dtype(frames["order_items"]["quantity"])


def test_quarantine_rate_stays_under_threshold(silver_result):
    _, (_, reports) = silver_result

    rates = [
        r for report in reports for r in report.results if r.check == "quarantine_rate"
    ]
    assert rates, "every dataset should report a quarantine rate"
    assert all(r.passed for r in rates), [r.detail for r in rates if not r.passed]


def test_gate_fails_when_too_much_is_quarantined(landed, monkeypatch):
    """The gate must actually be capable of failing."""
    monkeypatch.setattr(silver, "MAX_QUARANTINE_RATE", 0.0001)

    bronze_frames = bronze.run(landed, "2024-09-17")
    with pytest.raises(DataQualityError, match="blocking quality failure"):
        silver.run(landed, bronze_frames, "2024-09-17", enforce=True)


def test_gate_passes_at_the_default_threshold(landed):
    bronze_frames = bronze.run(landed, "2024-09-17")
    frames, _ = silver.run(landed, bronze_frames, "2024-09-17", enforce=True)
    assert frames


# --------------------------------------------------------------------------
# Gold
# --------------------------------------------------------------------------

@pytest.fixture()
def gold_models(silver_result):
    storage, (frames, _) = silver_result
    return storage, frames, gold.run(storage, frames, "2024-09-17")


def test_gold_builds_every_declared_model(gold_models):
    _, _, models = gold_models
    assert set(models) == set(gold.GOLD_MODELS)


def test_gold_dimensions_are_one_row_per_entity(gold_models):
    _, silver_frames, models = gold_models

    assert len(models["dim_customers"]) == len(silver_frames["customers"])
    assert len(models["dim_products"]) == len(silver_frames["products"])
    assert not models["dim_customers"]["customer_sk"].duplicated().any()
    assert not models["dim_products"]["product_sk"].duplicated().any()


def test_dimensions_carry_no_fact_measures(gold_models):
    """A dimension built from one partition cannot hold a lifetime measure."""
    _, _, models = gold_models

    forbidden = {"lifetime_order_count", "has_ordered", "units_sold", "times_ordered"}
    assert not forbidden & set(models["dim_customers"].columns)
    assert not forbidden & set(models["dim_products"].columns)


def test_facts_carry_the_partition_column(gold_models):
    from src.config import PARTITION_COLUMN

    _, _, models = gold_models
    for name in ("fct_orders", "fct_order_items"):
        assert PARTITION_COLUMN in models[name].columns
        assert models[name][PARTITION_COLUMN].unique().tolist() == ["2024-09-17"]


def test_surrogate_keys_are_stable_across_frames():
    """The same natural key must hash to the same surrogate key anywhere."""
    import pandas as pd

    from src.gold import _surrogate_key

    a = _surrogate_key(pd.Series(["O1", "O2", "O3"]), "order")
    b = _surrogate_key(pd.Series(["O3", "O1"]), "order")

    assert a.iloc[0] == b.iloc[1]
    assert a.iloc[2] == b.iloc[0]


def test_gold_fact_grain_is_preserved(gold_models):
    _, silver_frames, models = gold_models

    assert len(models["fct_orders"]) == len(silver_frames["orders"])
    assert not models["fct_orders"]["order_sk"].duplicated().any()
    assert not models["fct_order_items"]["order_item_sk"].duplicated().any()


def test_gold_order_totals_match_their_line_items(gold_models):
    _, _, models = gold_models

    line_sums = (
        models["fct_order_items"].groupby("order_id")["line_total"].sum().round(2)
    )
    order_totals = models["fct_orders"].set_index("order_id")["gross_item_revenue"]
    aligned = order_totals.loc[line_sums.index].round(2)

    assert ((aligned - line_sums).abs() <= 0.01).all()


def test_gold_net_revenue_is_never_negative(gold_models):
    _, _, models = gold_models
    assert (models["fct_orders"]["net_revenue"] >= 0).all()


def test_gold_date_dimension_is_dense_and_independent_of_the_facts(gold_models):
    """dim_date spans its configured range, not whatever facts have landed."""
    from src.config import CALENDAR

    _, _, models = gold_models
    dim_date = models["dim_date"]

    span = (dim_date["date_day"].max() - dim_date["date_day"].min()).days + 1
    assert len(dim_date) == span, "dim_date must have no gaps"
    assert not dim_date["date_sk"].duplicated().any()
    assert str(dim_date["date_day"].min().date()) == CALENDAR.start
    assert str(dim_date["date_day"].max().date()) == CALENDAR.end


def test_gold_surrogate_keys_resolve(gold_models):
    _, _, models = gold_models

    customer_sks = set(models["dim_customers"]["customer_sk"])
    assert set(models["fct_orders"]["customer_sk"].dropna()) <= customer_sks

    product_sks = set(models["dim_products"]["product_sk"])
    assert set(models["fct_order_items"]["product_sk"].dropna()) <= product_sks


def test_gold_recognised_revenue_subset_of_total(gold_models):
    _, _, models = gold_models
    orders = models["fct_orders"]

    recognised = orders.loc[orders["is_revenue_recognised"], "net_revenue"].sum()
    assert recognised <= orders["net_revenue"].sum() + 0.01


def test_gold_writes_models_to_storage(gold_models):
    storage, _, _ = gold_models
    for name in gold.GOLD_MODELS:
        assert storage.exists(layer_key(GOLD, name, "2024-09-17"))


def test_gold_requires_its_silver_inputs(lake):
    with pytest.raises(KeyError, match="gold needs silver datasets"):
        gold.run(lake, {"customers": pd.DataFrame()}, "2024-09-17")
