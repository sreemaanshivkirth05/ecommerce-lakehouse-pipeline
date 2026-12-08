"""Gold layer: the conformed star schema.

Gold turns the validated Silver feeds into dimensions and facts with surrogate
keys and stable grain:

===================  ==========  ==================================================
model                kind        grain
===================  ==========  ==================================================
dim_date             calendar    one row per day of the configured span
dim_customers        snapshot    one row per customer, as of the ingest date
dim_products         snapshot    one row per product, as of the ingest date
fct_orders           partition   one row per order placed on the ingest date
fct_order_items      partition   one row per order line on the ingest date
===================  ==========  ==================================================

Facts carry an ``ingest_date`` column and are merged into the warehouse one
partition at a time, so reprocessing a day replaces exactly that day.
Dimensions are snapshots and are replaced wholesale.

Two things deliberately do *not* live here:

*Fact-derived rollups on dimensions.* An earlier version put
``lifetime_order_count`` on ``dim_customers`` and ``units_sold`` on
``dim_products``. Once the pipeline processes one day at a time, those values
would be computed from a single day's orders and would be wrong. They belong
in marts built over the accumulated facts, which is where dbt computes them.

*Aggregation and business definitions.* What counts as recognised revenue or a
churned customer is version-controlled SQL an analyst can read, not a Python
transform.
"""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd

from src.config import CALENDAR, GOLD, PARTITION_COLUMN, layer_key
from src.storage import Storage

log = logging.getLogger(__name__)

GOLD_MODELS = (
    "dim_date",
    "dim_customers",
    "dim_products",
    "fct_orders",
    "fct_order_items",
)

#: Models partitioned by ingest date; the rest are snapshots.
PARTITIONED = ("fct_orders", "fct_order_items")
SNAPSHOTS = ("dim_date", "dim_customers", "dim_products")

#: Order statuses that contribute to recognised revenue.
REVENUE_STATUSES = ("completed", "shipped")


def _surrogate_key(series: pd.Series, prefix: str) -> pd.Series:
    """Deterministic surrogate key derived from the natural key.

    Hashing rather than dense-ranking is what makes this safe under
    partitioned loads: the key for ``O20240917000001`` is the same whichever
    partition is being processed and whatever else is in the frame. A dense
    rank would renumber every row whenever the slice changed, so a reprocessed
    day would silently repoint its foreign keys at different rows.
    """
    salted = (prefix + ":" + series.astype("string").fillna("")).to_numpy()
    # 63-bit positive integers: inside BIGINT and NUMBER(38,0) on both targets.
    keys = [
        int.from_bytes(hashlib.blake2b(str(s).encode(), digest_size=8).digest(), "big") >> 1
        for s in salted
    ]
    return pd.Series(keys, index=series.index, dtype="int64", name=f"{prefix}_sk")


def build_dim_date(calendar=CALENDAR) -> pd.DataFrame:
    """Calendar dimension over a fixed configured span.

    Deriving the span from whatever facts had landed would make the dimension's
    contents depend on which partitions had been processed, so a backfill would
    change it and every mart built from it would change too.
    """
    days = pd.date_range(calendar.start, calendar.end, freq="D")
    frame = pd.DataFrame({"date_day": days})
    frame["date_sk"] = frame["date_day"].dt.strftime("%Y%m%d").astype("int64")
    frame["year"] = frame["date_day"].dt.year
    frame["quarter"] = frame["date_day"].dt.quarter
    frame["month"] = frame["date_day"].dt.month
    frame["month_name"] = frame["date_day"].dt.month_name()
    frame["day_of_month"] = frame["date_day"].dt.day
    frame["day_of_week"] = frame["date_day"].dt.dayofweek + 1
    frame["day_name"] = frame["date_day"].dt.day_name()
    frame["is_weekend"] = frame["day_of_week"].isin([6, 7])
    frame["iso_week"] = frame["date_day"].dt.isocalendar().week.astype("int64")

    return frame[
        [
            "date_sk", "date_day", "year", "quarter", "month", "month_name",
            "day_of_month", "day_of_week", "day_name", "is_weekend", "iso_week",
        ]
    ]


def build_dim_customers(customers: pd.DataFrame, ingest_date: str) -> pd.DataFrame:
    """Customer attributes as of the ingest date.

    Carries no order history: with one day's orders in scope, any lifetime
    measure computed here would be wrong.
    """
    frame = customers.copy()
    frame["customer_sk"] = _surrogate_key(frame["customer_id"], "customer")
    frame["signup_date"] = pd.to_datetime(frame["signup_date"], errors="coerce")

    as_of = pd.Timestamp(ingest_date)
    frame["snapshot_date"] = as_of
    frame["days_since_signup"] = (as_of - frame["signup_date"]).dt.days

    return frame[
        [
            "customer_sk", "customer_id", "email", "full_name", "country",
            "signup_date", "snapshot_date", "days_since_signup",
            "marketing_opt_in", "lifetime_value_tier",
        ]
    ]


def build_dim_products(products: pd.DataFrame, ingest_date: str) -> pd.DataFrame:
    """Product attributes as of the ingest date, with list margin."""
    frame = products.copy()
    frame["product_sk"] = _surrogate_key(frame["product_id"], "product")

    frame["unit_cost"] = pd.to_numeric(frame["unit_cost"], errors="coerce")
    frame["list_price"] = pd.to_numeric(frame["list_price"], errors="coerce")
    frame["gross_margin_pct"] = np.where(
        frame["list_price"] > 0,
        ((frame["list_price"] - frame["unit_cost"]) / frame["list_price"] * 100).round(2),
        np.nan,
    )
    frame["snapshot_date"] = pd.Timestamp(ingest_date)

    return frame[
        [
            "product_sk", "product_id", "product_name", "category", "unit_cost",
            "list_price", "gross_margin_pct", "is_active", "snapshot_date",
        ]
    ]


def build_fct_orders(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    payments: pd.DataFrame,
    ingest_date: str,
) -> pd.DataFrame:
    frame = orders.copy()
    frame["ordered_at"] = pd.to_datetime(frame["ordered_at"], errors="coerce")

    item_rollup = (
        order_items.assign(
            line_total=pd.to_numeric(order_items["line_total"], errors="coerce"),
            quantity=pd.to_numeric(order_items["quantity"], errors="coerce"),
        )
        .groupby("order_id")
        .agg(
            gross_item_revenue=("line_total", "sum"),
            total_units=("quantity", "sum"),
            line_count=("order_item_id", "count"),
            distinct_products=("product_id", "nunique"),
        )
        .reset_index()
    )

    captured = payments[payments["status"].astype("string").str.lower() == "captured"]
    payment_rollup = (
        captured.assign(amount=pd.to_numeric(captured["amount"], errors="coerce"))
        .groupby("order_id")
        .agg(captured_amount=("amount", "sum"), payment_count=("payment_id", "count"))
        .reset_index()
    )

    frame = frame.merge(item_rollup, on="order_id", how="left").merge(
        payment_rollup, on="order_id", how="left"
    )

    for column in ("gross_item_revenue", "captured_amount"):
        frame[column] = frame[column].fillna(0.0).round(2)
    for column in ("total_units", "line_count", "distinct_products", "payment_count"):
        frame[column] = frame[column].fillna(0).astype("int64")

    frame["discount_amount"] = pd.to_numeric(
        frame["discount_amount"], errors="coerce"
    ).fillna(0.0)
    frame["net_revenue"] = (
        (frame["gross_item_revenue"] - frame["discount_amount"]).clip(lower=0).round(2)
    )
    frame["is_revenue_recognised"] = frame["status"].astype("string").isin(REVENUE_STATUSES)
    frame["date_sk"] = frame["ordered_at"].dt.strftime("%Y%m%d").astype("Int64")
    frame["order_sk"] = _surrogate_key(frame["order_id"], "order")
    frame["customer_sk"] = _surrogate_key(frame["customer_id"], "customer")
    frame[PARTITION_COLUMN] = ingest_date

    return frame[
        [
            "order_sk", "order_id", "customer_sk", "customer_id", "date_sk",
            "ordered_at", "channel", "status", "shipping_country", "line_count",
            "distinct_products", "total_units", "gross_item_revenue",
            "discount_amount", "net_revenue", "captured_amount", "payment_count",
            "is_revenue_recognised", PARTITION_COLUMN,
        ]
    ]


def build_fct_order_items(
    order_items: pd.DataFrame,
    fct_orders: pd.DataFrame,
    dim_products: pd.DataFrame,
    ingest_date: str,
) -> pd.DataFrame:
    frame = order_items.copy()
    frame["quantity"] = pd.to_numeric(frame["quantity"], errors="coerce").fillna(0).astype("int64")
    frame["unit_price"] = pd.to_numeric(frame["unit_price"], errors="coerce")
    frame["line_total"] = pd.to_numeric(frame["line_total"], errors="coerce")

    frame = frame.merge(
        fct_orders[
            ["order_id", "order_sk", "customer_sk", "date_sk", "ordered_at",
             "channel", "status", "is_revenue_recognised"]
        ],
        on="order_id",
        how="inner",
    ).merge(
        dim_products[["product_id", "product_sk", "category", "unit_cost"]],
        on="product_id",
        how="left",
    )

    # A left merge that finds no product puts NaN in product_sk and promotes
    # the column to float64, which cannot hold a 19-digit key exactly. Silver
    # guarantees the foreign key resolves, so this should never bite - but a
    # surrogate key silently losing its low bits is not a failure worth
    # leaving to an upstream guarantee.
    frame["product_sk"] = frame["product_sk"].astype("Int64")

    frame["unit_cost"] = pd.to_numeric(frame["unit_cost"], errors="coerce")
    frame["line_cost"] = (frame["unit_cost"] * frame["quantity"]).round(2)
    frame["line_margin"] = (frame["line_total"] - frame["line_cost"]).round(2)
    frame["order_item_sk"] = _surrogate_key(frame["order_item_id"], "order_item")
    frame[PARTITION_COLUMN] = ingest_date

    return frame[
        [
            "order_item_sk", "order_item_id", "order_sk", "order_id", "customer_sk",
            "product_sk", "product_id", "category", "date_sk", "ordered_at",
            "channel", "status", "quantity", "unit_price", "line_total",
            "line_cost", "line_margin", "is_revenue_recognised", PARTITION_COLUMN,
        ]
    ]


def run(
    storage: Storage,
    silver: dict[str, pd.DataFrame],
    ingest_date: str,
) -> dict[str, pd.DataFrame]:
    """Build every Gold model for one partition."""
    required = {"customers", "products", "orders", "order_items", "payments"}
    missing = required - silver.keys()
    if missing:
        raise KeyError(f"gold needs silver datasets {sorted(missing)}")

    dim_date = build_dim_date()
    dim_customers = build_dim_customers(silver["customers"], ingest_date)
    dim_products = build_dim_products(silver["products"], ingest_date)
    fct_orders = build_fct_orders(
        silver["orders"], silver["order_items"], silver["payments"], ingest_date
    )
    fct_order_items = build_fct_order_items(
        silver["order_items"], fct_orders, dim_products, ingest_date
    )

    models = {
        "dim_date": dim_date,
        "dim_customers": dim_customers,
        "dim_products": dim_products,
        "fct_orders": fct_orders,
        "fct_order_items": fct_order_items,
    }

    for name, frame in models.items():
        storage.write_parquet(frame, layer_key(GOLD, name, ingest_date))
        log.info("gold   %-16s %7d rows", name, len(frame))

    return models
