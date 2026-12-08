"""Gold layer: the conformed star schema.

Gold turns the validated Silver feeds into dimensions and facts with surrogate
keys and stable grain:

===================  ====================================================
model                grain
===================  ====================================================
dim_date             one row per calendar day spanned by the orders
dim_customers        one row per customer
dim_products         one row per product
fct_orders           one row per order
fct_order_items      one row per order line (the lowest grain fact)
===================  ====================================================

Aggregations deliberately live in dbt rather than here. Anything that is a
business definition - what counts as active, how net revenue is computed -
belongs in version-controlled SQL that an analyst can read and change, not
inside a Python transform.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import GOLD, layer_key
from src.storage import Storage

log = logging.getLogger(__name__)

GOLD_MODELS = (
    "dim_date",
    "dim_customers",
    "dim_products",
    "fct_orders",
    "fct_order_items",
)

#: Order statuses that contribute to recognised revenue.
REVENUE_STATUSES = ("completed", "shipped")


def _surrogate_key(series: pd.Series, prefix: str) -> pd.Series:
    """Dense integer surrogate key, stable for a given set of natural keys."""
    codes = pd.Categorical(series.astype("string")).codes.astype("int64") + 1
    return pd.Series(codes, index=series.index, name=f"{prefix}_sk")


def build_dim_date(orders: pd.DataFrame) -> pd.DataFrame:
    ordered_at = pd.to_datetime(orders["ordered_at"], errors="coerce").dropna()
    if ordered_at.empty:
        return pd.DataFrame(columns=["date_sk", "date_day"])

    days = pd.date_range(ordered_at.min().normalize(), ordered_at.max().normalize(), freq="D")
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


def build_dim_customers(customers: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    frame = customers.copy()
    frame["customer_sk"] = _surrogate_key(frame["customer_id"], "customer")

    activity = (
        orders.groupby("customer_id")
        .agg(
            first_order_at=("ordered_at", "min"),
            latest_order_at=("ordered_at", "max"),
            lifetime_order_count=("order_id", "nunique"),
        )
        .reset_index()
    )

    frame = frame.merge(activity, on="customer_id", how="left")
    frame["lifetime_order_count"] = frame["lifetime_order_count"].fillna(0).astype("int64")
    frame["has_ordered"] = frame["lifetime_order_count"] > 0
    frame["signup_date"] = pd.to_datetime(frame["signup_date"], errors="coerce")
    frame["days_since_signup"] = (
        pd.Timestamp.now().normalize() - frame["signup_date"]
    ).dt.days

    return frame[
        [
            "customer_sk", "customer_id", "email", "full_name", "country",
            "signup_date", "days_since_signup", "marketing_opt_in",
            "lifetime_value_tier", "first_order_at", "latest_order_at",
            "lifetime_order_count", "has_ordered",
        ]
    ]


def build_dim_products(products: pd.DataFrame, order_items: pd.DataFrame) -> pd.DataFrame:
    frame = products.copy()
    frame["product_sk"] = _surrogate_key(frame["product_id"], "product")

    frame["unit_cost"] = pd.to_numeric(frame["unit_cost"], errors="coerce")
    frame["list_price"] = pd.to_numeric(frame["list_price"], errors="coerce")
    frame["gross_margin_pct"] = np.where(
        frame["list_price"] > 0,
        ((frame["list_price"] - frame["unit_cost"]) / frame["list_price"] * 100).round(2),
        np.nan,
    )

    sold = (
        order_items.groupby("product_id")
        .agg(
            units_sold=("quantity", "sum"),
            times_ordered=("order_item_id", "count"),
        )
        .reset_index()
    )
    frame = frame.merge(sold, on="product_id", how="left")
    frame["units_sold"] = frame["units_sold"].fillna(0).astype("int64")
    frame["times_ordered"] = frame["times_ordered"].fillna(0).astype("int64")

    return frame[
        [
            "product_sk", "product_id", "product_name", "category", "unit_cost",
            "list_price", "gross_margin_pct", "is_active", "units_sold", "times_ordered",
        ]
    ]


def build_fct_orders(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    payments: pd.DataFrame,
    dim_customers: pd.DataFrame,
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

    frame = (
        frame.merge(item_rollup, on="order_id", how="left")
        .merge(payment_rollup, on="order_id", how="left")
        .merge(dim_customers[["customer_id", "customer_sk"]], on="customer_id", how="left")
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

    return frame[
        [
            "order_sk", "order_id", "customer_sk", "customer_id", "date_sk",
            "ordered_at", "channel", "status", "shipping_country", "line_count",
            "distinct_products", "total_units", "gross_item_revenue",
            "discount_amount", "net_revenue", "captured_amount", "payment_count",
            "is_revenue_recognised",
        ]
    ]


def build_fct_order_items(
    order_items: pd.DataFrame,
    fct_orders: pd.DataFrame,
    dim_products: pd.DataFrame,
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

    frame["unit_cost"] = pd.to_numeric(frame["unit_cost"], errors="coerce")
    frame["line_cost"] = (frame["unit_cost"] * frame["quantity"]).round(2)
    frame["line_margin"] = (frame["line_total"] - frame["line_cost"]).round(2)
    frame["order_item_sk"] = _surrogate_key(frame["order_item_id"], "order_item")

    return frame[
        [
            "order_item_sk", "order_item_id", "order_sk", "order_id", "customer_sk",
            "product_sk", "product_id", "category", "date_sk", "ordered_at",
            "channel", "status", "quantity", "unit_price", "line_total",
            "line_cost", "line_margin", "is_revenue_recognised",
        ]
    ]


def run(
    storage: Storage,
    silver: dict[str, pd.DataFrame],
    ingest_date: str,
) -> dict[str, pd.DataFrame]:
    """Build every Gold model from the validated Silver layer."""
    required = {"customers", "products", "orders", "order_items", "payments"}
    missing = required - silver.keys()
    if missing:
        raise KeyError(f"gold needs silver datasets {sorted(missing)}")

    dim_date = build_dim_date(silver["orders"])
    dim_customers = build_dim_customers(silver["customers"], silver["orders"])
    dim_products = build_dim_products(silver["products"], silver["order_items"])
    fct_orders = build_fct_orders(
        silver["orders"], silver["order_items"], silver["payments"], dim_customers
    )
    fct_order_items = build_fct_order_items(silver["order_items"], fct_orders, dim_products)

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
