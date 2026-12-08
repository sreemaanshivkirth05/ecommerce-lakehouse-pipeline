"""Synthetic source-system generator for the six e-commerce feeds.

Real source systems are messy, so this generator deliberately emits a small
share of bad rows: duplicated primary keys, nulls in required columns, numbers
delivered as strings, orphaned foreign keys, line items whose totals do not
reconcile, and an extra column that appears partway through the feed (schema
drift). The Silver-layer quality gates exist to catch exactly these.

Run directly to write Parquet into the raw zone of the configured lake::

    python -m src.generate_source_data --ingest-date 2024-09-17
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import random

import numpy as np
import pandas as pd

from src.config import GENERATOR, SOURCE_DATASETS, raw_key
from src.storage import get_storage

log = logging.getLogger(__name__)

COUNTRIES = ["US", "CA", "GB", "DE", "FR", "IN", "AU", "JP", "BR", "MX"]
CHANNELS = ["web", "ios", "android", "marketplace"]
CATEGORIES = [
    "electronics", "home", "apparel", "beauty", "sports",
    "grocery", "toys", "books", "automotive", "garden",
]
ORDER_STATUS = ["completed", "shipped", "processing", "cancelled", "returned"]
PAYMENT_METHODS = ["credit_card", "debit_card", "paypal", "gift_card", "bank_transfer"]
PAYMENT_STATUS = ["captured", "authorized", "failed", "refunded"]


def _rng(seed: int) -> tuple[np.random.Generator, random.Random]:
    return np.random.default_rng(seed), random.Random(seed)


def _dirty_indices(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Pick row positions to corrupt, always at least one when rate > 0."""
    if rate <= 0 or n == 0:
        return np.array([], dtype=int)
    count = max(1, int(round(n * rate)))
    return rng.choice(n, size=min(count, n), replace=False)


# --------------------------------------------------------------------------
# Individual feeds
# --------------------------------------------------------------------------

def gen_customers(cfg=GENERATOR) -> pd.DataFrame:
    rng, pyrand = _rng(cfg.seed + 1)
    n = cfg.customers

    signup = pd.to_datetime("2021-01-01") + pd.to_timedelta(
        rng.integers(0, 1400, size=n), unit="D"
    )

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:07d}" for i in range(1, n + 1)],
            "email": [f"user{i}@example.com" for i in range(1, n + 1)],
            "full_name": [f"Customer {i}" for i in range(1, n + 1)],
            "country": rng.choice(COUNTRIES, size=n),
            "signup_date": signup,
            "marketing_opt_in": rng.choice([True, False], size=n, p=[0.42, 0.58]),
            "lifetime_value_tier": rng.choice(
                ["bronze", "silver", "gold", "platinum"], size=n, p=[0.5, 0.3, 0.15, 0.05]
            ),
        }
    )

    # Dirt: null emails, and duplicated customer rows arriving twice.
    bad = _dirty_indices(n, cfg.dirty_rate, rng)
    df.loc[bad[: len(bad) // 2], "email"] = None
    dupes = df.iloc[bad[len(bad) // 2:]].copy()
    df = pd.concat([df, dupes], ignore_index=True)

    return df


def gen_products(cfg=GENERATOR) -> pd.DataFrame:
    rng, _ = _rng(cfg.seed + 2)
    n = cfg.products

    cost = np.round(rng.gamma(shape=2.4, scale=18.0, size=n) + 3.0, 2)
    margin = rng.uniform(1.18, 2.6, size=n)

    df = pd.DataFrame(
        {
            "product_id": [f"P{i:06d}" for i in range(1, n + 1)],
            "product_name": [f"Product {i}" for i in range(1, n + 1)],
            "category": rng.choice(CATEGORIES, size=n),
            "unit_cost": cost,
            "list_price": np.round(cost * margin, 2),
            "is_active": rng.choice([True, False], size=n, p=[0.88, 0.12]),
        }
    )

    # Dirt: the upstream export delivers list_price as text, and a slice of it
    # carries a currency symbol. Silver is responsible for making it numeric.
    bad = _dirty_indices(n, cfg.dirty_rate, rng)
    prices = df["list_price"].map(lambda v: f"{v:.2f}")
    for i in bad:
        prices.iat[i] = f"${prices.iat[i]}"
    df["list_price"] = prices.astype("string")

    return df


def gen_orders(customers: pd.DataFrame, cfg=GENERATOR) -> pd.DataFrame:
    rng, _ = _rng(cfg.seed + 3)
    n = cfg.orders

    valid_customers = customers["customer_id"].drop_duplicates().to_numpy()
    ordered_at = pd.to_datetime("2023-01-01") + pd.to_timedelta(
        rng.integers(0, 700, size=n), unit="D"
    ) + pd.to_timedelta(rng.integers(0, 86_400, size=n), unit="s")

    df = pd.DataFrame(
        {
            "order_id": [f"O{i:08d}" for i in range(1, n + 1)],
            "customer_id": rng.choice(valid_customers, size=n),
            "ordered_at": ordered_at,
            "channel": rng.choice(CHANNELS, size=n, p=[0.44, 0.24, 0.22, 0.10]),
            "status": rng.choice(ORDER_STATUS, size=n, p=[0.62, 0.17, 0.09, 0.08, 0.04]),
            "shipping_country": rng.choice(COUNTRIES, size=n),
            "discount_amount": np.round(
                rng.choice([0.0, 0.0, 0.0, 5.0, 10.0, 15.0], size=n), 2
            ),
        }
    )

    # Dirt: orphaned customer references the referential-integrity gate must catch.
    bad = _dirty_indices(n, cfg.dirty_rate / 2, rng)
    df.loc[bad, "customer_id"] = [f"C9{i:06d}" for i in range(len(bad))]

    return df


def gen_order_items(orders: pd.DataFrame, products: pd.DataFrame, cfg=GENERATOR) -> pd.DataFrame:
    rng, _ = _rng(cfg.seed + 4)

    counts = rng.poisson(cfg.order_items_per_order, size=len(orders)).clip(1, 9)
    order_ids = np.repeat(orders["order_id"].to_numpy(), counts)
    n = len(order_ids)

    product_ids = rng.choice(products["product_id"].to_numpy(), size=n)
    price_lookup = (
        products.assign(
            _price=pd.to_numeric(
                products["list_price"].astype(str).str.replace("$", "", regex=False),
                errors="coerce",
            )
        )
        .set_index("product_id")["_price"]
        .to_dict()
    )

    quantity = rng.integers(1, 5, size=n)
    unit_price = np.array([price_lookup.get(p, 25.0) for p in product_ids])

    df = pd.DataFrame(
        {
            "order_item_id": [f"OI{i:09d}" for i in range(1, n + 1)],
            "order_id": order_ids,
            "product_id": product_ids,
            "quantity": quantity,
            "unit_price": np.round(unit_price, 2),
            "line_total": np.round(unit_price * quantity, 2),
        }
    )

    # Dirt: line totals that do not equal quantity * unit_price. The revenue
    # reconciliation gate is what catches these.
    bad = _dirty_indices(n, cfg.dirty_rate, rng)
    df.loc[bad, "line_total"] = np.round(df.loc[bad, "line_total"] * 1.35, 2)

    return df


def gen_payments(orders: pd.DataFrame, order_items: pd.DataFrame, cfg=GENERATOR) -> pd.DataFrame:
    rng, _ = _rng(cfg.seed + 5)

    order_totals = (
        order_items.groupby("order_id", as_index=False)["line_total"]
        .sum()
        .rename(columns={"line_total": "order_total"})
        .merge(orders[["order_id", "discount_amount", "ordered_at"]], on="order_id", how="left")
    )
    order_totals["amount"] = np.round(
        (order_totals["order_total"] - order_totals["discount_amount"]).clip(lower=0), 2
    )

    n = len(order_totals)
    df = pd.DataFrame(
        {
            "payment_id": [f"PM{i:09d}" for i in range(1, n + 1)],
            "order_id": order_totals["order_id"],
            "amount": order_totals["amount"],
            "currency": "USD",
            "method": rng.choice(PAYMENT_METHODS, size=n, p=[0.46, 0.21, 0.19, 0.07, 0.07]),
            "status": rng.choice(PAYMENT_STATUS, size=n, p=[0.88, 0.05, 0.04, 0.03]),
            "paid_at": order_totals["ordered_at"] + pd.to_timedelta(
                rng.integers(30, 7200, size=n), unit="s"
            ),
        }
    )

    # Dirt: a handful of null amounts on otherwise captured payments.
    bad = _dirty_indices(n, cfg.dirty_rate / 2, rng)
    df.loc[bad, "amount"] = np.nan

    return df


def gen_reviews(orders: pd.DataFrame, order_items: pd.DataFrame, cfg=GENERATOR) -> pd.DataFrame:
    rng, _ = _rng(cfg.seed + 6)

    sample = order_items.sample(frac=cfg.reviews_rate, random_state=cfg.seed).reset_index(drop=True)
    n = len(sample)

    order_dates = orders.set_index("order_id")["ordered_at"]

    df = pd.DataFrame(
        {
            "review_id": [f"R{i:09d}" for i in range(1, n + 1)],
            "order_id": sample["order_id"],
            "product_id": sample["product_id"],
            "rating": rng.choice([1, 2, 3, 4, 5], size=n, p=[0.05, 0.07, 0.15, 0.33, 0.40]),
            "review_title": [f"Review {i}" for i in range(1, n + 1)],
            "submitted_at": sample["order_id"].map(order_dates)
            + pd.to_timedelta(rng.integers(1, 30, size=n), unit="D"),
        }
    )

    # Dirt: ratings outside the 1-5 domain.
    bad = _dirty_indices(n, cfg.dirty_rate, rng)
    df.loc[bad, "rating"] = rng.choice([0, 6, 11], size=len(bad))

    # Schema drift: a column the contract does not know about, present on only
    # the most recent slice of the feed.
    df["verified_purchase_flag"] = pd.Series([pd.NA] * n, dtype="boolean")
    if n:
        df.loc[df.index[-max(1, n // 10):], "verified_purchase_flag"] = True

    return df


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def build_all(cfg=GENERATOR) -> dict[str, pd.DataFrame]:
    """Generate all six feeds, consistent with each other."""
    customers = gen_customers(cfg)
    products = gen_products(cfg)
    orders = gen_orders(customers, cfg)
    order_items = gen_order_items(orders, products, cfg)
    payments = gen_payments(orders, order_items, cfg)
    reviews = gen_reviews(orders, order_items, cfg)

    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
        "payments": payments,
        "reviews": reviews,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the six e-commerce source feeds.")
    parser.add_argument(
        "--ingest-date",
        default=dt.date.today().isoformat(),
        help="Partition date to land the files under (YYYY-MM-DD).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    storage = get_storage()
    storage.ensure_bucket()

    frames = build_all()
    total = 0
    for dataset in SOURCE_DATASETS:
        frame = frames[dataset]
        storage.write_parquet(frame, raw_key(dataset, args.ingest_date))
        total += len(frame)
        log.info("landed %-12s %7d rows", dataset, len(frame))

    log.info("raw zone total: %d rows across %d datasets", total, len(SOURCE_DATASETS))


if __name__ == "__main__":
    main()
