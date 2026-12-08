"""Synthetic source-system generator for the six e-commerce feeds.

Two kinds of feed, because operational systems expose two kinds of data:

**Event feeds** (orders, order_items, payments, reviews) are produced one day
at a time. The random seed is derived from the ingest date, so a given date
always yields exactly the same rows and different dates yield different rows.
That property is what makes reprocessing idempotent: re-running 2024-09-17
regenerates precisely the slice it generated the first time.

**Dimension feeds** (customers, products) are full snapshots *as of* the ingest
date. Customers appear once they have signed up, so the dimension grows over
time, and a deterministic subset changes tier on known dates — real history for
the Type 2 dimension to capture rather than a dimension that never moves.

Real source systems are also messy, so a small share of every feed arrives
broken in a way one specific quality gate is responsible for catching:
duplicated keys, nulls in required columns, numbers delivered as text,
orphaned foreign keys, line items that do not reconcile, and an undeclared
column that appears partway through the feed.

Run directly to land one day::

    python -m src.generate_source_data --ingest-date 2024-09-17

or a range::

    python -m src.generate_source_data --start 2024-09-01 --end 2024-09-30
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging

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
TIERS = ["bronze", "silver", "gold", "platinum"]


def _as_date(value: str | dt.date) -> dt.date:
    if isinstance(value, dt.date):
        return value
    return dt.date.fromisoformat(str(value)[:10])


def _date_seed(cfg: GENERATOR.__class__, ingest_date: str | dt.date, salt: int = 0) -> int:
    """Seed derived from the ingest date.

    Same date in, same seed out — across processes, machines and runs. This is
    the whole basis of idempotent reprocessing, so it must not depend on
    anything ambient like the clock or hash randomisation.
    """
    day = _as_date(ingest_date)
    return (cfg.seed + day.toordinal() * 7919 + salt * 104_729) % (2**32 - 1)


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _dirty_indices(n: int, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Pick row positions to corrupt, always at least one when rate > 0."""
    if rate <= 0 or n == 0:
        return np.array([], dtype=int)
    count = max(1, int(round(n * rate)))
    return rng.choice(n, size=min(count, n), replace=False)


# --------------------------------------------------------------------------
# Dimension feeds: full snapshot as of the ingest date
# --------------------------------------------------------------------------

def _customer_pool(cfg=GENERATOR) -> pd.DataFrame:
    """The whole customer population, independent of any ingest date.

    Built from the base seed so it is stable across days; a day's snapshot is a
    filter over this, which is what makes the dimension grow rather than
    churn.
    """
    rng = _rng(cfg.seed + 1)
    n = cfg.customer_pool

    signup_start = pd.Timestamp(cfg.signup_start)
    signup = signup_start + pd.to_timedelta(
        rng.integers(0, cfg.signup_window_days, size=n), unit="D"
    )

    base_tier = rng.choice(TIERS, size=n, p=[0.5, 0.3, 0.15, 0.05])

    # A third of customers move up one tier on a date of their own. Spreading
    # those dates across the window means most days see a handful of changes,
    # which is what the Type 2 dimension has to track.
    upgrades = rng.random(size=n) < 0.33
    upgrade_offset = rng.integers(30, cfg.signup_window_days + 400, size=n)
    upgrade_date = signup + pd.to_timedelta(upgrade_offset, unit="D")

    return pd.DataFrame(
        {
            "customer_id": [f"C{i:07d}" for i in range(1, n + 1)],
            "email": [f"user{i}@example.com" for i in range(1, n + 1)],
            "full_name": [f"Customer {i}" for i in range(1, n + 1)],
            "country": rng.choice(COUNTRIES, size=n),
            "signup_date": signup,
            "marketing_opt_in": rng.choice([True, False], size=n, p=[0.42, 0.58]),
            "_base_tier": base_tier,
            "_upgrades": upgrades,
            "_upgrade_date": upgrade_date,
        }
    )


def gen_customers(ingest_date: str | dt.date, cfg=GENERATOR) -> pd.DataFrame:
    """Customer snapshot as it stood at the end of ``ingest_date``."""
    as_of = pd.Timestamp(_as_date(ingest_date))
    pool = _customer_pool(cfg)

    snapshot = pool[pool["signup_date"] <= as_of].copy()

    # Tier as of this date: upgraded customers move up one step once their
    # upgrade date has passed.
    tier_index = pd.Series(
        [TIERS.index(t) for t in snapshot["_base_tier"]], index=snapshot.index
    )
    upgraded = snapshot["_upgrades"] & (snapshot["_upgrade_date"] <= as_of)
    tier_index = (tier_index + upgraded.astype(int)).clip(upper=len(TIERS) - 1)
    snapshot["lifetime_value_tier"] = [TIERS[i] for i in tier_index]

    snapshot = snapshot.drop(columns=["_base_tier", "_upgrades", "_upgrade_date"])
    snapshot = snapshot.reset_index(drop=True)

    # Dirt: null emails, and rows the source sends twice.
    rng = _rng(_date_seed(cfg, ingest_date, salt=1))
    n = len(snapshot)
    bad = _dirty_indices(n, cfg.dirty_rate, rng)
    snapshot.loc[bad[: len(bad) // 2], "email"] = None
    dupes = snapshot.iloc[bad[len(bad) // 2:]].copy()

    return pd.concat([snapshot, dupes], ignore_index=True)


def gen_products(ingest_date: str | dt.date, cfg=GENERATOR) -> pd.DataFrame:
    """Product snapshot, with prices that drift on deterministic dates."""
    as_of = pd.Timestamp(_as_date(ingest_date))
    rng = _rng(cfg.seed + 2)
    n = cfg.products

    cost = np.round(rng.gamma(shape=2.4, scale=18.0, size=n) + 3.0, 2)
    margin = rng.uniform(1.18, 2.6, size=n)
    price = np.round(cost * margin, 2)

    # A fifth of the catalogue reprices once, on its own date.
    repriced = rng.random(size=n) < 0.2
    reprice_on = pd.Timestamp(cfg.signup_start) + pd.to_timedelta(
        rng.integers(200, cfg.signup_window_days + 400, size=n), unit="D"
    )
    factor = np.where(repriced & (reprice_on <= as_of), rng.uniform(0.85, 1.25, size=n), 1.0)
    price = np.round(price * factor, 2)

    df = pd.DataFrame(
        {
            "product_id": [f"P{i:06d}" for i in range(1, n + 1)],
            "product_name": [f"Product {i}" for i in range(1, n + 1)],
            "category": rng.choice(CATEGORIES, size=n),
            "unit_cost": cost,
            "list_price": price,
            "is_active": rng.choice([True, False], size=n, p=[0.88, 0.12]),
        }
    )

    # Dirt: the export delivers list_price as text, some of it with a currency
    # symbol. Silver is responsible for making it numeric again.
    day_rng = _rng(_date_seed(cfg, ingest_date, salt=2))
    bad = _dirty_indices(n, cfg.dirty_rate, day_rng)
    prices = df["list_price"].map(lambda v: f"{v:.2f}")
    for i in bad:
        prices.iat[i] = f"${prices.iat[i]}"
    df["list_price"] = prices.astype("string")

    return df


# --------------------------------------------------------------------------
# Event feeds: one day's slice
# --------------------------------------------------------------------------

def gen_orders(
    customers: pd.DataFrame, ingest_date: str | dt.date, cfg=GENERATOR
) -> pd.DataFrame:
    """Orders placed on ``ingest_date``."""
    day = _as_date(ingest_date)
    rng = _rng(_date_seed(cfg, ingest_date, salt=3))
    n = cfg.orders_per_day

    valid_customers = customers["customer_id"].drop_duplicates().to_numpy()
    if len(valid_customers) == 0:
        return pd.DataFrame(
            columns=[
                "order_id", "customer_id", "ordered_at", "channel",
                "status", "shipping_country", "discount_amount",
            ]
        )

    stamp = day.strftime("%Y%m%d")
    ordered_at = pd.Timestamp(day) + pd.to_timedelta(
        rng.integers(0, 86_400, size=n), unit="s"
    )

    df = pd.DataFrame(
        {
            # Date-prefixed so ids stay unique across partitions.
            "order_id": [f"O{stamp}{i:06d}" for i in range(1, n + 1)],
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

    # Dirt: references to customers that do not exist in the snapshot.
    bad = _dirty_indices(n, cfg.dirty_rate / 2, rng)
    df.loc[bad, "customer_id"] = [f"C9{i:06d}" for i in range(len(bad))]

    return df


def gen_order_items(
    orders: pd.DataFrame,
    products: pd.DataFrame,
    ingest_date: str | dt.date,
    cfg=GENERATOR,
) -> pd.DataFrame:
    rng = _rng(_date_seed(cfg, ingest_date, salt=4))
    stamp = _as_date(ingest_date).strftime("%Y%m%d")

    if orders.empty:
        return pd.DataFrame(
            columns=[
                "order_item_id", "order_id", "product_id",
                "quantity", "unit_price", "line_total",
            ]
        )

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
            "order_item_id": [f"OI{stamp}{i:07d}" for i in range(1, n + 1)],
            "order_id": order_ids,
            "product_id": product_ids,
            "quantity": quantity,
            "unit_price": np.round(unit_price, 2),
            "line_total": np.round(unit_price * quantity, 2),
        }
    )

    # Dirt: totals that do not equal quantity * unit_price.
    bad = _dirty_indices(n, cfg.dirty_rate, rng)
    df.loc[bad, "line_total"] = np.round(df.loc[bad, "line_total"] * 1.35, 2)

    return df


def gen_payments(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    ingest_date: str | dt.date,
    cfg=GENERATOR,
) -> pd.DataFrame:
    rng = _rng(_date_seed(cfg, ingest_date, salt=5))
    stamp = _as_date(ingest_date).strftime("%Y%m%d")

    if orders.empty:
        return pd.DataFrame(
            columns=[
                "payment_id", "order_id", "amount",
                "currency", "method", "status", "paid_at",
            ]
        )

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
            "payment_id": [f"PM{stamp}{i:07d}" for i in range(1, n + 1)],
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

    # Dirt: null amounts on otherwise captured payments.
    bad = _dirty_indices(n, cfg.dirty_rate / 2, rng)
    df.loc[bad, "amount"] = np.nan

    return df


def gen_reviews(
    orders: pd.DataFrame,
    order_items: pd.DataFrame,
    ingest_date: str | dt.date,
    cfg=GENERATOR,
) -> pd.DataFrame:
    """Reviews for the same day's orders.

    Real reviews arrive days after the order. Keeping them inside the same
    partition keeps each slice self-contained, so a day can be reprocessed
    without reaching back into partitions that may since have changed.
    """
    rng = _rng(_date_seed(cfg, ingest_date, salt=6))
    stamp = _as_date(ingest_date).strftime("%Y%m%d")

    if order_items.empty:
        return pd.DataFrame(
            columns=[
                "review_id", "order_id", "product_id", "rating",
                "review_title", "submitted_at", "verified_purchase_flag",
            ]
        )

    seed = int(_date_seed(cfg, ingest_date, salt=7) % (2**31 - 1))
    sample = order_items.sample(frac=cfg.reviews_rate, random_state=seed).reset_index(drop=True)
    n = len(sample)

    order_dates = orders.set_index("order_id")["ordered_at"]

    df = pd.DataFrame(
        {
            "review_id": [f"R{stamp}{i:07d}" for i in range(1, n + 1)],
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

    # Schema drift: a column the contract does not declare, on the most recent
    # slice of the feed only.
    df["verified_purchase_flag"] = pd.Series([pd.NA] * n, dtype="boolean")
    if n:
        df.loc[df.index[-max(1, n // 10):], "verified_purchase_flag"] = True

    return df


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def build_all(ingest_date: str | dt.date, cfg=GENERATOR) -> dict[str, pd.DataFrame]:
    """Generate all six feeds for one ingest date, consistent with each other."""
    customers = gen_customers(ingest_date, cfg)
    products = gen_products(ingest_date, cfg)
    orders = gen_orders(customers, ingest_date, cfg)
    order_items = gen_order_items(orders, products, ingest_date, cfg)
    payments = gen_payments(orders, order_items, ingest_date, cfg)
    reviews = gen_reviews(orders, order_items, ingest_date, cfg)

    return {
        "customers": customers,
        "products": products,
        "orders": orders,
        "order_items": order_items,
        "payments": payments,
        "reviews": reviews,
    }


def land(storage, ingest_date: str, cfg=GENERATOR) -> int:
    """Generate one day and write it to the raw zone. Returns rows written."""
    frames = build_all(ingest_date, cfg)
    total = 0
    for dataset in SOURCE_DATASETS:
        frame = frames[dataset]
        storage.write_parquet(frame, raw_key(dataset, ingest_date))
        total += len(frame)
    log.info("landed %s: %d rows across %d datasets", ingest_date, total, len(SOURCE_DATASETS))
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the six e-commerce source feeds.")
    parser.add_argument("--ingest-date", help="Single partition date (YYYY-MM-DD).")
    parser.add_argument("--start", help="First date of a range to generate.")
    parser.add_argument("--end", help="Last date of a range, inclusive.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.start and args.end:
        dates = [
            d.date().isoformat()
            for d in pd.date_range(args.start, args.end, freq="D")
        ]
    else:
        dates = [args.ingest_date or dt.date.today().isoformat()]

    storage = get_storage()
    storage.ensure_bucket()

    grand_total = sum(land(storage, day) for day in dates)
    log.info("raw zone: %d rows across %d partition(s)", grand_total, len(dates))


if __name__ == "__main__":
    main()
