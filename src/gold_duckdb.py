"""DuckDB execution engine for the Gold stage.

Why this exists
---------------
Benchmarking said the pandas pipeline scales linearly in time — throughput
holds at roughly 240k rows/s through Silver and 360k through Gold from 12k
rows to 2.3M. What does *not* hold is memory: peak RSS runs at about 800 bytes
per source row, so 2.3M rows needs ~1.9 GB and 10M rows would need ~8 GB. The
wall is memory, not CPU.

That is the case for DuckDB here, and it is worth being precise about it,
because "DuckDB is faster" is the wrong reason. This engine reads the Silver
Parquet files directly and does the joins and aggregations out of core, so the
working set is bounded by DuckDB's memory limit rather than by the size of the
partition. It is the same medallion logic expressed in SQL.

The pandas engine remains the default. At the volumes this project actually
runs it is simpler, has no second dialect to keep correct, and is comfortably
fast enough. ``tests/test_gold_engines.py`` asserts the two produce identical
output, which is the only thing that makes keeping both defensible.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from src.config import CALENDAR, GOLD, PARTITION_COLUMN, SILVER, layer_key
from src.gold import (
    REVENUE_STATUSES,
    build_dim_customers,
    build_dim_date,
    build_dim_products,
)
from src.keys import duckdb_expression
from src.storage import LocalStorage, Storage

log = logging.getLogger(__name__)


#: DuckDB's buffer-pool cap. It spills to disk past this rather than failing,
#: which is the property that matters: a partition larger than memory gets
#: slower, not impossible.
MEMORY_LIMIT = os.environ.get("GOLD_DUCKDB_MEMORY_LIMIT", "1GB")


def _connect(memory_limit: str = MEMORY_LIMIT, threads: int | None = None):
    import duckdb

    conn = duckdb.connect()
    conn.execute(f"SET memory_limit = '{memory_limit}'")
    if threads:
        conn.execute(f"SET threads = {threads}")
    # Spill to disk rather than failing when a join exceeds the limit. That is
    # the entire point of using this engine: degrade in speed, not in success.
    conn.execute("SET preserve_insertion_order = false")
    return conn


def _silver_path(storage: Storage, dataset: str, ingest_date: str) -> str:
    """Filesystem path, or an s3:// URL, for a Silver partition."""
    key = layer_key(SILVER, dataset, ingest_date)

    if isinstance(storage, LocalStorage):
        return str(Path(storage.root) / storage.cfg.bucket / key)
    return f"s3://{storage.cfg.bucket}/{key}"


def _configure_s3(conn, storage: Storage) -> None:
    """Point DuckDB at the same object store the pipeline uses."""
    if isinstance(storage, LocalStorage):
        return

    cfg = storage.cfg
    conn.execute("INSTALL httpfs; LOAD httpfs;")
    conn.execute(f"SET s3_region = '{cfg.region}'")
    conn.execute(f"SET s3_access_key_id = '{cfg.access_key}'")
    conn.execute(f"SET s3_secret_access_key = '{cfg.secret_key}'")
    if not cfg.is_aws:
        endpoint = cfg.endpoint_url.replace("http://", "").replace("https://", "")
        conn.execute(f"SET s3_endpoint = '{endpoint}'")
        conn.execute("SET s3_use_ssl = false")
        conn.execute("SET s3_url_style = 'path'")


def _sk(prefix: str, column: str) -> str:
    """Surrogate key expression, identical to the pandas engine's.

    DuckDB's md5_number is the MD5 digest read little-endian, which is exactly
    what src.keys.surrogate_key computes, so both engines produce the same
    integer for the same natural key. That is what allows the equality test to
    compare key columns instead of excluding them, and it means a warehouse
    can be loaded by either engine without the keys diverging.
    """
    return duckdb_expression(prefix, column)


def _create_fct_orders(
    conn, orders_path: str, items_path: str, payments_path: str, ingest_date: str
) -> None:
    """Create the TEMP TABLE fct_orders. No rows cross into Python."""
    statuses = ", ".join(f"'{s}'" for s in REVENUE_STATUSES)

    conn.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE fct_orders AS
        WITH item_rollup AS (
            SELECT
                order_id,
                sum(line_total)             AS gross_item_revenue,
                sum(quantity)               AS total_units,
                count(order_item_id)        AS line_count,
                count(DISTINCT product_id)  AS distinct_products
            FROM read_parquet('{items_path}')
            GROUP BY order_id
        ),
        payment_rollup AS (
            SELECT
                order_id,
                sum(amount)          AS captured_amount,
                count(payment_id)    AS payment_count
            FROM read_parquet('{payments_path}')
            WHERE lower(status) = 'captured'
            GROUP BY order_id
        )
        SELECT
            {_sk('order', 'o.order_id')}                       AS order_sk,
            o.order_id,
            {_sk('customer', 'o.customer_id')}                 AS customer_sk,
            o.customer_id,
            CAST(strftime(o.ordered_at, '%Y%m%d') AS BIGINT)   AS date_sk,
            o.ordered_at,
            o.channel,
            o.status,
            o.shipping_country,
            CAST(coalesce(i.line_count, 0) AS BIGINT)          AS line_count,
            CAST(coalesce(i.distinct_products, 0) AS BIGINT)   AS distinct_products,
            CAST(coalesce(i.total_units, 0) AS BIGINT)         AS total_units,
            round(coalesce(i.gross_item_revenue, 0), 2)        AS gross_item_revenue,
            coalesce(o.discount_amount, 0)                     AS discount_amount,
            round(greatest(coalesce(i.gross_item_revenue, 0)
                  - coalesce(o.discount_amount, 0), 0), 2)     AS net_revenue,
            round(coalesce(p.captured_amount, 0), 2)           AS captured_amount,
            CAST(coalesce(p.payment_count, 0) AS BIGINT)       AS payment_count,
            o.status IN ({statuses})                           AS is_revenue_recognised,
            '{ingest_date}'                                    AS {PARTITION_COLUMN}
        FROM read_parquet('{orders_path}') o
        LEFT JOIN item_rollup i ON o.order_id = i.order_id
        LEFT JOIN payment_rollup p ON o.order_id = p.order_id
        """
    )


def _create_fct_order_items(conn, items_path: str, ingest_date: str) -> None:
    """Create the TEMP TABLE fct_order_items. Requires dim_products_src."""
    conn.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE fct_order_items AS
        SELECT
            {_sk('order_item', 'i.order_item_id')}  AS order_item_sk,
            i.order_item_id,
            o.order_sk,
            i.order_id,
            o.customer_sk,
            {_sk('product', 'i.product_id')}        AS product_sk,
            i.product_id,
            p.category,
            o.date_sk,
            o.ordered_at,
            o.channel,
            o.status,
            CAST(i.quantity AS BIGINT)              AS quantity,
            i.unit_price,
            i.line_total,
            round(p.unit_cost * i.quantity, 2)      AS line_cost,
            round(i.line_total - (p.unit_cost * i.quantity), 2) AS line_margin,
            o.is_revenue_recognised,
            '{ingest_date}'                         AS {PARTITION_COLUMN}
        FROM read_parquet('{items_path}') i
        JOIN fct_orders o ON i.order_id = o.order_id
        LEFT JOIN dim_products_src p ON i.product_id = p.product_id
        """
    )


def run_streaming(
    storage: Storage,
    silver: dict[str, pd.DataFrame],
    ingest_date: str,
    memory_limit: str = MEMORY_LIMIT,
) -> dict[str, int]:
    """Build the facts straight to Parquet, returning row counts only.

    The difference from :func:`run` is the thing that matters for memory.
    ``run`` ends with ``.df()``, which materialises the whole fact table as a
    DataFrame — so peak RSS is set by the size of the output no matter how
    carefully the join was executed, and a 1 GB partition still needs 1 GB of
    Python heap. This writes the result with ``COPY ... TO`` so no row is ever
    held in Python, and the process stays inside DuckDB's memory limit.

    It returns counts rather than frames because returning frames would undo
    the point. Callers that need the data read the Parquet back, a partition
    at a time.
    """
    conn = _connect(memory_limit=memory_limit)
    _configure_s3(conn, storage)

    counts: dict[str, int] = {}
    try:
        # Dimensions are small and stay in pandas.
        for name, frame in (
            ("dim_date", build_dim_date(CALENDAR)),
            ("dim_customers", build_dim_customers(silver["customers"], ingest_date)),
            ("dim_products", build_dim_products(silver["products"], ingest_date)),
        ):
            storage.write_parquet(frame, layer_key(GOLD, name, ingest_date))
            counts[name] = len(frame)

        dim_products = build_dim_products(silver["products"], ingest_date)

        orders_path = _silver_path(storage, "orders", ingest_date)
        items_path = _silver_path(storage, "order_items", ingest_date)
        payments_path = _silver_path(storage, "payments", ingest_date)

        _create_fct_orders(conn, orders_path, items_path, payments_path, ingest_date)
        conn.register(
            "dim_products_src", dim_products[["product_id", "category", "unit_cost"]]
        )
        _create_fct_order_items(conn, items_path, ingest_date)

        for name in ("fct_orders", "fct_order_items"):
            target = _gold_path(storage, name, ingest_date)
            Path(target).parent.mkdir(parents=True, exist_ok=True) if not target.startswith(
                "s3://"
            ) else None
            conn.execute(
                f"COPY (SELECT * FROM {name}) TO '{target}' (FORMAT PARQUET)"
            )
            counts[name] = conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
            log.info("gold   %-16s %7d rows (duckdb, streamed)", name, counts[name])
    finally:
        conn.close()

    return counts


def _gold_path(storage: Storage, model: str, ingest_date: str) -> str:
    key = layer_key(GOLD, model, ingest_date)
    if isinstance(storage, LocalStorage):
        return str(Path(storage.root) / storage.cfg.bucket / key)
    return f"s3://{storage.cfg.bucket}/{key}"


def run(
    storage: Storage,
    silver: dict[str, pd.DataFrame],
    ingest_date: str,
    memory_limit: str = MEMORY_LIMIT,
) -> dict[str, pd.DataFrame]:
    """Build every Gold model, with the facts computed by DuckDB.

    ``silver`` is accepted for signature compatibility with the pandas engine
    and used only for the two small dimensions. The facts are read from the
    Silver Parquet files, so the large frames never have to be resident.
    """
    conn = _connect(memory_limit=memory_limit)
    _configure_s3(conn, storage)

    try:
        dim_date = build_dim_date(CALENDAR)
        dim_customers = build_dim_customers(silver["customers"], ingest_date)
        dim_products = build_dim_products(silver["products"], ingest_date)

        orders_path = _silver_path(storage, "orders", ingest_date)
        items_path = _silver_path(storage, "order_items", ingest_date)
        payments_path = _silver_path(storage, "payments", ingest_date)

        _create_fct_orders(conn, orders_path, items_path, payments_path, ingest_date)
        conn.register(
            "dim_products_src", dim_products[["product_id", "category", "unit_cost"]]
        )
        _create_fct_order_items(conn, items_path, ingest_date)

        fct_orders = conn.execute("SELECT * FROM fct_orders").df()
        fct_order_items = conn.execute("SELECT * FROM fct_order_items").df()
    finally:
        conn.close()

    models = {
        "dim_date": dim_date,
        "dim_customers": dim_customers,
        "dim_products": dim_products,
        "fct_orders": fct_orders,
        "fct_order_items": fct_order_items,
    }

    for name, frame in models.items():
        storage.write_parquet(frame, layer_key(GOLD, name, ingest_date))
        log.info("gold   %-16s %7d rows (duckdb)", name, len(frame))

    return models
