"""Central configuration, driven entirely by environment variables.

Two deployment profiles are supported and selected at runtime:

    STORAGE_BACKEND   = "minio"      (local)  | "s3"        (AWS)
    WAREHOUSE_BACKEND = "postgres"   (local)  | "snowflake" (Snowflake)

The transformation code never imports a vendor SDK directly; it talks to the
adapters in ``src.storage`` and ``src.warehouse``. That keeps the local stack
and the cloud stack running identical pipeline logic.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _env_int(key: str, default: int) -> int:
    raw = os.environ.get(key)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


# --------------------------------------------------------------------------
# Lake layout
# --------------------------------------------------------------------------

BRONZE = "bronze"
SILVER = "silver"
GOLD = "gold"

LAYERS = (BRONZE, SILVER, GOLD)

#: The six source systems feeding the lake.
SOURCE_DATASETS = (
    "customers",
    "products",
    "orders",
    "order_items",
    "payments",
    "reviews",
)


@dataclass(frozen=True)
class StorageConfig:
    backend: str = field(default_factory=lambda: _env("STORAGE_BACKEND", "minio"))
    bucket: str = field(default_factory=lambda: _env("LAKE_BUCKET", "ecommerce-lake"))
    endpoint_url: str = field(default_factory=lambda: _env("S3_ENDPOINT_URL", "http://localhost:9000"))
    access_key: str = field(default_factory=lambda: _env("AWS_ACCESS_KEY_ID", "minioadmin"))
    secret_key: str = field(default_factory=lambda: _env("AWS_SECRET_ACCESS_KEY", "minioadmin"))
    region: str = field(default_factory=lambda: _env("AWS_REGION", "us-east-1"))

    @property
    def is_aws(self) -> bool:
        return self.backend.lower() == "s3"


@dataclass(frozen=True)
class WarehouseConfig:
    backend: str = field(default_factory=lambda: _env("WAREHOUSE_BACKEND", "postgres"))

    # Postgres
    pg_host: str = field(default_factory=lambda: _env("POSTGRES_HOST", "localhost"))
    pg_port: int = field(default_factory=lambda: _env_int("POSTGRES_PORT", 5432))
    pg_db: str = field(default_factory=lambda: _env("POSTGRES_DB", "warehouse"))
    pg_user: str = field(default_factory=lambda: _env("POSTGRES_USER", "warehouse"))
    pg_password: str = field(default_factory=lambda: _env("POSTGRES_PASSWORD", "warehouse"))

    # Snowflake
    sf_account: str = field(default_factory=lambda: _env("SNOWFLAKE_ACCOUNT"))
    sf_user: str = field(default_factory=lambda: _env("SNOWFLAKE_USER"))
    sf_password: str = field(default_factory=lambda: _env("SNOWFLAKE_PASSWORD"))
    sf_role: str = field(default_factory=lambda: _env("SNOWFLAKE_ROLE", "SYSADMIN"))
    sf_warehouse: str = field(default_factory=lambda: _env("SNOWFLAKE_WAREHOUSE", "COMPUTE_WH"))
    sf_database: str = field(default_factory=lambda: _env("SNOWFLAKE_DATABASE", "ECOMMERCE"))
    sf_schema: str = field(default_factory=lambda: _env("SNOWFLAKE_SCHEMA", "PUBLIC"))

    @property
    def is_snowflake(self) -> bool:
        return self.backend.lower() == "snowflake"


@dataclass(frozen=True)
class GeneratorConfig:
    """Shape of the synthetic source systems.

    The event feeds (orders, order_items, payments, reviews) are produced one
    **day at a time**: a given ``ingest_date`` always yields the same rows, and
    different dates yield different rows. That is what makes reprocessing
    idempotent and backfill meaningful.

    The dimension feeds (customers, products) are full snapshots *as of* the
    ingest date, which is how operational systems usually expose them. Customer
    tiers change on deterministic dates so there is real history for the
    Type 2 dimension to capture.
    """

    #: Size of the whole customer pool. A given day's snapshot contains the
    #: subset that had signed up by then, so the dimension grows over time.
    customer_pool: int = field(default_factory=lambda: _env_int("GEN_CUSTOMERS", 12_000))
    products: int = field(default_factory=lambda: _env_int("GEN_PRODUCTS", 2_000))

    #: Orders placed on a single day.
    orders_per_day: int = field(default_factory=lambda: _env_int("GEN_ORDERS_PER_DAY", 2_000))

    order_items_per_order: float = 1.75
    payments_per_order: float = 1.02
    reviews_rate: float = 0.22
    seed: int = field(default_factory=lambda: _env_int("GEN_SEED", 20240917))

    #: First possible signup. Customers are spread between here and
    #: ``signup_window_days`` later.
    signup_start: str = field(default_factory=lambda: _env("GEN_SIGNUP_START", "2023-01-01"))
    signup_window_days: int = field(default_factory=lambda: _env_int("GEN_SIGNUP_WINDOW_DAYS", 900))

    #: Share of rows deliberately emitted dirty, so the quality gates have
    #: something real to catch rather than always passing on clean input.
    dirty_rate: float = field(
        default_factory=lambda: float(_env("GEN_DIRTY_RATE", "0.015"))
    )


@dataclass(frozen=True)
class CalendarConfig:
    """Span of the date dimension.

    A date dimension is normally pre-populated for a fixed range rather than
    derived from whatever facts happen to have landed. Deriving it would make
    its contents depend on which partitions had been processed, which is
    exactly the kind of hidden coupling that breaks a backfill.
    """

    start: str = field(default_factory=lambda: _env("DIM_DATE_START", "2023-01-01"))
    end: str = field(default_factory=lambda: _env("DIM_DATE_END", "2026-12-31"))


STORAGE = StorageConfig()
WAREHOUSE = WarehouseConfig()
GENERATOR = GeneratorConfig()
CALENDAR = CalendarConfig()

#: Column carrying the partition a row belongs to, in Gold and in the
#: warehouse. Facts are merged one partition at a time on this column.
PARTITION_COLUMN = "ingest_date"

#: Gold models that are partitioned facts. Everything else is a snapshot
#: dimension, replaced wholesale on each run.
PARTITIONED_MODELS = ("fct_orders", "fct_order_items")


def raw_key(dataset: str, ingest_date: str, part: str = "part-0000.parquet") -> str:
    """Object key for a raw landing file (pre-Bronze)."""
    return f"raw/{dataset}/ingest_date={ingest_date}/{part}"


def layer_key(layer: str, dataset: str, ingest_date: str) -> str:
    """Object key for a medallion-layer file."""
    if layer not in LAYERS:
        raise ValueError(f"unknown layer {layer!r}; expected one of {LAYERS}")
    return f"{layer}/{dataset}/ingest_date={ingest_date}/data.parquet"
