"""Warehouse adapter.

Postgres backs the local stack; Snowflake backs the cloud deployment. Both
expose the same load/query surface, so ``load_gold.py`` and the Airflow DAG are
identical regardless of which one is configured.

Type mapping is handled per backend because the two disagree on how to spell a
few things (``TIMESTAMP`` vs ``TIMESTAMP_NTZ``, ``DOUBLE PRECISION`` vs
``FLOAT``), and silently letting pandas guess is how a column ends up as TEXT in
one environment and NUMERIC in the other.
"""

from __future__ import annotations

import csv
import io
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

import pandas as pd

from src.config import WAREHOUSE, WarehouseConfig

log = logging.getLogger(__name__)


_PG_TYPES = {
    "int64": "BIGINT",
    "Int64": "BIGINT",
    "int32": "INTEGER",
    "float64": "DOUBLE PRECISION",
    "float32": "REAL",
    "bool": "BOOLEAN",
    "boolean": "BOOLEAN",
    "datetime64[ns]": "TIMESTAMP",
    "datetime64[us]": "TIMESTAMP",
    "object": "TEXT",
    "string": "TEXT",
}

_SF_TYPES = {
    "int64": "NUMBER(38,0)",
    "Int64": "NUMBER(38,0)",
    "int32": "NUMBER(38,0)",
    "float64": "FLOAT",
    "float32": "FLOAT",
    "bool": "BOOLEAN",
    "boolean": "BOOLEAN",
    "datetime64[ns]": "TIMESTAMP_NTZ",
    "datetime64[us]": "TIMESTAMP_NTZ",
    "object": "VARCHAR",
    "string": "VARCHAR",
}


def _column_types(frame: pd.DataFrame, mapping: dict[str, str], fallback: str) -> dict[str, str]:
    out = {}
    for column, dtype in frame.dtypes.items():
        out[str(column)] = mapping.get(str(dtype), fallback)
    return out


class PostgresWarehouse:
    """Postgres via psycopg2, bulk-loading through COPY."""

    name = "postgres"

    def __init__(self, cfg: WarehouseConfig):
        self.cfg = cfg

    @contextmanager
    def connect(self) -> Iterator[Any]:
        import psycopg2

        conn = psycopg2.connect(
            host=self.cfg.pg_host,
            port=self.cfg.pg_port,
            dbname=self.cfg.pg_db,
            user=self.cfg.pg_user,
            password=self.cfg.pg_password,
        )
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def ensure_schema(self, schema: str) -> None:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')

    def replace_table(self, frame: pd.DataFrame, schema: str, table: str) -> int:
        types = _column_types(frame, _PG_TYPES, "TEXT")
        columns = ", ".join(f'"{c}" {t}' for c, t in types.items())

        buffer = io.StringIO()
        frame.to_csv(buffer, index=False, header=False, na_rep="", quoting=csv.QUOTE_MINIMAL)
        buffer.seek(0)

        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(f'CREATE SCHEMA IF NOT EXISTS "{schema}"')
            cur.execute(f'DROP TABLE IF EXISTS "{schema}"."{table}"')
            cur.execute(f'CREATE TABLE "{schema}"."{table}" ({columns})')
            cur.copy_expert(
                f"COPY \"{schema}\".\"{table}\" FROM STDIN WITH (FORMAT csv, NULL '')",
                buffer,
            )
        log.info("loaded %s.%s (%d rows)", schema, table, len(frame))
        return len(frame)

    def query(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            if cur.description is None:
                return pd.DataFrame()
            columns = [d[0] for d in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=columns)

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(sql, params)

    def describe(self) -> str:
        return f"Postgres {self.cfg.pg_host}:{self.cfg.pg_port}/{self.cfg.pg_db}"


class SnowflakeWarehouse:
    """Snowflake via the official connector, bulk-loading through write_pandas."""

    name = "snowflake"

    def __init__(self, cfg: WarehouseConfig):
        self.cfg = cfg

    @contextmanager
    def connect(self) -> Iterator[Any]:
        import snowflake.connector

        conn = snowflake.connector.connect(
            account=self.cfg.sf_account,
            user=self.cfg.sf_user,
            password=self.cfg.sf_password,
            role=self.cfg.sf_role,
            warehouse=self.cfg.sf_warehouse,
            database=self.cfg.sf_database,
            schema=self.cfg.sf_schema,
        )
        try:
            yield conn
        finally:
            conn.close()

    def ensure_schema(self, schema: str) -> None:
        with self.connect() as conn:
            conn.cursor().execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")

    def replace_table(self, frame: pd.DataFrame, schema: str, table: str) -> int:
        from snowflake.connector.pandas_tools import write_pandas

        # Snowflake upper-cases unquoted identifiers; normalising here keeps the
        # dbt models and the loader agreeing on column names.
        staged = frame.copy()
        staged.columns = [str(c).upper() for c in staged.columns]
        types = _column_types(staged, _SF_TYPES, "VARCHAR")
        columns = ", ".join(f"{c} {t}" for c, t in types.items())

        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
            cur.execute(f"DROP TABLE IF EXISTS {schema}.{table.upper()}")
            cur.execute(f"CREATE TABLE {schema}.{table.upper()} ({columns})")
            success, _, nrows, _ = write_pandas(
                conn, staged, table.upper(), schema=schema, quote_identifiers=False
            )
            if not success:
                raise RuntimeError(f"write_pandas failed for {schema}.{table}")
        log.info("loaded %s.%s (%d rows)", schema, table, nrows)
        return nrows

    def query(self, sql: str, params: Sequence[Any] | None = None) -> pd.DataFrame:
        with self.connect() as conn:
            cur = conn.cursor()
            cur.execute(sql, params)
            return cur.fetch_pandas_all() if cur.description else pd.DataFrame()

    def execute(self, sql: str, params: Sequence[Any] | None = None) -> None:
        with self.connect() as conn:
            conn.cursor().execute(sql, params)

    def describe(self) -> str:
        return f"Snowflake {self.cfg.sf_account}/{self.cfg.sf_database}.{self.cfg.sf_schema}"


def get_warehouse(cfg: WarehouseConfig | None = None):
    """Return the warehouse adapter named by ``WAREHOUSE_BACKEND``."""
    cfg = cfg or WAREHOUSE
    backend = cfg.backend.lower()

    if backend == "postgres":
        return PostgresWarehouse(cfg)
    if backend == "snowflake":
        return SnowflakeWarehouse(cfg)
    raise ValueError(
        f"unknown WAREHOUSE_BACKEND {cfg.backend!r}; expected 'postgres' or 'snowflake'"
    )
