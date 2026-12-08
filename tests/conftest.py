"""Shared fixtures.

Every test runs against the ``local`` storage backend in a tmp directory, so
the suite needs neither Docker nor network access.
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

os.environ.setdefault("STORAGE_BACKEND", "local")


@pytest.fixture()
def lake(tmp_path, monkeypatch):
    """A fresh, isolated lake for one test."""
    monkeypatch.setenv("STORAGE_BACKEND", "local")
    monkeypatch.setenv("LOCAL_LAKE_ROOT", str(tmp_path / "lake"))

    from src.config import StorageConfig
    from src.storage import LocalStorage

    storage = LocalStorage(StorageConfig(backend="local"), root=str(tmp_path / "lake"))
    storage.ensure_bucket()
    return storage


@pytest.fixture()
def small_config():
    """A generator config small enough to keep the suite fast."""
    from src.config import GeneratorConfig

    return GeneratorConfig(customer_pool=400, products=120, orders_per_day=300, seed=7)


#: Partition every test generates unless it says otherwise.
INGEST_DATE = "2024-09-17"


@pytest.fixture()
def ingest_date() -> str:
    return INGEST_DATE


@pytest.fixture()
def frames(small_config, ingest_date):
    """The six source feeds for one partition."""
    from src.generate_source_data import build_all

    return build_all(ingest_date, small_config)


@pytest.fixture()
def clean_customers() -> pd.DataFrame:
    """A tiny, deliberately valid customers frame."""
    return pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3"],
            "email": ["a@x.com", "b@x.com", "c@x.com"],
            "full_name": ["A", "B", "C"],
            "country": ["US", "CA", "GB"],
            "signup_date": pd.to_datetime(["2023-01-01", "2023-02-01", "2023-03-01"]),
            "marketing_opt_in": [True, False, True],
            "lifetime_value_tier": ["gold", "bronze", "silver"],
        }
    )
