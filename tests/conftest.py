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

    return GeneratorConfig(customers=400, products=120, orders=900, seed=7)


@pytest.fixture()
def frames(small_config):
    """The six source feeds, generated once per test."""
    from src.generate_source_data import build_all

    return build_all(small_config)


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
