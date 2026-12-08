"""Object-storage adapter for the lake.

Three backends share one interface:

* ``s3``    - AWS S3 via boto3
* ``minio`` - MinIO via boto3 against a custom endpoint (the local stack)
* ``local`` - a plain directory tree, used by the test suite and CI so neither
              a container nor network access is required to exercise the
              pipeline logic

Everything above this module reads and writes ``pandas`` frames by key and does
not know which backend is in play.
"""

from __future__ import annotations

import io
import logging
import os
import shutil
from pathlib import Path
from typing import Protocol

import pandas as pd

from src.config import STORAGE, StorageConfig

log = logging.getLogger(__name__)


class Storage(Protocol):
    """Minimal object-store surface the pipeline depends on."""

    def ensure_bucket(self) -> None: ...
    def write_parquet(self, frame: pd.DataFrame, key: str) -> None: ...
    def read_parquet(self, key: str) -> pd.DataFrame: ...
    def exists(self, key: str) -> bool: ...
    def list_keys(self, prefix: str) -> list[str]: ...
    def describe(self) -> str: ...


class S3Storage:
    """boto3-backed store. Serves both AWS S3 and MinIO.

    The only difference between the two is ``endpoint_url`` and path-style
    addressing, so one implementation covers the local stack and the cloud
    deployment without the pipeline code branching.
    """

    def __init__(self, cfg: StorageConfig):
        import boto3
        from botocore.client import Config as BotoConfig

        self.cfg = cfg
        client_kwargs = {
            "aws_access_key_id": cfg.access_key,
            "aws_secret_access_key": cfg.secret_key,
            "region_name": cfg.region,
        }
        if not cfg.is_aws:
            # MinIO needs an explicit endpoint and path-style addressing.
            client_kwargs["endpoint_url"] = cfg.endpoint_url
            client_kwargs["config"] = BotoConfig(s3={"addressing_style": "path"})

        self.client = boto3.client("s3", **client_kwargs)

    def ensure_bucket(self) -> None:
        from botocore.exceptions import ClientError

        try:
            self.client.head_bucket(Bucket=self.cfg.bucket)
        except ClientError:
            log.info("creating bucket %s", self.cfg.bucket)
            if self.cfg.region == "us-east-1":
                self.client.create_bucket(Bucket=self.cfg.bucket)
            else:
                self.client.create_bucket(
                    Bucket=self.cfg.bucket,
                    CreateBucketConfiguration={"LocationConstraint": self.cfg.region},
                )

    def write_parquet(self, frame: pd.DataFrame, key: str) -> None:
        buffer = io.BytesIO()
        frame.to_parquet(buffer, index=False, engine="pyarrow")
        buffer.seek(0)
        self.client.put_object(Bucket=self.cfg.bucket, Key=key, Body=buffer.getvalue())
        log.debug("wrote s3://%s/%s (%d rows)", self.cfg.bucket, key, len(frame))

    def read_parquet(self, key: str) -> pd.DataFrame:
        obj = self.client.get_object(Bucket=self.cfg.bucket, Key=key)
        return pd.read_parquet(io.BytesIO(obj["Body"].read()), engine="pyarrow")

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self.client.head_object(Bucket=self.cfg.bucket, Key=key)
            return True
        except ClientError:
            return False

    def list_keys(self, prefix: str) -> list[str]:
        paginator = self.client.get_paginator("list_objects_v2")
        keys: list[str] = []
        for page in paginator.paginate(Bucket=self.cfg.bucket, Prefix=prefix):
            keys.extend(item["Key"] for item in page.get("Contents", []))
        return keys

    def describe(self) -> str:
        target = "AWS S3" if self.cfg.is_aws else f"MinIO ({self.cfg.endpoint_url})"
        return f"{target} bucket={self.cfg.bucket}"


class LocalStorage:
    """Directory-backed store with S3-style keys, for tests and CI."""

    def __init__(self, cfg: StorageConfig, root: str | None = None):
        self.cfg = cfg
        self.root = Path(root or os.environ.get("LOCAL_LAKE_ROOT", "./.lake")).resolve()

    def _path(self, key: str) -> Path:
        return self.root / self.cfg.bucket / key

    def ensure_bucket(self) -> None:
        (self.root / self.cfg.bucket).mkdir(parents=True, exist_ok=True)

    def write_parquet(self, frame: pd.DataFrame, key: str) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path, index=False, engine="pyarrow")
        log.debug("wrote %s (%d rows)", path, len(frame))

    def read_parquet(self, key: str) -> pd.DataFrame:
        return pd.read_parquet(self._path(key), engine="pyarrow")

    def exists(self, key: str) -> bool:
        return self._path(key).exists()

    def list_keys(self, prefix: str) -> list[str]:
        base = self.root / self.cfg.bucket
        if not base.exists():
            return []
        return sorted(
            str(p.relative_to(base))
            for p in base.rglob("*")
            if p.is_file() and str(p.relative_to(base)).startswith(prefix)
        )

    def purge(self) -> None:
        shutil.rmtree(self.root / self.cfg.bucket, ignore_errors=True)

    def describe(self) -> str:
        return f"local filesystem {self.root / self.cfg.bucket}"


def get_storage(cfg: StorageConfig | None = None) -> Storage:
    """Return the storage adapter named by ``STORAGE_BACKEND``."""
    cfg = cfg or STORAGE
    backend = cfg.backend.lower()

    if backend == "local":
        return LocalStorage(cfg)
    if backend in {"s3", "minio"}:
        return S3Storage(cfg)
    raise ValueError(
        f"unknown STORAGE_BACKEND {cfg.backend!r}; expected 's3', 'minio' or 'local'"
    )
