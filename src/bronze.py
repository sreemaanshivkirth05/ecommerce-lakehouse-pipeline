"""Bronze layer: land the raw feed unchanged, plus ingestion lineage.

Bronze deliberately applies no business logic and no casting. Its job is to be
a faithful, replayable copy of what the source actually sent, so that a bug in
Silver or Gold can be fixed by reprocessing rather than by re-extracting from a
source system that may no longer hold the same data.

The only columns added are lineage metadata, prefixed with ``_`` so they never
collide with a source column.
"""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from src.config import BRONZE, SOURCE_DATASETS, layer_key, raw_key
from src.storage import Storage

log = logging.getLogger(__name__)

LINEAGE_COLUMNS = ("_ingested_at", "_ingest_date", "_source_key", "_source_dataset")


def add_lineage(frame: pd.DataFrame, dataset: str, ingest_date: str, source_key: str) -> pd.DataFrame:
    out = frame.copy()
    out["_ingested_at"] = pd.Timestamp(dt.datetime.now(dt.UTC)).tz_localize(None)
    out["_ingest_date"] = ingest_date
    out["_source_key"] = source_key
    out["_source_dataset"] = dataset
    return out


def ingest_dataset(storage: Storage, dataset: str, ingest_date: str) -> pd.DataFrame:
    """Copy one raw file into Bronze with lineage attached."""
    source = raw_key(dataset, ingest_date)
    if not storage.exists(source):
        raise FileNotFoundError(
            f"no raw file for {dataset} at {source}; run src.generate_source_data first"
        )

    frame = storage.read_parquet(source)
    bronze = add_lineage(frame, dataset, ingest_date, source)
    storage.write_parquet(bronze, layer_key(BRONZE, dataset, ingest_date))

    log.info("bronze %-12s %7d rows", dataset, len(bronze))
    return bronze


def run(storage: Storage, ingest_date: str) -> dict[str, pd.DataFrame]:
    """Promote every source dataset from raw into Bronze."""
    out: dict[str, pd.DataFrame] = {}
    for dataset in SOURCE_DATASETS:
        out[dataset] = ingest_dataset(storage, dataset, ingest_date)

    total = sum(len(f) for f in out.values())
    log.info("bronze complete: %d rows across %d datasets", total, len(out))
    return out
