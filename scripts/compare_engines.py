"""Compare the Gold engines on peak memory, each in its own process.

Peak RSS is a high-water mark for the whole process, so measuring both engines
in one process attributes the first engine's allocations to the second. Each
run here is a fresh subprocess doing exactly one thing.

The comparison is deliberately gold-only, from Parquet already on disk: that is
the stage the engines differ in. The pandas engine needs every Silver partition
resident as a DataFrame before it can join; the DuckDB engine streams the same
files and holds only the two small dimensions.

    python -m scripts.compare_engines --scale 250000
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

WORKER = r"""
import json, resource, sys, logging
logging.disable(logging.WARNING)
import pandas as pd
from src import gold
from src.config import SILVER, SOURCE_DATASETS, StorageConfig, layer_key
from src.storage import LocalStorage

root, engine, ingest_date = sys.argv[1], sys.argv[2], sys.argv[3]
storage = LocalStorage(StorageConfig(backend="local"), root=root)

if engine.startswith("duckdb"):
    # Only the two small dimensions need to be resident.
    needed = ("customers", "products")
else:
    needed = SOURCE_DATASETS

silver = {
    d: storage.read_parquet(layer_key(SILVER, d, ingest_date)) for d in needed
}
if engine.startswith("duckdb"):
    for d in SOURCE_DATASETS:
        silver.setdefault(d, pd.DataFrame())

import time
start = time.perf_counter()
if engine == "duckdb-stream":
    from src import gold_duckdb
    counts = gold_duckdb.run_streaming(storage, silver, ingest_date)
else:
    models = gold.run(storage, silver, ingest_date, engine=engine)
    counts = {k: len(v) for k, v in models.items()}
elapsed = time.perf_counter() - start

print(json.dumps({
    "engine": engine,
    "seconds": round(elapsed, 3),
    "peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    "fct_orders": counts["fct_orders"],
    "fct_order_items": counts["fct_order_items"],
}))
"""

INGEST_DATE = "2024-09-17"


PREPARE_WORKER = r"""
import sys, logging
logging.disable(logging.WARNING)
from src import bronze, silver
from src.config import GeneratorConfig, StorageConfig
from src.generate_source_data import land
from src.storage import LocalStorage

root, scale, ingest_date = sys.argv[1], int(sys.argv[2]), sys.argv[3]
storage = LocalStorage(StorageConfig(backend="local"), root=root)
storage.ensure_bucket()
cfg = GeneratorConfig(
    customer_pool=max(2_000, scale // 2), products=2_000, orders_per_day=scale
)
rows = land(storage, ingest_date, cfg)
bronze_frames = bronze.run(storage, ingest_date)
silver.run(storage, bronze_frames, ingest_date, enforce=False)
print(rows)
"""


def _run_worker(script: Path, args: list[str]) -> subprocess.CompletedProcess:
    """Run a worker in a fresh process.

    Every measured step runs in its own subprocess, and the parent does no
    heavy work at all. ru_maxrss is a high-water mark, and a forked child
    inherits the parent's — so building the data in the parent made all three
    engines report the parent's peak and look identical. They were not; the
    measurement was.
    """
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root), "STORAGE_BACKEND": "local"}
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        cwd=repo_root,
        env=env,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Gold engines on memory.")
    parser.add_argument("--scale", type=int, default=250_000)
    args = parser.parse_args()

    import logging

    logging.disable(logging.WARNING)

    root = Path(tempfile.mkdtemp(prefix="engine-cmp-"))
    prep = root / "prepare.py"
    prep.write_text(PREPARE_WORKER)
    worker = root / "worker.py"
    worker.write_text(WORKER)

    print(f"preparing {args.scale:,} orders/partition ...", flush=True)
    proc = _run_worker(prep, [str(root), str(args.scale), INGEST_DATE])
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        return
    source_rows = int(proc.stdout.strip().splitlines()[-1])
    print(f"  {source_rows:,} source rows on disk\n")

    results = []
    for engine in ("pandas", "duckdb", "duckdb-stream"):
        proc = _run_worker(worker, [str(root), engine, INGEST_DATE])
        if proc.returncode != 0:
            print(f"{engine} failed:\n{proc.stderr[-2000:]}")
            continue
        results.append(json.loads(proc.stdout.strip().splitlines()[-1]))

    print(f"  {'engine':<10} {'seconds':>9} {'peak RSS':>11} {'fct_orders':>12} {'items':>10}")
    for r in results:
        print(
            f"  {r['engine']:<10} {r['seconds']:>9.3f} {r['peak_mb']:>9,.0f} MB "
            f"{r['fct_orders']:>12,} {r['fct_order_items']:>10,}"
        )

    if results:
        base = results[0]
        print()
        for r in results[1:]:
            mem = 100 * (r["peak_mb"] / base["peak_mb"] - 1)
            wall = 100 * (r["seconds"] / base["seconds"] - 1)
            print(f"  {r['engine']:<14} vs pandas: memory {mem:+.0f}%, wall clock {wall:+.0f}%")

    import shutil

    shutil.rmtree(root, ignore_errors=True)
    print(f"\n(peak RSS of this process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:,.0f} MB)")


if __name__ == "__main__":
    main()
