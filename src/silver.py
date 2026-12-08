"""Silver layer: conform, validate, quarantine.

Silver is where the feed becomes trustworthy. For each dataset it:

1. casts every column to the type its contract declares,
2. runs the full check suite from ``src.quality.checks``,
3. splits rows into clean and quarantined,
4. writes the clean frame to Silver and the rejects to a parallel path,
5. fails the run if too large a share of the feed had to be quarantined.

Order matters. Parents are processed before children so that referential
integrity is evaluated against *conformed* parents rather than raw ones -
otherwise a parent row that was itself quarantined would still satisfy the
child's foreign key, and the orphan would reach Gold.

On the failure policy
---------------------
Individual ERROR-severity findings are not, by themselves, a reason to fail the
run: the offending rows are quarantined, and a feed that carries a handful of
bad rows every night is normal. What is *not* normal is the share of bad rows
changing. So the gate is the quarantine rate against
:data:`MAX_QUARANTINE_RATE`, and the per-check findings are the detail that
tells an on-call engineer which rule moved.

The one exception is the post-Silver revenue assertion. By the time data has
reached the clean layer, every line total must reconcile; if one does not, the
quarantine logic itself is broken, and that is always fatal.
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from src.config import SILVER, layer_key
from src.quality.checks import (
    ERROR,
    CheckResult,
    QualityReport,
    quarantine,
    revenue_mismatch_mask,
    revenue_reconciliation,
    run_contract_checks,
)
from src.quality.contracts import Contract, get_contract
from src.storage import Storage

log = logging.getLogger(__name__)

#: Parents first; order_items depends on both orders and products.
PROCESS_ORDER = ("customers", "products", "orders", "order_items", "payments", "reviews")

#: Which conformed parents each child validates against.
PARENT_MAP = {
    "orders": ("customers",),
    "order_items": ("orders", "products"),
    "payments": ("orders",),
    "reviews": ("orders", "products"),
}

#: Share of a feed that may be quarantined before the run is considered failed.
#:
#: 8% leaves headroom over the ~4.5% that child datasets reach normally. Orphan
#: rejection cascades - quarantining an order also orphans its line items and
#: its payment - so children always quarantine a multiple of what their parents
#: do, and a threshold tight enough to fit them would fire on ordinary noise.
MAX_QUARANTINE_RATE = float(os.environ.get("MAX_QUARANTINE_RATE", "0.08"))


def _quarantine_key(dataset: str, ingest_date: str) -> str:
    return f"quarantine/{dataset}/ingest_date={ingest_date}/data.parquet"


def cast_to_contract(frame: pd.DataFrame, contract: Contract) -> pd.DataFrame:
    """Coerce declared columns to their contract types.

    Values that cannot be coerced become null, which the NOT NULL check then
    catches. That is deliberate: a price of ``"$42.00"`` should become 42.0, and
    a price of ``"unknown"`` should become a visible null rather than a silent
    string sitting in a numeric column.
    """
    out = frame.copy()

    for column, expected in contract.required_columns.items():
        if column not in out.columns:
            continue
        series = out[column]

        if expected in {"int", "float"}:
            cleaned = series
            # Checked by kind, not by `dtype == object`: pandas 3 infers a
            # dedicated `str` dtype for text columns, so an object comparison
            # silently skips the repair and the rows get quarantined as nulls.
            if not pd.api.types.is_numeric_dtype(series):
                # Strip currency symbols and separators before coercing.
                cleaned = (
                    series.astype(str)
                    .str.replace(r"[$,€£\s]", "", regex=True)
                    .replace({"None": None, "nan": None, "NaT": None, "": None})
                )
            numeric = pd.to_numeric(cleaned, errors="coerce")
            out[column] = (
                numeric.round().astype("Int64") if expected == "int"
                else numeric.astype("float64")
            )

        elif expected == "datetime":
            out[column] = pd.to_datetime(series, errors="coerce")

        elif expected == "bool":
            if not pd.api.types.is_bool_dtype(series):
                out[column] = series.map(
                    {
                        # `True` and `1` hash identically in Python, so the
                        # integer forms are already covered by these two keys.
                        True: True, False: False,
                        "true": True, "false": False,
                        "True": True, "False": False,
                        "1": True, "0": False,
                    }
                ).astype("boolean")
            else:
                out[column] = series.astype("boolean")

        else:
            out[column] = series.astype("string")

    return out


def _business_quarantine(
    dataset: str, frame: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dataset-specific rules that no column contract can express."""
    if dataset != "order_items" or frame.empty:
        return frame, frame.iloc[0:0].copy()

    bad = revenue_mismatch_mask(frame).reindex(frame.index, fill_value=False)
    rejected = frame.loc[bad].copy()
    if len(rejected):
        rejected["quarantine_reason"] = "revenue_mismatch"
    return frame.loc[~bad].copy(), rejected


def process_dataset(
    storage: Storage,
    dataset: str,
    bronze: pd.DataFrame,
    ingest_date: str,
    parents: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, QualityReport]:
    contract = get_contract(dataset)

    conformed = cast_to_contract(bronze, contract)
    relevant_parents = {
        name: parents[name] for name in PARENT_MAP.get(dataset, ()) if name in parents
    }

    report = run_contract_checks(conformed, contract, relevant_parents)

    clean, rejected = quarantine(conformed, contract, relevant_parents)
    clean, business_rejects = _business_quarantine(dataset, clean)
    if len(business_rejects):
        rejected = pd.concat([rejected, business_rejects], ignore_index=True)

    quarantined = len(rejected)
    rate = quarantined / len(conformed) if len(conformed) else 0.0

    report.add(
        CheckResult(
            dataset=dataset,
            check="quarantine_rate",
            column=None,
            passed=rate <= MAX_QUARANTINE_RATE,
            severity=ERROR,
            failed_rows=quarantined,
            total_rows=len(conformed),
            detail=(
                f"{rate:.2%} of rows quarantined "
                f"(threshold {MAX_QUARANTINE_RATE:.2%})"
            ),
        )
    )

    storage.write_parquet(clean, layer_key(SILVER, dataset, ingest_date))
    if quarantined:
        storage.write_parquet(rejected, _quarantine_key(dataset, ingest_date))
        log.warning(
            "silver %-12s quarantined %d of %d rows (%.2f%%)",
            dataset, quarantined, len(conformed), 100 * rate,
        )

    log.info("silver %-12s %7d clean rows", dataset, len(clean))
    return clean, report


def gate(reports: list[QualityReport]) -> None:
    """Fail the run only on findings the pipeline cannot absorb.

    Quarantining is the normal response to bad rows, so a tripped contract rule
    is informational. The two conditions that stop a run are a quarantine rate
    above threshold, and a missing column, which means a downstream model is
    about to reference something that is not there.
    """
    blocking: list[CheckResult] = []
    for report in reports:
        for result in report.results:
            if result.passed:
                continue
            if result.check in {"quarantine_rate", "revenue_line_total"}:
                blocking.append(result)
            elif result.check == "schema_drift" and result.severity == ERROR:
                blocking.append(result)

    if blocking:
        lines = "\n".join(f"  {r}  {r.detail}" for r in blocking)
        from src.quality.checks import DataQualityError

        raise DataQualityError(
            f"{len(blocking)} blocking quality failure(s):\n{lines}"
        )


def run(
    storage: Storage,
    bronze_frames: dict[str, pd.DataFrame],
    ingest_date: str,
    enforce: bool = True,
) -> tuple[dict[str, pd.DataFrame], list[QualityReport]]:
    """Conform and validate every dataset.

    Every dataset is processed before any gate is applied, so one run surfaces
    every problem at once rather than stopping at the first.
    """
    silver: dict[str, pd.DataFrame] = {}
    reports: list[QualityReport] = []

    for dataset in PROCESS_ORDER:
        if dataset not in bronze_frames:
            continue
        clean, report = process_dataset(
            storage, dataset, bronze_frames[dataset], ingest_date, silver
        )
        silver[dataset] = clean
        reports.append(report)

    # Cross-dataset business rules, asserted against the clean layer.
    if {"order_items", "payments", "orders"} <= silver.keys():
        revenue_report = QualityReport(dataset="revenue_reconciliation")
        revenue_report.extend(
            revenue_reconciliation(
                silver["order_items"], silver["payments"], silver["orders"]
            )
        )
        log.info(revenue_report.summary())
        reports.append(revenue_report)

    if enforce:
        gate(reports)

    total = sum(len(f) for f in silver.values())
    log.info("silver complete: %d clean rows across %d datasets", total, len(silver))
    return silver, reports
