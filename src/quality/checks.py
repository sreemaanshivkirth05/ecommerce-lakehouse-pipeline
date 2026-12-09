"""Data-quality gates run between Bronze and Silver.

Six families of check, each returning a :class:`CheckResult` rather than raising,
so a single run reports every problem it found instead of stopping at the first:

======================  =========================================================
check                   what it catches
======================  =========================================================
null_checks             nulls in columns the contract marks NOT NULL
duplicate_checks        repeated primary keys
type_checks             values that will not coerce to the declared type
range_checks            values outside a declared domain (rating 0 or 11)
referential_integrity   foreign keys with no matching parent row
revenue_reconciliation  line_total that disagrees with quantity * unit_price,
                        and payments that disagree with their order total
schema_drift            columns that appeared or vanished versus the contract
======================  =========================================================

Severity decides what the orchestrator does:

* ``ERROR`` - the run fails. Reserved for conditions that would corrupt a
  downstream metric if they were allowed through.
* ``WARN``  - recorded, rows quarantined where applicable, run continues.

Drift is a WARN by design: a new upstream column is not a reason to stop a
nightly load, but it is a reason for someone to look.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pandas as pd

from src.quality.contracts import Contract

log = logging.getLogger(__name__)

ERROR = "ERROR"
WARN = "WARN"


@dataclass
class CheckResult:
    dataset: str
    check: str
    column: str | None
    passed: bool
    severity: str
    failed_rows: int
    total_rows: int
    detail: str = ""

    @property
    def failure_rate(self) -> float:
        return self.failed_rows / self.total_rows if self.total_rows else 0.0

    def as_dict(self) -> dict:
        # "check" and "column" are reserved words in most SQL dialects, so the
        # persisted names differ from the attribute names on purpose.
        return {
            "dataset": self.dataset,
            "check_name": self.check,
            "column_name": self.column,
            "passed": self.passed,
            "severity": self.severity,
            "failed_rows": self.failed_rows,
            "total_rows": self.total_rows,
            "failure_rate": round(self.failure_rate, 6),
            "detail": self.detail,
        }

    def __str__(self) -> str:
        status = "PASS" if self.passed else f"{self.severity}"
        target = f"{self.dataset}.{self.column}" if self.column else self.dataset
        return f"[{status:5}] {self.check:<24} {target:<34} {self.failed_rows}/{self.total_rows}"


@dataclass
class QualityReport:
    dataset: str
    results: list[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult) -> None:
        self.results.append(result)

    def extend(self, results: Sequence[CheckResult]) -> None:
        self.results.extend(results)

    @property
    def errors(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity == ERROR]

    @property
    def warnings(self) -> list[CheckResult]:
        return [r for r in self.results if not r.passed and r.severity == WARN]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([r.as_dict() for r in self.results])

    def summary(self) -> str:
        passed = sum(1 for r in self.results if r.passed)
        return (
            f"{self.dataset}: {passed}/{len(self.results)} checks passed, "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"
        )

    def raise_for_errors(self) -> None:
        if self.ok:
            return
        lines = "\n".join(f"  {r}" for r in self.errors)
        raise DataQualityError(
            f"{len(self.errors)} blocking quality failure(s) in {self.dataset}:\n{lines}"
        )


class DataQualityError(RuntimeError):
    """Raised when a check marked ERROR fails."""


# --------------------------------------------------------------------------
# Individual check families
# --------------------------------------------------------------------------

def null_checks(frame: pd.DataFrame, contract: Contract) -> list[CheckResult]:
    results = []
    for column in contract.not_null:
        if column not in frame.columns:
            continue
        failed = int(frame[column].isna().sum())
        results.append(
            CheckResult(
                dataset=contract.dataset,
                check="not_null",
                column=column,
                passed=failed == 0,
                severity=ERROR,
                failed_rows=failed,
                total_rows=len(frame),
                detail=f"{failed} null(s) in NOT NULL column",
            )
        )
    return results


def duplicate_checks(frame: pd.DataFrame, contract: Contract) -> list[CheckResult]:
    keys = [c for c in contract.primary_key if c in frame.columns]
    if not keys:
        return []
    failed = int(frame.duplicated(subset=keys, keep=False).sum())
    return [
        CheckResult(
            dataset=contract.dataset,
            check="unique_primary_key",
            column="+".join(keys),
            passed=failed == 0,
            severity=ERROR,
            failed_rows=failed,
            total_rows=len(frame),
            detail=f"{failed} row(s) share a primary key",
        )
    ]


def _coercible(series: pd.Series, expected: str) -> pd.Series:
    """Boolean mask of values that will NOT coerce to ``expected``."""
    non_null = series.notna()

    if expected in {"int", "float"}:
        coerced = pd.to_numeric(series, errors="coerce")
        bad = non_null & coerced.isna()
        if expected == "int":
            whole = coerced.notna() & (coerced % 1 != 0)
            bad = bad | whole
        return bad

    if expected == "datetime":
        coerced = pd.to_datetime(series, errors="coerce")
        return non_null & coerced.isna()

    if expected == "bool":
        allowed = {True, False, "true", "false", "True", "False", "0", "1"}
        return non_null & ~series.isin(allowed)

    # Strings accept anything that is not null.
    return pd.Series(False, index=series.index)


def type_checks(frame: pd.DataFrame, contract: Contract) -> list[CheckResult]:
    results = []
    for column, expected in contract.required_columns.items():
        if column not in frame.columns:
            continue
        bad = _coercible(frame[column], expected)
        failed = int(bad.sum())
        results.append(
            CheckResult(
                dataset=contract.dataset,
                check="type_conformance",
                column=column,
                passed=failed == 0,
                # Type problems are repaired by the Silver cast, so they are a
                # warning here; the cast failing is what would be an error.
                severity=WARN,
                failed_rows=failed,
                total_rows=len(frame),
                detail=f"{failed} value(s) do not conform to {expected}",
            )
        )
    return results


def range_checks(frame: pd.DataFrame, contract: Contract) -> list[CheckResult]:
    results = []
    for column, (low, high) in contract.ranges.items():
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        bad = values.notna() & ((values < low) | (values > high))
        failed = int(bad.sum())
        results.append(
            CheckResult(
                dataset=contract.dataset,
                check="value_range",
                column=column,
                passed=failed == 0,
                severity=ERROR,
                failed_rows=failed,
                total_rows=len(frame),
                detail=f"{failed} value(s) outside [{low}, {high}]",
            )
        )
    return results


def _orphan_mask(frame: pd.DataFrame, column: str, parent: pd.DataFrame, parent_column: str):
    """Rows whose foreign key has no match in the parent.

    ``isin`` against the parent Series directly, not against a Python ``set``.
    Building the set costs a full pass in interpreted Python and then throws
    the result away each time it is needed; handing pandas the column lets it
    build the hash table in C. On the six feeds this was the single largest
    cost in the Silver stage.
    """
    child = frame[column]
    return child.notna() & ~child.isin(parent[parent_column].dropna())


def referential_integrity_checks(
    frame: pd.DataFrame,
    contract: Contract,
    parents: Mapping[str, pd.DataFrame],
) -> list[CheckResult]:
    results = []
    for fk in contract.foreign_keys:
        if fk.column not in frame.columns:
            continue
        parent = parents.get(fk.references_dataset)
        if parent is None or fk.references_column not in parent.columns:
            log.warning(
                "skipping FK %s.%s -> %s.%s: parent not available",
                contract.dataset, fk.column, fk.references_dataset, fk.references_column,
            )
            continue

        bad = _orphan_mask(frame, fk.column, parent, fk.references_column)
        failed = int(bad.sum())
        results.append(
            CheckResult(
                dataset=contract.dataset,
                check="referential_integrity",
                column=fk.column,
                passed=failed == 0,
                severity=ERROR,
                failed_rows=failed,
                total_rows=len(frame),
                detail=(
                    f"{failed} value(s) with no match in "
                    f"{fk.references_dataset}.{fk.references_column}"
                ),
            )
        )
    return results


def schema_drift_check(frame: pd.DataFrame, contract: Contract) -> CheckResult:
    """Compare observed columns against the contract.

    Missing columns are an error (downstream models reference them); unexpected
    new columns are a warning (the feed widened and someone should decide
    whether to adopt the column).
    """
    observed = set(map(str, frame.columns))
    declared = set(contract.columns)

    missing = sorted(declared - observed)
    added = sorted(observed - declared)

    severity = ERROR if missing else WARN
    detail_parts = []
    if missing:
        detail_parts.append(f"missing: {', '.join(missing)}")
    if added:
        detail_parts.append(f"unexpected: {', '.join(added)}")

    return CheckResult(
        dataset=contract.dataset,
        check="schema_drift",
        column=None,
        passed=not missing and not added,
        severity=severity,
        failed_rows=len(missing) + len(added),
        total_rows=len(declared),
        detail="; ".join(detail_parts) or "schema matches contract",
    )


def revenue_mismatch_mask(order_items: pd.DataFrame, tolerance: float = 0.01) -> pd.Series:
    """Rows whose ``line_total`` disagrees with ``quantity * unit_price``.

    Exposed separately from :func:`revenue_reconciliation` so Silver can
    quarantine these rows, leaving the reconciliation check to act as a
    post-condition assertion on what actually reached the clean layer.
    """
    quantity = pd.to_numeric(order_items.get("quantity"), errors="coerce")
    unit_price = pd.to_numeric(order_items.get("unit_price"), errors="coerce")
    line_total = pd.to_numeric(order_items.get("line_total"), errors="coerce")

    expected = quantity * unit_price
    comparable = expected.notna() & line_total.notna()
    return comparable & ((line_total - expected).abs() > tolerance)


def revenue_reconciliation(
    order_items: pd.DataFrame,
    payments: pd.DataFrame | None = None,
    orders: pd.DataFrame | None = None,
    tolerance: float = 0.01,
) -> list[CheckResult]:
    """Business-logic checks that no column-level rule would catch.

    1. Every line's ``line_total`` must equal ``quantity * unit_price``.
    2. Each captured payment must equal its order total net of discount.

    These are the checks that stop a revenue dashboard being quietly wrong.
    """
    results: list[CheckResult] = []

    quantity = pd.to_numeric(order_items.get("quantity"), errors="coerce")
    unit_price = pd.to_numeric(order_items.get("unit_price"), errors="coerce")
    line_total = pd.to_numeric(order_items.get("line_total"), errors="coerce")

    expected = quantity * unit_price
    comparable = expected.notna() & line_total.notna()
    mismatch = comparable & ((line_total - expected).abs() > tolerance)
    failed = int(mismatch.sum())

    results.append(
        CheckResult(
            dataset="order_items",
            check="revenue_line_total",
            column="line_total",
            passed=failed == 0,
            severity=ERROR,
            failed_rows=failed,
            total_rows=len(order_items),
            detail=f"{failed} line(s) where line_total != quantity * unit_price",
        )
    )

    if payments is None or orders is None:
        return results

    order_totals = (
        order_items.assign(_line=line_total)
        .groupby("order_id", as_index=False)["_line"]
        .sum()
        .rename(columns={"_line": "order_total"})
    )
    discounts = orders[["order_id", "discount_amount"]].copy()
    discounts["discount_amount"] = pd.to_numeric(
        discounts["discount_amount"], errors="coerce"
    ).fillna(0.0)

    captured = payments[payments["status"].astype(str).str.lower() == "captured"].copy()
    captured["amount"] = pd.to_numeric(captured["amount"], errors="coerce")

    merged = (
        captured.merge(order_totals, on="order_id", how="inner")
        .merge(discounts, on="order_id", how="left")
    )
    merged["expected_amount"] = (
        merged["order_total"] - merged["discount_amount"].fillna(0.0)
    ).clip(lower=0)

    comparable = merged["amount"].notna() & merged["expected_amount"].notna()
    mismatch = comparable & (
        (merged["amount"] - merged["expected_amount"]).abs() > tolerance
    )
    failed = int(mismatch.sum())

    results.append(
        CheckResult(
            dataset="payments",
            check="revenue_payment_match",
            column="amount",
            passed=failed == 0,
            # Partial captures and split payments are legitimate in many shops,
            # so a mismatch here is surfaced rather than fatal.
            severity=WARN,
            failed_rows=failed,
            total_rows=len(merged),
            detail=f"{failed} captured payment(s) differ from order total net of discount",
        )
    )

    return results


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def run_contract_checks(
    frame: pd.DataFrame,
    contract: Contract,
    parents: Mapping[str, pd.DataFrame] | None = None,
) -> QualityReport:
    """Run every contract-driven check for one dataset."""
    report = QualityReport(dataset=contract.dataset)

    report.add(schema_drift_check(frame, contract))
    report.extend(null_checks(frame, contract))
    report.extend(duplicate_checks(frame, contract))
    report.extend(type_checks(frame, contract))
    report.extend(range_checks(frame, contract))
    if parents:
        report.extend(referential_integrity_checks(frame, contract, parents))

    log.info(report.summary())
    return report


def quarantine(
    frame: pd.DataFrame,
    contract: Contract,
    parents: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a frame into (clean, quarantined) by the contract's hard rules.

    Rows are quarantined rather than dropped so the volume of rejected data is
    itself observable; a feed that suddenly quarantines 30% of its rows is a
    signal, and silently dropping them would hide it.
    """
    bad = pd.Series(False, index=frame.index)
    reasons = pd.Series("", index=frame.index, dtype=object)

    def mark(mask: pd.Series, reason: str) -> None:
        nonlocal bad, reasons
        mask = mask.reindex(frame.index, fill_value=False)
        reasons = reasons.where(~(mask & (reasons == "")), reason)
        bad = bad | mask

    for column in contract.not_null:
        if column in frame.columns:
            mark(frame[column].isna(), f"null_{column}")

    keys = [c for c in contract.primary_key if c in frame.columns]
    if keys:
        mark(frame.duplicated(subset=keys, keep="first"), "duplicate_primary_key")

    for column, (low, high) in contract.ranges.items():
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            mark(values.notna() & ((values < low) | (values > high)), f"out_of_range_{column}")

    if parents:
        for fk in contract.foreign_keys:
            parent = parents.get(fk.references_dataset)
            if fk.column in frame.columns and parent is not None:
                mark(
                    _orphan_mask(frame, fk.column, parent, fk.references_column),
                    f"orphan_{fk.column}",
                )

    clean = frame.loc[~bad].copy()
    rejected = frame.loc[bad].copy()
    if len(rejected):
        rejected["quarantine_reason"] = reasons.loc[bad]

    return clean, rejected


def evaluate(
    frame: pd.DataFrame,
    contract: Contract,
    parents: Mapping[str, pd.DataFrame] | None = None,
) -> tuple[QualityReport, pd.DataFrame, pd.DataFrame]:
    """Check and split in one pass.

    ``run_contract_checks`` followed by ``quarantine`` evaluates every rule
    twice — the foreign-key scan in particular, which was the most expensive
    thing in the Silver stage. The masks are the same both times, so this
    computes each once, builds the report from it, and reuses it to split the
    frame.

    The two older functions remain: they are the readable, single-purpose form
    and the tests exercise the rules through them. This is the path the
    pipeline takes.
    """
    report = QualityReport(dataset=contract.dataset)
    report.add(schema_drift_check(frame, contract))

    total = len(frame)
    bad = pd.Series(False, index=frame.index)
    reasons = pd.Series("", index=frame.index, dtype=object)

    def record(mask: pd.Series, reason: str) -> None:
        nonlocal bad, reasons
        mask = mask.reindex(frame.index, fill_value=False)
        reasons = reasons.where(~(mask & (reasons == "")), reason)
        bad = bad | mask

    # NOT NULL
    for column in contract.not_null:
        if column not in frame.columns:
            continue
        mask = frame[column].isna()
        failed = int(mask.sum())
        report.add(
            CheckResult(
                dataset=contract.dataset, check="not_null", column=column,
                passed=failed == 0, severity=ERROR, failed_rows=failed,
                total_rows=total, detail=f"{failed} null(s) in NOT NULL column",
            )
        )
        record(mask, f"null_{column}")

    # Primary key uniqueness. The report counts every copy; the split keeps the
    # first, so the two use different `keep` arguments on the same comparison.
    keys = [c for c in contract.primary_key if c in frame.columns]
    if keys:
        all_copies = frame.duplicated(subset=keys, keep=False)
        failed = int(all_copies.sum())
        report.add(
            CheckResult(
                dataset=contract.dataset, check="unique_primary_key",
                column="+".join(keys), passed=failed == 0, severity=ERROR,
                failed_rows=failed, total_rows=total,
                detail=f"{failed} row(s) share a primary key",
            )
        )
        record(frame.duplicated(subset=keys, keep="first"), "duplicate_primary_key")

    # Type conformance: reported only. The Silver cast repairs these, so they
    # do not quarantine anything.
    report.extend(type_checks(frame, contract))

    # Declared ranges
    for column, (low, high) in contract.ranges.items():
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        mask = values.notna() & ((values < low) | (values > high))
        failed = int(mask.sum())
        report.add(
            CheckResult(
                dataset=contract.dataset, check="value_range", column=column,
                passed=failed == 0, severity=ERROR, failed_rows=failed,
                total_rows=total, detail=f"{failed} value(s) outside [{low}, {high}]",
            )
        )
        record(mask, f"out_of_range_{column}")

    # Foreign keys
    for fk in contract.foreign_keys:
        if fk.column not in frame.columns:
            continue
        parent = (parents or {}).get(fk.references_dataset)
        if parent is None or fk.references_column not in parent.columns:
            log.warning(
                "skipping FK %s.%s -> %s.%s: parent not available",
                contract.dataset, fk.column, fk.references_dataset, fk.references_column,
            )
            continue

        mask = _orphan_mask(frame, fk.column, parent, fk.references_column)
        failed = int(mask.sum())
        report.add(
            CheckResult(
                dataset=contract.dataset, check="referential_integrity",
                column=fk.column, passed=failed == 0, severity=ERROR,
                failed_rows=failed, total_rows=total,
                detail=(
                    f"{failed} value(s) with no match in "
                    f"{fk.references_dataset}.{fk.references_column}"
                ),
            )
        )
        record(mask, f"orphan_{fk.column}")

    clean = frame.loc[~bad].copy()
    rejected = frame.loc[bad].copy()
    if len(rejected):
        rejected["quarantine_reason"] = reasons.loc[bad]

    log.info(report.summary())
    return report, clean, rejected


def reports_from_records(records: Sequence[Sequence[dict]]) -> list[QualityReport]:
    """Rebuild reports from the dicts produced by :meth:`CheckResult.as_dict`.

    Airflow tasks run in separate processes and exchange JSON, so the gate task
    reconstructs the reports Silver produced rather than re-running the checks.
    Re-running them would read the data a second time and could, if the lake
    changed in between, judge something other than what Silver actually saw.
    """
    reports: list[QualityReport] = []
    for group in records:
        if not group:
            continue
        report = QualityReport(dataset=group[0]["dataset"])
        for row in group:
            report.add(
                CheckResult(
                    dataset=row["dataset"],
                    check=row["check_name"],
                    column=row["column_name"],
                    passed=row["passed"],
                    severity=row["severity"],
                    failed_rows=row["failed_rows"],
                    total_rows=row["total_rows"],
                    detail=row.get("detail", ""),
                )
            )
        reports.append(report)
    return reports


def combine(reports: Sequence[QualityReport]) -> pd.DataFrame:
    """Flatten several reports into one audit frame for persisting."""
    rows: list[dict] = []
    for report in reports:
        rows.extend(r.as_dict() for r in report.results)
    return pd.DataFrame(rows)
