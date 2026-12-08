"""Fault-injection tests for the quality gates.

A check suite that only ever sees good data proves nothing. Every test here
takes a valid frame, breaks exactly one thing, and asserts that the specific
check responsible notices - and, in the paired case, that it stays quiet when
the data is fine.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.quality import contracts
from src.quality.checks import (
    ERROR,
    WARN,
    duplicate_checks,
    null_checks,
    quarantine,
    range_checks,
    referential_integrity_checks,
    reports_from_records,
    revenue_mismatch_mask,
    revenue_reconciliation,
    run_contract_checks,
    schema_drift_check,
    type_checks,
)

# --------------------------------------------------------------------------
# Null detection
# --------------------------------------------------------------------------

def test_null_check_passes_on_clean_data(clean_customers):
    results = null_checks(clean_customers, contracts.CUSTOMERS)
    assert results, "expected at least one NOT NULL column to be checked"
    assert all(r.passed for r in results)


def test_null_check_catches_injected_null(clean_customers):
    broken = clean_customers.copy()
    broken.loc[1, "email"] = None

    results = {r.column: r for r in null_checks(broken, contracts.CUSTOMERS)}

    assert not results["email"].passed
    assert results["email"].failed_rows == 1
    assert results["email"].severity == ERROR
    assert results["country"].passed, "unrelated columns must not be affected"


# --------------------------------------------------------------------------
# Duplicate detection
# --------------------------------------------------------------------------

def test_duplicate_check_passes_on_unique_keys(clean_customers):
    (result,) = duplicate_checks(clean_customers, contracts.CUSTOMERS)
    assert result.passed


def test_duplicate_check_catches_repeated_primary_key(clean_customers):
    broken = pd.concat([clean_customers, clean_customers.iloc[[0]]], ignore_index=True)

    (result,) = duplicate_checks(broken, contracts.CUSTOMERS)

    assert not result.passed
    # Both copies are reported, which is what keep=False gives.
    assert result.failed_rows == 2


# --------------------------------------------------------------------------
# Type conformance
# --------------------------------------------------------------------------

def test_type_check_flags_non_numeric_price():
    frame = pd.DataFrame(
        {
            "product_id": ["P1", "P2"],
            "product_name": ["x", "y"],
            "category": ["home", "home"],
            "unit_cost": [1.0, 2.0],
            "list_price": ["10.00", "not-a-number"],
            "is_active": [True, True],
        }
    )

    results = {r.column: r for r in type_checks(frame, contracts.PRODUCTS)}

    assert not results["list_price"].passed
    assert results["list_price"].failed_rows == 1
    # Repairable by the Silver cast, so it is a warning rather than fatal.
    assert results["list_price"].severity == WARN


def test_currency_symbol_is_repaired_by_silver_cast():
    from src.silver import cast_to_contract

    frame = pd.DataFrame(
        {
            "product_id": ["P1"],
            "product_name": ["x"],
            "category": ["home"],
            "unit_cost": [10.0],
            "list_price": ["$42.50"],
            "is_active": [True],
        }
    )

    conformed = cast_to_contract(frame, contracts.PRODUCTS)

    assert conformed["list_price"].iloc[0] == pytest.approx(42.50)


# --------------------------------------------------------------------------
# Range / domain
# --------------------------------------------------------------------------

@pytest.mark.parametrize("rating,expect_pass", [(1, True), (5, True), (0, False), (6, False)])
def test_rating_range_boundaries(rating, expect_pass):
    frame = pd.DataFrame(
        {
            "review_id": ["R1"],
            "order_id": ["O1"],
            "product_id": ["P1"],
            "rating": [rating],
            "review_title": ["t"],
            "submitted_at": pd.to_datetime(["2024-01-01"]),
        }
    )

    (result,) = range_checks(frame, contracts.REVIEWS)
    assert result.passed is expect_pass


# --------------------------------------------------------------------------
# Referential integrity
# --------------------------------------------------------------------------

def test_referential_integrity_catches_orphan(clean_customers):
    orders = pd.DataFrame(
        {
            "order_id": ["O1", "O2"],
            "customer_id": ["C1", "C_MISSING"],
            "ordered_at": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "channel": ["web", "web"],
            "status": ["completed", "completed"],
            "shipping_country": ["US", "US"],
            "discount_amount": [0.0, 0.0],
        }
    )

    (result,) = referential_integrity_checks(
        orders, contracts.ORDERS, {"customers": clean_customers}
    )

    assert not result.passed
    assert result.failed_rows == 1
    assert result.severity == ERROR


def test_referential_integrity_skipped_when_parent_absent():
    orders = pd.DataFrame({"order_id": ["O1"], "customer_id": ["C1"]})
    assert referential_integrity_checks(orders, contracts.ORDERS, {}) == []


# --------------------------------------------------------------------------
# Schema drift
# --------------------------------------------------------------------------

def test_schema_drift_reports_added_column_as_warning(clean_customers):
    widened = clean_customers.assign(loyalty_points=1)

    result = schema_drift_check(widened, contracts.CUSTOMERS)

    assert not result.passed
    assert result.severity == WARN
    assert "loyalty_points" in result.detail


def test_schema_drift_reports_missing_column_as_error(clean_customers):
    narrowed = clean_customers.drop(columns=["country"])

    result = schema_drift_check(narrowed, contracts.CUSTOMERS)

    assert not result.passed
    assert result.severity == ERROR
    assert "country" in result.detail


def test_schema_drift_silent_when_schema_matches(clean_customers):
    assert schema_drift_check(clean_customers, contracts.CUSTOMERS).passed


# --------------------------------------------------------------------------
# Revenue logic
# --------------------------------------------------------------------------

def _order_items(line_total: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_item_id": ["OI1"],
            "order_id": ["O1"],
            "product_id": ["P1"],
            "quantity": [3],
            "unit_price": [10.0],
            "line_total": [line_total],
        }
    )


def test_revenue_check_passes_when_line_total_reconciles():
    (result, *_) = revenue_reconciliation(_order_items(30.0))
    assert result.passed


def test_revenue_check_catches_inflated_line_total():
    (result, *_) = revenue_reconciliation(_order_items(45.0))
    assert not result.passed
    assert result.severity == ERROR


def test_revenue_tolerance_absorbs_rounding():
    # Half a cent must not trip the check; two cents must.
    assert revenue_reconciliation(_order_items(30.005))[0].passed
    assert not revenue_reconciliation(_order_items(30.02))[0].passed


def test_revenue_mismatch_mask_marks_only_bad_rows():
    items = pd.DataFrame(
        {
            "order_item_id": ["OI1", "OI2"],
            "quantity": [2, 2],
            "unit_price": [5.0, 5.0],
            "line_total": [10.0, 99.0],
        }
    )

    mask = revenue_mismatch_mask(items)

    assert mask.tolist() == [False, True]


# --------------------------------------------------------------------------
# Quarantine
# --------------------------------------------------------------------------

def test_quarantine_splits_and_labels_bad_rows(clean_customers):
    broken = clean_customers.copy()
    broken.loc[1, "email"] = None

    clean, rejected = quarantine(broken, contracts.CUSTOMERS)

    assert len(clean) == 2
    assert len(rejected) == 1
    assert rejected["quarantine_reason"].iloc[0] == "null_email"


def test_quarantine_keeps_first_of_a_duplicate_pair(clean_customers):
    broken = pd.concat([clean_customers, clean_customers.iloc[[0]]], ignore_index=True)

    clean, rejected = quarantine(broken, contracts.CUSTOMERS)

    assert len(clean) == 3, "the original row must survive"
    assert len(rejected) == 1
    assert rejected["quarantine_reason"].iloc[0] == "duplicate_primary_key"


def test_quarantine_is_a_noop_on_clean_data(clean_customers):
    clean, rejected = quarantine(clean_customers, contracts.CUSTOMERS)

    assert len(clean) == len(clean_customers)
    assert rejected.empty


# --------------------------------------------------------------------------
# Report plumbing
# --------------------------------------------------------------------------

def test_report_round_trips_through_serialisation(clean_customers):
    broken = clean_customers.copy()
    broken.loc[0, "email"] = None

    original = run_contract_checks(broken, contracts.CUSTOMERS)
    records = [[r.as_dict() for r in original.results]]

    (restored,) = reports_from_records(records)

    assert len(restored.results) == len(original.results)
    assert [r.passed for r in restored.results] == [r.passed for r in original.results]
    assert restored.dataset == original.dataset


def test_report_summary_counts_errors(clean_customers):
    broken = clean_customers.copy()
    broken.loc[0, "email"] = None

    report = run_contract_checks(broken, contracts.CUSTOMERS)

    assert report.errors
    assert not report.ok
    assert "error" in report.summary()
