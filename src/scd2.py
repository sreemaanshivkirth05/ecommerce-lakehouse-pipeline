"""Type 2 slowly-changing dimension loading.

A Type 1 dimension answers "what is this customer now". A Type 2 dimension
also answers "what was this customer when that order was placed", which is the
question a cohort or tier analysis actually asks. Overwriting in place does not
fail loudly; it returns a confident number computed by attributing every
historical order to the customer's present-day attributes.

Layout
------

======================  ====================================================
column                  meaning
======================  ====================================================
customer_version_sk     unique per *version*
customer_sk             durable key for the customer, stable across versions
valid_from              snapshot date this version was first observed
valid_to                snapshot date it was superseded; NULL while current
is_current              convenience flag for the common query
version                 1, 2, 3 ... per customer
attribute_hash          digest of the tracked attributes
======================  ====================================================

Keeping both keys is deliberate. Facts reference ``customer_sk``, so an
ordinary join to the current view stays a simple equi-join; a point-in-time
question joins on ``customer_sk`` *and* a date between ``valid_from`` and
``valid_to``. Pointing facts at ``customer_version_sk`` instead would mean
every historical fact had to be rewritten whenever a customer's attributes
changed.

Tracked vs overwritten
----------------------
Only genuinely slowly-changing attributes are versioned. A corrected email or
a fixed spelling of a name is not a historical fact — versioning it would
manufacture a change that never happened in the business — so those overwrite
in place across every version.

The planning step is a pure function over two frames, so the interesting
behaviour is testable without a warehouse.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field

import pandas as pd

from src.keys import surrogate_key

log = logging.getLogger(__name__)

#: Attributes whose changes create a new version.
TRACKED_ATTRIBUTES = ("country", "marketing_opt_in", "lifetime_value_tier")

#: Attributes corrected in place on every version of the customer.
OVERWRITE_ATTRIBUTES = ("email", "full_name")

NATURAL_KEY = "customer_id"


def attribute_hash(frame: pd.DataFrame, columns=TRACKED_ATTRIBUTES) -> pd.Series:
    """Stable digest of the tracked attributes.

    Comparing a hash rather than column-by-column keeps the change test in one
    place, and means adding a tracked attribute cannot be half-applied.
    """
    present = [c for c in columns if c in frame.columns]
    joined = frame[present].astype("string").fillna("~null~").agg("|".join, axis=1)
    return joined.map(
        lambda s: hashlib.blake2b(s.encode(), digest_size=8).hexdigest()
    )


def _version_key(customer_id: str, valid_from: str) -> int:
    """Key for one *version* of a customer."""
    return surrogate_key("customer_version", f"{customer_id}:{valid_from}")


def _durable_key(customer_id: str) -> int:
    """Key for the customer themselves.

    Must agree with the customer_sk that gold writes onto the facts, or the
    join between them silently returns nothing. Both now go through
    src.keys.surrogate_key, and a test holds them together.
    """
    return surrogate_key("customer", customer_id)


@dataclass
class Scd2Plan:
    """What a load would do, before it does it."""

    new_versions: pd.DataFrame = field(default_factory=pd.DataFrame)
    """Rows to insert as new open versions."""

    close_keys: list[int] = field(default_factory=list)
    """``customer_version_sk`` values to close."""

    overwrites: pd.DataFrame = field(default_factory=pd.DataFrame)
    """Rows eligible for a Type 1 correction.

    Candidates, not corrections: the planner does not read the stored email or
    name, so whether a value actually differs is settled at apply time. The
    summary says "candidate" for that reason — reporting them as corrections
    made a no-op load look like it rewrote eight thousand rows.
    """

    unchanged: int = 0
    skipped_stale: int = 0

    def summary(self) -> str:
        return (
            f"{len(self.new_versions)} new version(s), {len(self.close_keys)} closed, "
            f"{self.unchanged} unchanged ({len(self.overwrites)} correction candidates), "
            f"{self.skipped_stale} stale"
        )


def plan(
    incoming: pd.DataFrame,
    open_versions: pd.DataFrame,
    effective_date: str,
    tracked=TRACKED_ATTRIBUTES,
) -> Scd2Plan:
    """Work out the version changes for one snapshot.

    ``incoming`` is the day's customer snapshot; ``open_versions`` is what the
    dimension currently holds with ``valid_to IS NULL``. Pure: it reads nothing
    and writes nothing.

    Three cases per customer:

    * unseen            -> open version 1
    * tracked attrs changed -> close the open version, open the next
    * unchanged         -> nothing, so reprocessing is a no-op

    Plus one guard: a snapshot older than the customer's current open version
    is ignored. Backfilling an old date must not reopen history that later
    partitions have already moved past.
    """
    incoming = incoming.drop_duplicates(subset=[NATURAL_KEY], keep="first").copy()
    incoming["attribute_hash"] = attribute_hash(incoming, tracked)

    if open_versions.empty:
        fresh = incoming.copy()
        fresh["version"] = 1
        fresh["valid_from"] = effective_date
        fresh["valid_to"] = None
        fresh["is_current"] = True
        fresh["customer_sk"] = fresh[NATURAL_KEY].map(_durable_key)
        fresh["customer_version_sk"] = [
            _version_key(cid, effective_date) for cid in fresh[NATURAL_KEY]
        ]
        return Scd2Plan(new_versions=fresh)

    current = open_versions.set_index(NATURAL_KEY).copy()

    # Nullable Int64, not plain int64. A left join that finds no match puts NaN
    # in the column, which promotes it to float64 — and these keys are 19
    # digits, well past the 53 bits a float64 can hold exactly. The key then
    # comes back a few dozen off, every `WHERE customer_version_sk = ...`
    # silently matches nothing, and versions are opened without the previous
    # one ever being closed. Nullable integers carry NA without leaving the
    # integer domain.
    for column in ("customer_version_sk", "version"):
        if column in current.columns:
            current[column] = current[column].astype("Int64")

    merged = incoming.join(
        current[["customer_version_sk", "attribute_hash", "version", "valid_from"]].rename(
            columns={
                "attribute_hash": "_existing_hash",
                "version": "_existing_version",
                "valid_from": "_existing_from",
            }
        ),
        on=NATURAL_KEY,
    )

    unseen = merged["customer_version_sk"].isna()
    stale = (~unseen) & (
        pd.to_datetime(merged["_existing_from"]) > pd.Timestamp(effective_date)
    )
    changed = (~unseen) & (~stale) & (merged["attribute_hash"] != merged["_existing_hash"])
    unchanged = (~unseen) & (~stale) & (~changed)

    to_open = merged[unseen | changed].copy()
    to_open["version"] = to_open["_existing_version"].fillna(0).astype("int64") + 1
    to_open["valid_from"] = effective_date
    to_open["valid_to"] = None
    to_open["is_current"] = True
    to_open["customer_sk"] = to_open[NATURAL_KEY].map(_durable_key)
    to_open["customer_version_sk"] = [
        _version_key(cid, effective_date) for cid in to_open[NATURAL_KEY]
    ]
    to_open = to_open.drop(
        columns=["_existing_hash", "_existing_version", "_existing_from"], errors="ignore"
    )

    close_keys = [
        int(k) for k in merged.loc[changed, "customer_version_sk"].dropna()
    ]

    # Type 1 corrections, for customers whose tracked attributes did not move.
    correction_columns = [c for c in OVERWRITE_ATTRIBUTES if c in incoming.columns]
    overwrites = (
        merged.loc[unchanged, [NATURAL_KEY, *correction_columns]].copy()
        if correction_columns
        else pd.DataFrame()
    )

    return Scd2Plan(
        new_versions=to_open,
        close_keys=close_keys,
        overwrites=overwrites,
        unchanged=int(unchanged.sum()),
        skipped_stale=int(stale.sum()),
    )


DIMENSION_COLUMNS = (
    "customer_version_sk",
    "customer_sk",
    "customer_id",
    "email",
    "full_name",
    "country",
    "signup_date",
    "marketing_opt_in",
    "lifetime_value_tier",
    "attribute_hash",
    "version",
    "valid_from",
    "valid_to",
    "is_current",
)


#: Explicit dtype for every column the dimension writes.
#:
#: The warehouse column type is derived from the frame's dtype, and pandas
#: infers dtypes differently across versions: mapping over a text column yields
#: `int64` under pandas 3's StringDtype and `object` under pandas 2's. Inferred
#: `object` becomes TEXT, so the same code produced a BIGINT `customer_sk` on
#: one machine and a TEXT one on another, and the join against it failed with
#: "operator does not exist: text = bigint". Pinning the dtypes here makes the
#: warehouse schema a property of this module rather than of the installed
#: pandas.
DIMENSION_DTYPES = {
    "customer_version_sk": "int64",
    "customer_sk": "int64",
    "version": "int64",
    "customer_id": "string",
    "email": "string",
    "full_name": "string",
    "country": "string",
    "lifetime_value_tier": "string",
    "attribute_hash": "string",
    "valid_from": "string",
    "valid_to": "string",
    "is_current": "boolean",
    "marketing_opt_in": "boolean",
    "signup_date": "datetime64[ns]",
}


def _shape(frame: pd.DataFrame) -> pd.DataFrame:
    """Project onto the dimension's columns, in order, with pinned dtypes."""
    out = frame.copy()
    for column in DIMENSION_COLUMNS:
        if column not in out.columns:
            out[column] = None

    for column, dtype in DIMENSION_DTYPES.items():
        if column not in out.columns:
            continue
        if dtype == "datetime64[ns]":
            out[column] = pd.to_datetime(out[column], errors="coerce")
        elif dtype == "int64":
            out[column] = pd.to_numeric(out[column], errors="coerce").astype("int64")
        else:
            out[column] = out[column].astype(dtype)

    return out[list(DIMENSION_COLUMNS)]


def load(
    warehouse,
    incoming: pd.DataFrame,
    schema: str,
    table: str,
    effective_date: str,
) -> Scd2Plan:
    """Apply one snapshot to the Type 2 dimension.

    Reads the open versions, plans, then closes and inserts. Reading the whole
    open set each run is O(dimension) rather than O(partition), which is the
    one place that cost is acceptable: a dimension is small by construction,
    and the alternative is a correlated merge that is far harder to reason
    about and to test.
    """
    exists = warehouse.table_exists(schema, table)
    open_versions = pd.DataFrame()
    if exists:
        open_versions = warehouse.query(
            f'SELECT customer_id, customer_version_sk, attribute_hash, version, valid_from '
            f'FROM "{schema}"."{table}" WHERE is_current'
        )

    result = plan(incoming, open_versions, effective_date)

    if result.close_keys:
        warehouse.execute(
            f'UPDATE "{schema}"."{table}" '
            f"SET valid_to = %s, is_current = FALSE "
            f"WHERE customer_version_sk = ANY(%s)",
            (effective_date, result.close_keys),
        )

    if not result.new_versions.empty:
        warehouse.append_rows(_shape(result.new_versions), schema, table)

    if not result.overwrites.empty:
        _apply_corrections(warehouse, result.overwrites, schema, table)

    log.info("scd2 %s.%s @ %s: %s", schema, table, effective_date, result.summary())
    return result


def _apply_corrections(warehouse, corrections: pd.DataFrame, schema: str, table: str) -> None:
    """Type 1 updates, applied to every version of the affected customers.

    Only rows that actually differ are written, so an unchanged snapshot does
    no work at all and the common case stays cheap.
    """
    columns = [c for c in OVERWRITE_ATTRIBUTES if c in corrections.columns]
    if not columns:
        return

    current = warehouse.query(
        f'SELECT customer_id, {", ".join(columns)} FROM "{schema}"."{table}" WHERE is_current'
    )
    if current.empty:
        return

    merged = corrections.merge(current, on=NATURAL_KEY, suffixes=("_new", "_old"))
    differs = pd.Series(False, index=merged.index)
    for column in columns:
        differs = differs | (
            merged[f"{column}_new"].astype("string").fillna("")
            != merged[f"{column}_old"].astype("string").fillna("")
        )

    changed = merged[differs]
    if changed.empty:
        return

    set_sql = ", ".join(f"{c} = %s" for c in columns)
    for row in changed.itertuples(index=False):
        values = [getattr(row, f"{c}_new") for c in columns]
        warehouse.execute(
            f'UPDATE "{schema}"."{table}" SET {set_sql} WHERE customer_id = %s',
            (*values, getattr(row, NATURAL_KEY)),
        )

    log.info("scd2 %s.%s: corrected %d customer(s) in place", schema, table, len(changed))
