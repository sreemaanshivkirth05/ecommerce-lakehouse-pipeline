"""Surrogate key derivation, in one place.

Every surrogate key in the warehouse is a hash of the natural key, never a
dense rank. A dense rank depends on what else is in the frame, so a
reprocessed partition would renumber its rows and silently repoint every
foreign key at a different record. A hash depends only on the natural key, so
``O20240917000001`` resolves to the same integer in every partition, in every
process, and on every machine.

MD5, specifically, and not because of its cryptographic properties — those are
irrelevant here. It is the one digest that Python and DuckDB can both compute
*to the same number*: DuckDB's ``md5_number`` is the digest interpreted
little-endian, which ``int.from_bytes(digest, "little")`` reproduces exactly.
That is what lets the two execution engines write interchangeable keys, and
what makes the engine-equality test able to compare key columns rather than
skip them.

The low 63 bits are kept so values are positive and fit a signed BIGINT on
Postgres and a NUMBER(38,0) on Snowflake.

This lived in two modules before — ``gold`` for the facts and ``scd2`` for the
customer dimension — which meant a change to one silently broke the join
between them. There is one implementation now, and
``test_gold_and_scd2_agree_on_the_customer_key`` holds them together.
"""

from __future__ import annotations

import hashlib

import pandas as pd

#: Low 63 bits: positive, and inside a signed 64-bit integer.
MASK_63 = 0x7FFF_FFFF_FFFF_FFFF

#: The equivalent expression in DuckDB SQL, for the duckdb engine.
#: md5_number returns UINT128, so the mask is applied in that width before
#: the result is narrowed; casting to HUGEINT first overflows.
DUCKDB_EXPRESSION = "(md5_number({value}) & {mask}::UHUGEINT)::BIGINT"


def surrogate_key(prefix: str, value: str) -> int:
    """Key for a single natural-key value."""
    digest = hashlib.md5(f"{prefix}:{value}".encode()).digest()
    return int.from_bytes(digest, "little") & MASK_63


def surrogate_key_series(series: pd.Series, prefix: str) -> pd.Series:
    """Key for a column of natural-key values.

    The dtype is pinned to int64 rather than inferred: warehouse column types
    are derived from it, and pandas 2 and 3 infer differently for a mapped
    text column.
    """
    values = series.astype("string").fillna("")
    keys = [surrogate_key(prefix, v) for v in values]
    return pd.Series(keys, index=series.index, dtype="int64", name=f"{prefix}_sk")


def duckdb_expression(prefix: str, column: str) -> str:
    """The same derivation, as a DuckDB SQL expression."""
    return DUCKDB_EXPRESSION.format(
        value=f"('{prefix}:' || {column})", mask=MASK_63
    )
