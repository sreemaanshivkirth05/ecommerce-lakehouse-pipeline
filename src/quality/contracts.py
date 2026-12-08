"""Declared schema contracts for the six source feeds.

A contract states what the pipeline expects of a dataset: which columns must be
present, which may never be null, which form the primary key, and which foreign
keys must resolve. ``src.quality.checks`` evaluates a frame against its
contract; nothing in the medallion transforms hard-codes column rules.

Keeping drift detection contract-driven means a new column in a source feed
surfaces as an explicit WARN on the next run rather than silently widening a
downstream table.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ForeignKey:
    column: str
    references_dataset: str
    references_column: str


@dataclass(frozen=True)
class Contract:
    dataset: str
    primary_key: Sequence[str]
    required_columns: Mapping[str, str]
    """column name -> coarse expected type: int | float | bool | datetime | string"""

    not_null: Sequence[str] = field(default_factory=tuple)
    foreign_keys: Sequence[ForeignKey] = field(default_factory=tuple)
    ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    """column -> (inclusive min, inclusive max)"""

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.required_columns.keys())


CUSTOMERS = Contract(
    dataset="customers",
    primary_key=("customer_id",),
    required_columns={
        "customer_id": "string",
        "email": "string",
        "full_name": "string",
        "country": "string",
        "signup_date": "datetime",
        "marketing_opt_in": "bool",
        "lifetime_value_tier": "string",
    },
    not_null=("customer_id", "email", "country", "signup_date"),
)

PRODUCTS = Contract(
    dataset="products",
    primary_key=("product_id",),
    required_columns={
        "product_id": "string",
        "product_name": "string",
        "category": "string",
        "unit_cost": "float",
        "list_price": "float",
        "is_active": "bool",
    },
    not_null=("product_id", "category", "list_price"),
    ranges={"unit_cost": (0.0, 100_000.0), "list_price": (0.0, 100_000.0)},
)

ORDERS = Contract(
    dataset="orders",
    primary_key=("order_id",),
    required_columns={
        "order_id": "string",
        "customer_id": "string",
        "ordered_at": "datetime",
        "channel": "string",
        "status": "string",
        "shipping_country": "string",
        "discount_amount": "float",
    },
    not_null=("order_id", "customer_id", "ordered_at", "status"),
    foreign_keys=(ForeignKey("customer_id", "customers", "customer_id"),),
    ranges={"discount_amount": (0.0, 10_000.0)},
)

ORDER_ITEMS = Contract(
    dataset="order_items",
    primary_key=("order_item_id",),
    required_columns={
        "order_item_id": "string",
        "order_id": "string",
        "product_id": "string",
        "quantity": "int",
        "unit_price": "float",
        "line_total": "float",
    },
    not_null=("order_item_id", "order_id", "product_id", "quantity", "unit_price"),
    foreign_keys=(
        ForeignKey("order_id", "orders", "order_id"),
        ForeignKey("product_id", "products", "product_id"),
    ),
    ranges={"quantity": (1, 1_000), "unit_price": (0.0, 100_000.0)},
)

PAYMENTS = Contract(
    dataset="payments",
    primary_key=("payment_id",),
    required_columns={
        "payment_id": "string",
        "order_id": "string",
        "amount": "float",
        "currency": "string",
        "method": "string",
        "status": "string",
        "paid_at": "datetime",
    },
    not_null=("payment_id", "order_id", "currency", "status"),
    foreign_keys=(ForeignKey("order_id", "orders", "order_id"),),
    ranges={"amount": (0.0, 1_000_000.0)},
)

REVIEWS = Contract(
    dataset="reviews",
    primary_key=("review_id",),
    required_columns={
        "review_id": "string",
        "order_id": "string",
        "product_id": "string",
        "rating": "int",
        "review_title": "string",
        "submitted_at": "datetime",
    },
    not_null=("review_id", "order_id", "product_id", "rating"),
    foreign_keys=(
        ForeignKey("order_id", "orders", "order_id"),
        ForeignKey("product_id", "products", "product_id"),
    ),
    ranges={"rating": (1, 5)},
)


CONTRACTS: dict[str, Contract] = {
    c.dataset: c
    for c in (CUSTOMERS, PRODUCTS, ORDERS, ORDER_ITEMS, PAYMENTS, REVIEWS)
}


def get_contract(dataset: str) -> Contract:
    try:
        return CONTRACTS[dataset]
    except KeyError as exc:
        raise KeyError(f"no contract declared for dataset {dataset!r}") from exc
