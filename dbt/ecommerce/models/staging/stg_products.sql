-- Product attributes as of the latest snapshot.
--
-- units_sold and times_ordered moved to mart_product_performance for the same
-- reason the customer rollups moved: they are fact measures, not attributes.

with source as (
    select * from {{ source('analytics', 'dim_products') }}
)

select
    product_sk,
    product_id,
    product_name,
    category,
    unit_cost,
    list_price,
    gross_margin_pct,
    is_active,
    snapshot_date
from source
