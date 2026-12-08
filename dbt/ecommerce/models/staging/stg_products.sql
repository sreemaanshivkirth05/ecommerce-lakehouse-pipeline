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
    units_sold,
    times_ordered
from source
