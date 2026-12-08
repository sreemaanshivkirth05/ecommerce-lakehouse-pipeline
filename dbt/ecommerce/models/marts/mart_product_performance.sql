-- One row per product: volume, revenue, realised margin and review standing.

with items as (
    select * from {{ ref('stg_order_items') }}
),

products as (
    select * from {{ ref('stg_products') }}
),

sales as (
    select
        product_sk,
        count(distinct order_sk)          as orders_containing,
        sum(recognised_units)             as units_sold,
        sum(recognised_line_revenue)      as revenue,
        sum(case when status in {{ "('" ~ var('revenue_statuses') | join("', '") ~ "')" }}
            then line_margin else 0 end)  as margin,
        sum(case when status = 'returned' then quantity else 0 end) as units_returned,

        -- Units that actually left the warehouse, and so could be returned.
        -- This is the correct denominator for a return rate: `units_sold`
        -- counts only recognised statuses, which excludes 'returned' itself,
        -- so dividing by it lets the rate exceed 100% for any product whose
        -- returns outnumber its completed sales.
        sum(case when status in ('completed', 'shipped', 'returned')
            then quantity else 0 end)     as fulfilled_units
    from items
    group by product_sk
)

select
    products.product_sk,
    products.product_id,
    products.product_name,
    products.category,
    products.unit_cost,
    products.list_price,
    products.gross_margin_pct               as list_margin_pct,
    products.is_active,

    coalesce(sales.orders_containing, 0)    as orders_containing,
    coalesce(sales.units_sold, 0)           as units_sold,
    coalesce(sales.revenue, 0)              as revenue,
    coalesce(sales.margin, 0)               as margin,
    coalesce(sales.units_returned, 0)       as units_returned,
    coalesce(sales.fulfilled_units, 0)      as fulfilled_units,

    case
        when coalesce(sales.revenue, 0) = 0 then 0
        else {{ safe_round('100.0 * sales.margin / sales.revenue', 2) }}
    end                                     as realised_margin_pct,

    case
        when coalesce(sales.fulfilled_units, 0) = 0 then 0
        else {{ safe_round('100.0 * sales.units_returned / sales.fulfilled_units', 2) }}
    end                                     as return_rate_pct
from products
left join sales on products.product_sk = sales.product_sk
