-- Line-level grain with the same recognition rule as stg_orders.

with source as (
    select * from {{ source('analytics', 'fct_order_items') }}
),

final as (
    select
        order_item_sk,
        order_item_id,
        ingest_date,
        order_sk,
        order_id,
        customer_sk,
        product_sk,
        product_id,
        category,
        date_sk,
        ordered_at,
        cast(ordered_at as date)  as order_date,
        channel,
        status,
        quantity,
        unit_price,
        line_total,
        line_cost,
        line_margin,
        is_revenue_recognised,

        case
            when status in {{ "('" ~ var('revenue_statuses') | join("', '") ~ "')" }}
            then line_total
            else 0
        end                       as recognised_line_revenue,

        case
            when status in {{ "('" ~ var('revenue_statuses') | join("', '") ~ "')" }}
            then quantity
            else 0
        end                       as recognised_units
    from source
)

select * from final
