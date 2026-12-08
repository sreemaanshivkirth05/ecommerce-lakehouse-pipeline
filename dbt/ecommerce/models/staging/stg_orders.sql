-- Applies the revenue-recognition rule once, so no mart repeats it.
-- Everything downstream that says "revenue" means this definition.

with source as (
    select * from {{ source('analytics', 'fct_orders') }}
),

final as (
    select
        order_sk,
        order_id,
        ingest_date,
        customer_sk,
        customer_id,
        date_sk,
        ordered_at,
        cast(ordered_at as date)              as order_date,
        channel,
        status,
        shipping_country,
        line_count,
        distinct_products,
        total_units,
        gross_item_revenue,
        discount_amount,
        net_revenue,
        captured_amount,
        payment_count,
        is_revenue_recognised,

        -- Revenue that counts, zeroed out for non-recognised statuses so that
        -- sum(recognised_revenue) is always safe to use without a filter.
        case
            when status in {{ "('" ~ var('revenue_statuses') | join("', '") ~ "')" }}
            then net_revenue
            else 0
        end                                    as recognised_revenue,

        case when payment_count = 0 then true else false end as is_unpaid
    from source
)

select * from final
