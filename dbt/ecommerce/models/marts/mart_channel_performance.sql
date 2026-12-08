-- Revenue and basket shape by acquisition channel and month.

with orders as (
    select * from {{ ref('stg_orders') }}
),

calendar as (
    select date_sk, year, month, month_name from {{ source('analytics', 'dim_date') }}
)

select
    calendar.year,
    calendar.month,
    calendar.month_name,
    orders.channel,

    count(*)                                        as order_count,
    count(distinct orders.customer_sk)              as distinct_customers,
    sum(orders.total_units)                         as units_sold,
    {{ safe_round('sum(orders.recognised_revenue)', 2) }}        as recognised_revenue,
    {{ safe_round('sum(orders.discount_amount)', 2) }}           as discount_total,
    {{ safe_round('avg(orders.line_count)', 2) }}                as avg_lines_per_order,

    case
        when count(*) = 0 then 0
        else {{ safe_round('sum(orders.recognised_revenue) / count(*)', 2) }}
    end                                             as avg_order_value,

    {{ safe_round("100.0 * sum(case when orders.status = 'cancelled' then 1 else 0 end) / count(*)", 2) }}
                                                    as cancellation_rate_pct
from orders
join calendar on orders.date_sk = calendar.date_sk
group by calendar.year, calendar.month, calendar.month_name, orders.channel
