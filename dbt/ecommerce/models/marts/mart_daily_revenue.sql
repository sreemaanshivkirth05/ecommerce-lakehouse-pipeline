-- Daily revenue, orders and AOV, dense across the calendar.
--
-- Built from dim_date rather than from the orders themselves so that a day
-- with no orders appears as a zero row instead of vanishing. A gap in a time
-- series is indistinguishable from a broken pipeline; an explicit zero is not.

with calendar as (
    select * from {{ source('analytics', 'dim_date') }}
),

orders as (
    select * from {{ ref('stg_orders') }}
),

daily as (
    select
        date_sk,
        count(*)                                   as order_count,
        count(distinct customer_sk)                as active_customers,
        sum(total_units)                           as units_sold,
        sum(gross_item_revenue)                    as gross_revenue,
        sum(discount_amount)                       as discount_total,
        sum(net_revenue)                           as net_revenue,
        sum(recognised_revenue)                    as recognised_revenue,
        sum(case when is_unpaid then 1 else 0 end) as unpaid_orders
    from orders
    group by date_sk
)

select
    calendar.date_sk,
    calendar.date_day,
    calendar.year,
    calendar.quarter,
    calendar.month,
    calendar.month_name,
    calendar.day_name,
    calendar.is_weekend,
    calendar.iso_week,

    coalesce(daily.order_count, 0)        as order_count,
    coalesce(daily.active_customers, 0)   as active_customers,
    coalesce(daily.units_sold, 0)         as units_sold,
    coalesce(daily.gross_revenue, 0)      as gross_revenue,
    coalesce(daily.discount_total, 0)     as discount_total,
    coalesce(daily.net_revenue, 0)        as net_revenue,
    coalesce(daily.recognised_revenue, 0) as recognised_revenue,
    coalesce(daily.unpaid_orders, 0)      as unpaid_orders,

    case
        when coalesce(daily.order_count, 0) = 0 then 0
        else {{ safe_round('daily.recognised_revenue / daily.order_count', 2) }}
    end                                   as avg_order_value
from calendar
left join daily on calendar.date_sk = daily.date_sk
