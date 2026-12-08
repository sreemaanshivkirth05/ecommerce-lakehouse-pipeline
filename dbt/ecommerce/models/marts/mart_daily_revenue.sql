{{
    config(
        materialized = 'incremental',
        unique_key = 'date_sk',
        incremental_strategy = 'delete+insert',
    )
}}

-- Daily revenue, orders and AOV, dense across the calendar.
--
-- Built from dim_date outward rather than from the orders themselves, so a day
-- with no orders appears as a zero row instead of vanishing. A gap in a time
-- series is indistinguishable from a broken pipeline; an explicit zero is not.
--
-- This is the one incremental model in the project. The others are small
-- enough that a full rebuild is cheaper than the risk of incremental drift,
-- but this one is dense over the whole calendar and grows with it.
--
-- `delete+insert` on date_sk rather than `append`: a day's totals change when
-- its partition is reprocessed, so rows must be replaced, not added to.
--
-- On an incremental run only the dates touched by recently-ingested partitions
-- are recomputed, where "recently" is `lookback_days` back from the newest
-- partition in the facts. Reprocessing a partition older than that window will
-- not be picked up without `--full-refresh` — a deliberate bound, stated here
-- so nobody has to infer it from the SQL.

with calendar as (
    select * from {{ source('analytics', 'dim_date') }}
),

orders as (
    select * from {{ ref('stg_orders') }}
),

{% if is_incremental() %}

-- Dates whose numbers may have moved since the last build.
dates_in_scope as (
    select distinct date_sk
    from orders
    -- ingest_date is stored as text: it is a partition key, written with the
    -- same spelling that appears in the object path. Cast for comparison.
    where cast(ingest_date as date) >= (
        select {{ date_minus_days('max(cast(ingest_date as date))', var('lookback_days')) }}
        from orders
    )
),

{% endif %}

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
        sum(case when is_unpaid then 1 else 0 end) as unpaid_orders,
        max(ingest_date)                           as max_ingest_date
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
    daily.max_ingest_date,

    case
        when coalesce(daily.order_count, 0) = 0 then 0
        else {{ safe_round('daily.recognised_revenue / daily.order_count', 2) }}
    end                                   as avg_order_value

from calendar
left join daily on calendar.date_sk = daily.date_sk

{% if is_incremental() %}
where calendar.date_sk in (select date_sk from dates_in_scope)
{% endif %}
