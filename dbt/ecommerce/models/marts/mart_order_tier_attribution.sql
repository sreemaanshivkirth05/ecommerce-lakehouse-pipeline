-- Orders attributed to the customer tier that was in force when they ordered.
--
-- This is the model the Type 2 dimension exists for. Joining orders to the
-- *current* customer row answers a different question than it appears to:
-- every historical order gets restated under the customer's present-day tier,
-- so a tier cohort analysis silently reports today's segmentation applied to
-- the past.
--
-- The join is on the durable customer_sk plus the half-open validity range, so
-- each order matches exactly one version.

with orders as (
    select * from {{ ref('stg_orders') }}
),

history as (
    select * from {{ ref('stg_customer_history') }}
),

attributed as (
    select
        orders.order_sk,
        orders.order_id,
        orders.order_date,
        orders.channel,
        orders.status,
        orders.recognised_revenue,
        orders.customer_sk,
        history.customer_id,
        history.version              as customer_version,
        history.lifetime_value_tier  as tier_at_order_time,
        history.country              as country_at_order_time
    from orders
    join history
      on orders.customer_sk = history.customer_sk
     and orders.order_date >= history.valid_from
     and orders.order_date <  history.valid_to_exclusive
)

select
    tier_at_order_time,
    country_at_order_time,
    count(*)                                              as order_count,
    count(distinct customer_sk)                           as customers,
    {{ safe_round('sum(recognised_revenue)', 2) }}        as recognised_revenue,
    {{ safe_round('avg(recognised_revenue)', 2) }}        as avg_order_value
from attributed
group by tier_at_order_time, country_at_order_time
