-- One row per customer with RFM-style inputs and a simple lifecycle segment.
--
-- Recency is measured against the latest order in the dataset, not against
-- today, so the segmentation is reproducible: re-running this model next month
-- against the same data gives the same answer.

with customers as (
    select * from {{ ref('stg_customers') }}
),

orders as (
    select * from {{ ref('stg_orders') }}
),

bounds as (
    select max(order_date) as dataset_latest_order_date from orders
),

per_customer as (
    select
        customer_sk,
        count(*)                      as order_count,
        sum(recognised_revenue)       as lifetime_revenue,
        avg(recognised_revenue)       as avg_order_value,
        min(order_date)               as first_order_date,
        max(order_date)               as latest_order_date,
        sum(total_units)              as total_units
    from orders
    group by customer_sk
),

scored as (
    select
        per_customer.*,
        bounds.dataset_latest_order_date,
        bounds.dataset_latest_order_date - per_customer.latest_order_date as recency_days,
        per_customer.latest_order_date - per_customer.first_order_date    as tenure_days
    from per_customer
    cross join bounds
)

select
    customers.customer_sk,
    customers.customer_id,
    customers.country,
    customers.signup_date,
    customers.lifetime_value_tier,
    customers.marketing_opt_in,

    coalesce(scored.order_count, 0)                  as order_count,
    coalesce(scored.total_units, 0)                  as total_units,
    {{ safe_round('coalesce(scored.lifetime_revenue, 0)', 2) }}   as lifetime_revenue,
    {{ safe_round('coalesce(scored.avg_order_value, 0)', 2) }}    as avg_order_value,
    scored.first_order_date,
    scored.latest_order_date,
    scored.recency_days,
    scored.tenure_days,

    case
        when scored.order_count is null              then 'never_ordered'
        when scored.recency_days <= 90
             and scored.order_count >= 3             then 'loyal'
        when scored.recency_days <= 90               then 'active'
        when scored.recency_days <= 180              then 'cooling'
        when scored.recency_days <= 365              then 'at_risk'
        else                                              'churned'
    end                                              as lifecycle_segment
from customers
left join scored on customers.customer_sk = scored.customer_sk
