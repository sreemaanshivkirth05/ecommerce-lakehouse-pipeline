-- The daily mart must reconcile to the order fact it was built from.
--
-- This is the test that catches a fan-out: if a join in the mart ever
-- duplicates orders, the totals diverge even though every row-level test still
-- passes. Tolerance is one cent to absorb floating-point rounding.

with mart_total as (
    select sum(recognised_revenue) as total from {{ ref('mart_daily_revenue') }}
),

fact_total as (
    select sum(recognised_revenue) as total from {{ ref('stg_orders') }}
)

select
    mart_total.total as mart_revenue,
    fact_total.total as fact_revenue,
    abs(mart_total.total - fact_total.total) as difference
from mart_total
cross join fact_total
where abs(mart_total.total - fact_total.total) > 0.01
