-- Every order's gross_item_revenue must equal the sum of its surviving lines.
--
-- Orders and their items are quarantined independently, so this guards against
-- a partially quarantined order carrying a stale total into the warehouse.

with line_totals as (
    select
        order_sk,
        {{ safe_round('sum(line_total)', 2) }} as line_sum
    from {{ ref('stg_order_items') }}
    group by order_sk
),

order_totals as (
    select
        order_sk,
        {{ safe_round('gross_item_revenue', 2) }} as order_total
    from {{ ref('stg_orders') }}
)

select
    order_totals.order_sk,
    order_totals.order_total,
    line_totals.line_sum
from order_totals
join line_totals on order_totals.order_sk = line_totals.order_sk
where abs(order_totals.order_total - line_totals.line_sum) > 0.01
