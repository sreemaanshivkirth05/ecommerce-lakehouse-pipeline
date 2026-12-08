-- Every order must resolve to exactly one customer version.
--
-- Zero means a gap in the validity ranges; more than one means an overlap.
-- Either way the tier attribution mart would be wrong, and this is the test
-- that says which.

with matches as (
    select
        o.order_sk,
        count(h.customer_version_sk) as versions_matched
    from {{ ref('stg_orders') }} o
    left join {{ ref('stg_customer_history') }} h
      on o.customer_sk = h.customer_sk
     and o.order_date >= h.valid_from
     and o.order_date <  h.valid_to_exclusive
    group by o.order_sk
)

select *
from matches
where versions_matched <> 1
