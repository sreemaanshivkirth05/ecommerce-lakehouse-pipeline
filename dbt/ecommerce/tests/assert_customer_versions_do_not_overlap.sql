-- No customer may have two versions whose validity ranges overlap.
--
-- Ranges are half-open, [valid_from, valid_to), so an order on the changeover
-- date belongs to exactly one version. An overlap would attribute it to two
-- and double-count its revenue in mart_order_tier_attribution.

with history as (
    select * from {{ ref('stg_customer_history') }}
),

pairs as (
    select
        a.customer_id,
        a.version      as version_a,
        b.version      as version_b,
        a.valid_from   as from_a,
        a.valid_to_exclusive as to_a,
        b.valid_from   as from_b,
        b.valid_to_exclusive as to_b
    from history a
    join history b
      on a.customer_id = b.customer_id
     and a.version < b.version
)

select *
from pairs
where from_a < to_b
  and from_b < to_a
