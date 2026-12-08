-- Current state of each customer, one row apiece.
--
-- dim_customers now holds full Type 2 history, so every join that wants "as
-- they are now" filters to the open version here rather than repeating
-- `where is_current` at every call site. Anything that wants the attributes as
-- they stood on a given date joins dim_customers directly on its validity
-- range; mart_order_tier_attribution is the worked example.

with source as (
    select * from {{ source('analytics', 'dim_customers') }}
    where is_current
)

select
    customer_sk,
    customer_version_sk,
    customer_id,
    email,
    full_name,
    country,
    signup_date,
    marketing_opt_in,
    lifetime_value_tier,
    version      as current_version,
    valid_from   as current_since
from source
