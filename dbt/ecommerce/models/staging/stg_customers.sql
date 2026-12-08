-- Customer attributes as of the latest snapshot.
--
-- Lifetime order counts used to live on the dimension. They moved to
-- mart_customer_value once the pipeline became partitioned, because a
-- dimension built from one day's slice cannot compute a lifetime measure.

with source as (
    select * from {{ source('analytics', 'dim_customers') }}
)

select
    customer_sk,
    customer_id,
    email,
    full_name,
    country,
    signup_date,
    snapshot_date,
    days_since_signup,
    marketing_opt_in,
    lifetime_value_tier
from source
