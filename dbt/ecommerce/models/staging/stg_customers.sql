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
    days_since_signup,
    marketing_opt_in,
    lifetime_value_tier,
    first_order_at,
    latest_order_at,
    lifetime_order_count,
    has_ordered
from source
