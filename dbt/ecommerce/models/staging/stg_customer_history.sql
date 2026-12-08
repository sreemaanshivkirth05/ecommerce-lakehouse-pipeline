-- Every version of every customer, with its validity range.
--
-- valid_to is left open-ended on the current version. Queries use the
-- half-open interval [valid_from, valid_to) so a change on day D attributes
-- day D itself to the *new* version, and no date falls into two versions.

with source as (
    select * from {{ source('analytics', 'dim_customers') }}
)

select
    customer_version_sk,
    customer_sk,
    customer_id,
    country,
    marketing_opt_in,
    lifetime_value_tier,
    version,
    cast(valid_from as date)                    as valid_from,
    cast(valid_to as date)                      as valid_to,
    coalesce(cast(valid_to as date), date '9999-12-31') as valid_to_exclusive,
    is_current
from source
