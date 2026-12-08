-- Exactly one open version per customer.
--
-- Two open versions make every point-in-time join return duplicate rows and
-- silently double revenue; zero open versions make the customer vanish from
-- current-state marts. Both are invisible without this assertion.

select
    customer_id,
    count(*) as open_versions
from {{ source('analytics', 'dim_customers') }}
where is_current
group by customer_id
having count(*) <> 1
