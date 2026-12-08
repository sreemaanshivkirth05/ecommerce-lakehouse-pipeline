-- No day may report negative recognised revenue.
-- A negative here means discounts exceeded line totals, which points at a
-- discount joined at the wrong grain rather than at genuine refund activity.

select
    date_day,
    recognised_revenue
from {{ ref('mart_daily_revenue') }}
where recognised_revenue < 0
