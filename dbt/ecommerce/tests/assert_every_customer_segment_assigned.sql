-- Lifecycle segmentation must be total: no customer may fall through the CASE.

select customer_sk
from {{ ref('mart_customer_value') }}
where lifecycle_segment is null
