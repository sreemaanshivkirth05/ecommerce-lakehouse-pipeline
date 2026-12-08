# E-Commerce Lakehouse Pipeline

An end-to-end batch pipeline that ingests six e-commerce source feeds into object
storage, refines them through Bronze / Silver / Gold layers, loads a conformed
star schema into a warehouse, and builds analytics marts with dbt — orchestrated
by Airflow and gated by data-quality checks at every boundary.

The whole thing runs on a laptop with `docker compose up`. MinIO stands in for
S3 and Postgres stands in for Snowflake, and the *same* DAG, transformation code
and dbt models run against the real cloud services by changing three environment
variables. No credentials are needed to run it or to read it.

```
                     ┌──────────────────────────────────────────┐
  6 source feeds ──► │  raw/     exactly as the source sent it  │
                     ├──────────────────────────────────────────┤
                     │  bronze/  + ingestion lineage            │
                     ├──────────────────────────────────────────┤
                     │  silver/  typed, deduped, validated      │──► quarantine/
                     ├──────────────────────────────────────────┤
                     │  gold/    star schema, surrogate keys    │
                     └────────────────────┬─────────────────────┘
                                          │
                              ┌───────────▼───────────┐
                              │  warehouse            │
                              │   analytics.*  facts  │
                              │   audit.*      checks │
                              │   ops.*        runs   │
                              └───────────┬───────────┘
                                          │  dbt
                              ┌───────────▼───────────┐
                              │  marts: revenue,      │
                              │  products, customers, │
                              │  channels             │
                              └───────────────────────┘
```

## What actually runs

A single run processes **187,873 source rows** across six datasets and produces
five warehouse models, with 96 quality-check results written to an audit table
and 66 dbt tests over the output.

```
bronze   187,873 rows landed with lineage
silver   183,777 clean rows, 4,096 quarantined (2.2%)
gold     dim_date 700 · dim_customers 11,910 · dim_products 2,000
         fct_orders 39,418 · fct_order_items 74,612
dbt      8 models, 66 tests, all passing
```

## Quick start

```bash
cp .env.example .env
docker compose up -d --build
```

Airflow is at <http://localhost:8080> (`admin` / `admin`); trigger the
`ecommerce_lakehouse` DAG. MinIO's console is at <http://localhost:9001>.

To run it without Docker:

```bash
pip install -r requirements.txt
make generate         # land the six feeds
make pipeline         # bronze -> silver -> gold -> warehouse
make dbt-run dbt-test # marts and their tests
```

Or with no services at all — storage becomes a local directory:

```bash
pip install -r requirements-dev.txt
make pipeline-local
make test
```

## The six source feeds

| dataset | grain | rows | notable |
|---|---|---:|---|
| `customers` | one per customer | 12,090 | duplicate rows, null emails |
| `products` | one per product | 2,000 | prices delivered as text, some with `$` |
| `orders` | one per order | 40,000 | orphaned customer references |
| `order_items` | one per line | 76,871 | line totals that don't reconcile |
| `payments` | one per order | 40,000 | null amounts on captured payments |
| `reviews` | one per review | 16,912 | ratings outside 1–5, an undeclared column |

The generator emits that dirt on purpose. A pipeline whose checks never fire
tells you nothing about whether they work, so roughly 1.5% of each feed arrives
broken in a way one specific gate is responsible for catching.

## Data quality

Every dataset declares a **contract** (`src/quality/contracts.py`): its primary
key, required columns and types, which columns may never be null, which foreign
keys must resolve, and the valid range of each measure. Nothing in the transform
code hard-codes a column rule.

Seven families of check run against that contract between Bronze and Silver:

| check | catches |
|---|---|
| `not_null` | nulls in required columns |
| `unique_primary_key` | repeated keys |
| `type_conformance` | values that won't coerce to the declared type |
| `value_range` | values outside a declared domain |
| `referential_integrity` | foreign keys with no parent row |
| `revenue_line_total` | `line_total` ≠ `quantity × unit_price` |
| `schema_drift` | columns that appeared or vanished |

**Bad rows are quarantined, not dropped.** Rejects are written to
`quarantine/<dataset>/` with the reason that rejected them, so the volume of bad
data is itself a measurable signal rather than something that silently vanishes.

**The gate is the quarantine *rate*, not any single finding.** A feed carrying a
handful of bad rows every night is normal; the share of bad rows *changing* is
not. So a tripped rule is informational, and the run fails when quarantine
exceeds `MAX_QUARANTINE_RATE` (default 8%) or when a declared column disappears.
Child datasets quarantine a multiple of their parents, because rejecting an
order also orphans its line items and its payment — the threshold allows for
that cascade.

Every check result is written to `audit.quality_checks` with its run id. One
run's results are not very interesting; the same check's failure count over
thirty runs is what tells you a source system changed.

## Layers

**Bronze** applies no business logic and no casting. It is a faithful, replayable
copy of what the source sent, plus `_ingested_at` / `_ingest_date` /
`_source_key` lineage columns. A bug in Silver is then fixed by reprocessing,
not by re-extracting from a source that may no longer hold the same data.

**Silver** casts to the contract, validates, and quarantines. Parents are
processed before children so referential integrity is checked against
*conformed* parents — otherwise a quarantined parent would still satisfy its
child's foreign key and the orphan would reach Gold.

**Gold** builds the star schema with surrogate keys: `dim_date`,
`dim_customers`, `dim_products`, `fct_orders`, `fct_order_items`. Aggregation
deliberately stops here. Anything that is a *business definition* — what counts
as recognised revenue, when a customer is churned — lives in version-controlled
dbt SQL an analyst can read and change, not inside a Python transform.

## dbt

Four marts sit on the star schema:

- `mart_daily_revenue` — built from `dim_date` outward, so a day with no orders
  is an explicit zero row. A gap in a time series is indistinguishable from a
  broken pipeline; a zero is not.
- `mart_product_performance` — realised margin and return rate per product
- `mart_customer_value` — RFM inputs and a lifecycle segment, with recency
  measured against the dataset's latest order rather than today, so re-running
  next month against the same data gives the same answer
- `mart_channel_performance` — monthly revenue and basket shape per channel

**66 tests**: uniqueness, not-null, accepted values and relationships from
`_sources.yml` and `_models.yml`, plus four singular tests. The one worth
calling out is `assert_daily_revenue_ties_to_orders`, which reconciles the mart
back to the fact it was built from — that's the test that catches a join
fan-out, because every row-level test still passes while the totals quietly
diverge.

Generic tests (`accepted_range`, `unique_combination_of_columns`) are defined
locally in `macros/` rather than pulled from `dbt_utils`, so `dbt deps` — and
network access at clone time — stays off the critical path.

## Orchestration

```
generate_sources → build_bronze → build_silver → quality_gate
                                       ↓              ↓
                                       └──────► build_gold → load_to_warehouse → dbt_run → dbt_test
```

Three decisions worth the words:

**Stages hand off through the lake, not through XCom.** Each task re-reads the
layer it needs from storage. XCom is backed by the metadata database and is for
small values; pushing frames of this size through it would be slow and would
couple task success to database size.

**The quality gate is its own task.** Validation could live inside the Silver
task, but splitting it means the UI shows `build_silver succeeded,
quality_gate failed` — which says immediately whether the problem is the
transform or the data. It also lets an operator clear just the gate after
accepting a threshold change, without recomputing Silver.

**`dbt test` is separate from `dbt run`.** A failed test leaves the built tables
in place for inspection rather than rolling back work that may be fine.

## Swapping in AWS and Snowflake

The pipeline talks to adapters, never to a vendor SDK, so the switch is
configuration:

```bash
STORAGE_BACKEND=s3            # was: minio
WAREHOUSE_BACKEND=snowflake   # was: postgres
DBT_TARGET=snowflake          # was: postgres
```

plus the usual AWS and Snowflake credentials in `.env`, and
`pip install "snowflake-connector-python[pandas]" dbt-snowflake`.

`src/storage.py` serves S3 and MinIO from one boto3 implementation (they differ
only in endpoint and addressing style). `src/warehouse.py` keeps the two
warehouses' type maps and bulk-load paths apart — Postgres loads through `COPY`,
Snowflake through `write_pandas`, and they disagree on how to spell
`TIMESTAMP_NTZ` and `DOUBLE PRECISION`. Letting pandas guess is how a column
ends up `TEXT` in one environment and `NUMERIC` in the other.

In dbt the same split is handled by the `safe_round` macro: Postgres has no
`round(double precision, int)` while Snowflake rounds floats directly, so the
dialect difference is isolated in `macros/cross_db.sql` and the models stay
neutral.

## Tests

```bash
make test   # 46 tests, no Docker and no network
```

The suite is written to be non-vacuous: most tests take a valid frame, break
exactly one thing, and assert that the specific gate responsible notices — and
that it stays quiet when the data is fine. `test_gate_fails_when_too_much_is_quarantined`
exists to prove the gate can fail at all.

That approach has already earned its keep twice.
`test_currency_symbol_is_repaired_by_silver_cast` caught a bug where the cast
checked `series.dtype == object`, but pandas 3 infers a dedicated `str` dtype
for text columns, so the currency-stripping branch never ran and every
`$`-prefixed price was being silently quarantined as a null instead of repaired.

The second came from CI rather than the suite, which is the better argument for
running the pipeline end to end on every push. CI runs at a smaller data volume
than local development, and at that volume `mart_product_performance` produced a
`return_rate_pct` above 100% for six products — the rate divided returned units
by *recognised* units, and `returned` is not a recognised status, so the
numerator was not a subset of the denominator. Any product whose returns
outnumbered its completed sales broke the bound. It now divides by
`fulfilled_units`. The bug was invisible at the default volume and would have
reached a dashboard.

CI runs three jobs: lint and unit tests, a full end-to-end run against a real
Postgres service container followed by `dbt run` and `dbt test`, and a DAG-parse
check.

## Layout

```
dags/           Airflow DAG
src/
  config.py             env-driven configuration, lake key layout
  storage.py            S3 / MinIO / local adapters
  warehouse.py          Postgres / Snowflake adapters
  generate_source_data.py
  bronze.py  silver.py  gold.py
  load_warehouse.py     analytics, audit and ops loads
  quality/
    contracts.py        per-dataset schema contracts
    checks.py           the seven check families
  pipeline.py           end-to-end runner
dbt/ecommerce/
  models/staging/       revenue-recognition applied once
  models/marts/         four marts
  macros/               local generic tests, dialect shims
  tests/                four singular tests
tests/                  46 pytest tests
```

## Known limitations

- **Full refresh, not incremental.** Every run rebuilds all layers. At this
  volume that's the right trade — incremental logic adds failure modes it
  doesn't yet buy anything for — but it would need partition-aware loads before
  running at real scale.
- **`audit` and `ops` tables append by read-concat-replace.** One code path
  across both warehouses, and the tables are small, but it is the wrong shape
  for high volume and should become a true `INSERT` first.
- **Source data is synthetic.** The feeds are generated, not extracted. The
  extract step is the one piece a real deployment would replace.
