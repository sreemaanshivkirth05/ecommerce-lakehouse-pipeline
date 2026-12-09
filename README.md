# E-Commerce Lakehouse Pipeline

An end-to-end **incremental** batch pipeline that ingests six e-commerce source
feeds into object storage, refines them through Bronze / Silver / Gold layers,
merges a conformed star schema into a warehouse one partition at a time, and
builds analytics marts with dbt — orchestrated by Airflow and gated by
data-quality checks at every boundary.

Reruns are idempotent and backfills are order-independent: reprocessing a date
replaces exactly that date, and running a range produces the same warehouse
whichever order the days are processed in.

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
and 74 dbt tests over the output.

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

| dataset | kind | grain | rows/day | notable |
|---|---|---|---:|---|
| `customers` | snapshot | one per customer | ~8,300 | duplicate rows, null emails |
| `products` | snapshot | one per product | 2,000 | prices as text, some with `$` |
| `orders` | event | one per order | ~2,000 | orphaned customer references |
| `order_items` | event | one per line | ~3,700 | line totals that don't reconcile |
| `payments` | event | one per order | ~2,000 | null amounts on captured payments |
| `reviews` | event | one per review | ~800 | ratings outside 1–5, undeclared column |

Event feeds are a day's slice; dimension feeds are a full snapshot *as of* that
day, which is how operational systems usually expose them. Customers appear as
they sign up and a deterministic subset changes tier on known dates, so the
dimension has real history rather than never moving.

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

## Incremental loading

Each run owns one partition. That makes three properties testable, and all
three are tested:

**Deterministic slices.** The generator seeds itself from the ingest date, so
2024-09-17 always produces exactly the same rows. Reprocessing regenerates the
slice rather than inventing a new one.

**Partition-scoped merges.** Facts are loaded with `merge_partition`: delete
the target partition, insert the new rows, one transaction. Delete-then-insert
rather than an upsert on the primary key, because a reprocessed day should
*replace* its slice — including rows that have since disappeared upstream. An
upsert would leave a cancelled-and-deleted order in the warehouse forever.

**Accumulating dimensions.** Dimensions are *not* replaced. Each day's source
snapshot quarantines a slightly different ~1.5% of rows, so replacing with a
later snapshot can drop a member an earlier fact partition still references.
They are upserted on the natural key with a `snapshot_date` watermark, so a
member seen once stays addressable forever and an old partition can never roll
newer attributes backwards.

That last one was not theory. Reprocessing one old date after a 14-day backfill
produced 319 orphaned `customer_sk` values in `fct_orders` — the facts were
right and the dimension had regressed underneath them. CI now reprocesses an
older partition on every push and asserts the orphan count is zero.

Surrogate keys are **hashed from the natural key**, not dense-ranked. A dense
rank renumbers every row whenever the slice changes, so a reprocessed day would
silently repoint its foreign keys at different rows.

```bash
make backfill START=2024-09-01 END=2024-09-14   # 14 partitions
make pipeline INGEST_DATE=2024-09-03            # replaces exactly that day
```

Only `mart_daily_revenue` is an incremental dbt model: it is dense over the
whole calendar and grows with it, while the others are small enough that a full
rebuild is cheaper than the risk of incremental drift. It uses
`delete+insert` on `date_sk` and recomputes the dates touched by partitions in
a `lookback_days` window (default 7). Reprocessing something older than that
needs `--full-refresh` — a real bound, stated in the model rather than left to
be discovered.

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

## Customer history (Type 2)

`dim_customers` keeps full history. A customer's tier, country and marketing
opt-in are versioned; a corrected email or name overwrites in place, because a
typo fix is not a historical fact and versioning it would manufacture a change
that never happened in the business.

| column | meaning |
|---|---|
| `customer_version_sk` | unique per version |
| `customer_sk` | durable key, shared by all versions of a customer |
| `valid_from` / `valid_to` | half-open range `[from, to)` |
| `is_current` | the open version |
| `attribute_hash` | digest of the tracked attributes |

Keeping both keys is the design decision. Facts reference `customer_sk`, so an
ordinary "as they are now" join stays a simple equi-join against
`stg_customers`; a point-in-time question joins on `customer_sk` *and* the
validity range. Pointing facts at `customer_version_sk` would mean rewriting
every historical fact whenever a customer's attributes changed.

`mart_order_tier_attribution` is the worked example, and the reason the whole
thing exists: joining orders to the *current* customer row answers a different
question than it appears to, restating every historical order under the
customer's present-day tier. A tier cohort analysis built that way is wrong and
nothing flags it.

Three dbt tests defend the invariants: exactly one open version per customer,
no overlapping validity ranges, and every order matching exactly one version.
That last one distinguishes the two failure modes — zero matches means a gap,
two means an overlap.

Loading reads the open versions, compares an attribute hash, then closes and
inserts. It is O(dimension) rather than O(partition), which is acceptable
precisely here: a dimension is small by construction, and the alternative is a
correlated merge that is much harder to test. Reprocessing a date is a no-op,
and a snapshot older than a customer's current version is ignored rather than
reopening history later partitions have moved past.

### A bug worth keeping

The dbt tests caught this before it reached anything. Versions were being
opened without the previous one ever being closed, so 24 customers ended up
with a dozen open versions each.

The cause was surrogate-key precision. Keys are 19-digit integers. A join that
finds no match — a customer appearing for the first time — puts `NaN` in the
key column, which promotes it from `int64` to `float64`, and a float64 holds
only 53 bits exactly:

```
original key:  4611686018427400249
via float64:   4611686018427400192
```

The key came back 57 lower, so `UPDATE ... WHERE customer_version_sk = ...`
matched nothing and closed no rows. Nothing raised; the dimension just quietly
grew wrong. The fix is nullable `Int64` rather than `int64`, so NA travels
without leaving the integer domain, and `test_keys_are_large_enough_to_expose_the_precision_problem`
asserts the keys stay above 2^53 so the regression test cannot pass for the
wrong reason.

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

**74 tests**: uniqueness, not-null, accepted values and relationships from
`_sources.yml` and `_models.yml`, plus four singular tests. The one worth
calling out is `assert_daily_revenue_ties_to_orders`, which reconciles the mart
back to the fact it was built from — that's the test that catches a join
fan-out, because every row-level test still passes while the totals quietly
diverge.

Generic tests (`accepted_range`, `unique_combination_of_columns`) are defined
locally in `macros/` rather than pulled from `dbt_utils`, so `dbt deps` — and
network access at clone time — stays off the critical path.

## Performance

Measured, not asserted. `scripts/benchmark.py` times each stage separately,
because a single end-to-end number says nothing about what to fix.

The first run contradicted the obvious guess. Joins look like the expensive
part, so Gold was the assumed bottleneck. It was not:

```
50,000 orders/partition — 2.69s total
  stage        seconds   share       rows     rows/s
  generate       0.205    7.6%    236,517  1,151,951
  bronze         0.181    6.7%    236,517  1,309,854
  silver         1.791   66.6%    231,183    129,084     <-- here
  gold           0.512   19.0%    162,940    318,274
```

Profiling inside Silver found two things. Referential integrity built a Python
`set` of every parent key, then `isin` against it — handing pandas the column
directly lets it build the hash table in C. And `quarantine` recomputed every
mask the checks had just computed, so each foreign-key scan ran twice. Now they
run once and the report and the split share the result:

```
50,000 orders/partition — 1.82s total   (-32%)
  silver         0.997   54.7%    231,183    231,966   (-44%, +80% throughput)
```

### Where it breaks

Throughput holds flat from 12k to 4.7M rows — ~240k rows/s through Silver,
~360k through Gold. Time scales linearly. **Memory does not stay free**: peak
RSS runs at roughly 800 bytes per source row, so the ceiling is memory, not CPU.

That is the case for a second execution engine, and the reason matters: not
"DuckDB is faster" but "pandas must hold the partition in memory and DuckDB
does not". `scripts/compare_engines.py` measures the Gold stage with each
engine in its own subprocess:

| source rows | pandas | DuckDB | DuckDB streaming |
|---:|---:|---:|---:|
| 1.2M | 658 MB / 3.3s | 896 MB / 2.0s | **523 MB / 1.3s** |
| 2.3M | 1,133 MB / 5.6s | 1,515 MB / 4.1s | **741 MB / 2.7s** |
| 4.7M | 1,889 MB / 10.5s | 2,686 MB / 6.6s | **1,084 MB / 3.6s** |

The middle column is the interesting one. DuckDB that ends in `.df()` uses
*more* memory than pandas — it pays for both the engine's buffers and the
materialised DataFrame. Only `run_streaming`, which writes Parquet with
`COPY ... TO` and never brings a row into Python, wins on both, and its margin
widens with volume (-21%, -35%, -43%).

Getting that measurement right took a second attempt. The first harness built
the data in the parent process and forked a child per engine; `ru_maxrss` is a
high-water mark that a forked child inherits, so all three engines reported the
parent's peak and looked identical. Every measured step now runs in its own
subprocess and the parent peaks at 16 MB.

### So when would you reach for Spark

Extrapolating the streaming engine at ~230 bytes per source row, a 16 GB
worker handles roughly 70M rows per partition. Below that, this is the cheaper
design: one process, no cluster, no shuffle. Above it — or when partitions
must be processed concurrently across machines — distributed compute starts
paying for its own complexity.

The pandas engine remains the default. `tests/test_gold_engines.py` asserts the
two produce identical output *including surrogate keys*, which is what makes
keeping both defensible rather than a liability. The keys agree because both
derive them through `src/keys.py`: MD5 of the natural key, low 63 bits, chosen
because DuckDB's `md5_number` is the digest read little-endian and Python can
reproduce it exactly.

```bash
python -m scripts.benchmark --scales 2000 50000 250000
python -m scripts.compare_engines --scale 500000
```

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

## Monitoring

Within-run validation answers "is this partition well-formed". Three failures
pass every check in the suite because all three are comparisons against
history — which is what the `audit` and `ops` tables were accumulating for.

`ecommerce_monitoring` runs hourly, on its own schedule. Separate from the
pipeline DAG on purpose: **a monitor that only runs when the pipeline runs
cannot detect the pipeline not running**, and that failure is invisible from
inside the warehouse, because every table is still there and every row still
valid.

| monitor | catches | default |
|---|---|---|
| freshness | the pipeline silently stopped | 26h SLA |
| volume | a partition that arrived short | ±40% of trailing median |
| drift | a check failing more than it used to | +2pp over trailing median |

Three tasks rather than one, so the Airflow UI says which SLA broke without
anyone opening a log.

### Shown working

A partition arriving at a third of its usual size. Every row in it is valid, so
every row-level check passes:

```
[BREACH] volume     fct_orders        690 rows vs median 1,969 over 7 run(s) (-65.0%)
[BREACH] volume     fct_order_items 1,281 rows vs median 3,740 over 7 run(s) (-65.7%)
```

A feed degrading from ~3% quarantined to ~6%. The pipeline **succeeds** — the
absolute gate is 8% and nothing has crossed it:

```
[BREACH] drift  order_items.quarantine_rate     5.83% vs median 3.12% (+2.70pp)
[BREACH] drift  reviews.quarantine_rate         6.30% vs median 2.97% (+3.33pp)
[BREACH] drift  payments.revenue_payment_match  4.57% vs median 1.98% (+2.59pp)
```

That is the gap drift exists to close. An absolute threshold is chosen for the
healthy case and then never revisited; a feed can degrade most of the way to it
and still look fine every single night.

The baseline is a **median, not a mean**. One freak day should not move the
baseline it is about to be judged against — with a mean, a single 10x partition
raises the bar so far that the next normal day looks like a collapse, and two
bad days in a row start looking like the new normal.

Findings are written to `ops.monitor_findings` for the same reason check
results are written to `audit`: one day's findings are weak evidence, and the
same finding recurring all week is not. The recording task uses
`trigger_rule="all_done"`, because the findings from a breached SLA are the
ones most worth keeping and a task that only ran on success would drop exactly
those.

```bash
python -c "from src import monitoring; from src.warehouse import get_warehouse; \
           print(monitoring.run(get_warehouse()).render())"
```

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
make test   # 146 tests; the warehouse ones skip without a Postgres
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

CI runs three jobs: lint and unit tests **across pandas 2 and 3**, a full
end-to-end run against a real Postgres service container, and a DAG-parse
check. The end-to-end job runs the pipeline and dbt *twice* over the same
warehouse, because the second run is where the interesting failures live — the
first run of anything works.

The pandas matrix exists because warehouse column types are derived from
pandas dtypes, and the two versions infer them differently. Mapping over a
text column yields `int64` under pandas 3 and `object` under pandas 2, so the
same code produced a BIGINT `customer_sk` locally and a TEXT one in CI, and
every join against it failed with `operator does not exist: text = bigint`.
Dtypes written to the warehouse are now pinned explicitly in `src/scd2.py`, and
the matrix keeps them honest.

## Layout

```
dags/           pipeline DAG and monitoring DAG
src/
  config.py             env-driven configuration, lake key layout
  storage.py            S3 / MinIO / local adapters
  warehouse.py          Postgres / Snowflake adapters
  generate_source_data.py
  bronze.py  silver.py  gold.py
  load_warehouse.py     analytics, audit and ops loads
  scd2.py               Type 2 dimension planning and loading
  keys.py               surrogate key derivation, shared by both engines
  monitoring.py         freshness, volume and drift over the history tables
  gold_duckdb.py        out-of-core execution engine for the Gold stage
  quality/
    contracts.py        per-dataset schema contracts
    checks.py           the seven check families
  pipeline.py           end-to-end runner
dbt/ecommerce/
  models/staging/       revenue-recognition applied once
  models/marts/         four marts
  macros/               local generic tests, dialect shims
  tests/                four singular tests
tests/                  146 pytest tests
```

## Known limitations

- **`dim_products` is Type 1.** Only customers are versioned. "What tier were
  they when they ordered" is a real question; "what was this product's name
  last March" generally is not, and versioning a dimension nobody queries
  historically is cost without benefit.
- **Reprocessing beyond the dbt lookback window needs `--full-refresh`.**
  `mart_daily_revenue` only recomputes dates touched in the last
  `lookback_days` of partitions.
- **Monitoring findings are not routed anywhere.** A breach fails its Airflow
  task and is recorded; wiring that to Slack or PagerDuty is deployment
  configuration this repo deliberately leaves out.
- **Source data is synthetic.** The feeds are generated, not extracted. The
  extract step is the one piece a real deployment would replace.
