"""Cross-run monitoring over the audit and ops tables.

Within-run validation answers "is this partition well-formed". It cannot
answer the three questions that actually indicate something has gone wrong
upstream, because all three are comparisons against history:

**Freshness** — has the pipeline run recently enough. A pipeline that has
stopped looks perfectly healthy from inside the warehouse: every table is
still there, every row still valid, every number quietly out of date.

**Volume** — did this partition bring roughly as many rows as usual. A
half-finished export passes every row-level check in the suite; each row it
did deliver is fine, there are simply far fewer of them.

**Drift** — is a check failing more often than it used to. The quarantine gate
fires at an absolute 8%. A feed that has moved from 1.5% to 7% is degrading
badly and still passes, because the threshold was set for the healthy case.

Design notes
------------
*Median, not mean, for the volume baseline.* One bad day should not move the
baseline it is about to be judged against. With a mean, a single huge partition
raises the bar for everything after it, and two bad days in a row start looking
normal.

*Findings are persisted.* They go to ``ops.monitor_findings`` for the same
reason check results go to ``audit``: one day's findings are weak evidence, and
the same finding recurring for a week is not.

*This runs on its own schedule.* A monitor that only runs when the pipeline
runs cannot detect the pipeline not running — which is the failure it most
needs to catch.
"""

from __future__ import annotations

import datetime as dt
import logging
import os
from dataclasses import asdict, dataclass, field

import pandas as pd

log = logging.getLogger(__name__)

OK = "ok"
WARN = "warn"
BREACH = "breach"

#: How old the most recent successful run may be before freshness is breached.
FRESHNESS_SLA_HOURS = float(os.environ.get("FRESHNESS_SLA_HOURS", "26"))

#: Fractional deviation from the trailing median row count before a partition
#: is flagged. 0.4 is deliberately loose: real volume moves with weekends and
#: campaigns, and a monitor that cries wolf gets muted, which is worse than
#: not having one.
VOLUME_TOLERANCE = float(os.environ.get("VOLUME_TOLERANCE", "0.4"))

#: Runs of history used as the baseline.
BASELINE_RUNS = int(os.environ.get("BASELINE_RUNS", "7"))

#: Percentage-point rise in a check's failure rate that counts as drift.
DRIFT_TOLERANCE_PP = float(os.environ.get("DRIFT_TOLERANCE_PP", "2.0"))

#: Minimum history before drift is judged at all. Below this the baseline is
#: noise and every comparison against it is theatre.
MIN_BASELINE_RUNS = 3


@dataclass
class Finding:
    kind: str
    subject: str
    status: str
    observed: float
    expected: float
    detail: str
    checked_at: dt.datetime = field(
        default_factory=lambda: dt.datetime.now(dt.UTC).replace(tzinfo=None)
    )

    @property
    def ok(self) -> bool:
        return self.status == OK

    def as_dict(self) -> dict:
        row = asdict(self)
        row["observed"] = round(float(self.observed), 4)
        row["expected"] = round(float(self.expected), 4)
        return row

    def __str__(self) -> str:
        marker = {OK: "ok", WARN: "WARN", BREACH: "BREACH"}[self.status]
        return f"[{marker:6}] {self.kind:<10} {self.subject:<28} {self.detail}"


@dataclass
class MonitorReport:
    findings: list[Finding] = field(default_factory=list)

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    def extend(self, findings: list[Finding]) -> None:
        self.findings.extend(findings)

    @property
    def breaches(self) -> list[Finding]:
        return [f for f in self.findings if f.status == BREACH]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.status == WARN]

    @property
    def ok(self) -> bool:
        return not self.breaches

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([f.as_dict() for f in self.findings])

    def summary(self) -> str:
        return (
            f"{len(self.findings)} check(s): {len(self.breaches)} breach(es), "
            f"{len(self.warnings)} warning(s)"
        )

    def render(self) -> str:
        if not self.findings:
            return "no findings (no history to compare against yet)"
        return "\n".join(str(f) for f in sorted(self.findings, key=lambda f: f.status))

    def raise_for_breaches(self) -> None:
        if self.ok:
            return
        lines = "\n".join(f"  {f}" for f in self.breaches)
        raise MonitoringBreach(f"{len(self.breaches)} SLA breach(es):\n{lines}")


class MonitoringBreach(RuntimeError):
    """Raised when a monitored SLA is breached."""


# --------------------------------------------------------------------------
# Individual monitors
# --------------------------------------------------------------------------

def check_freshness(
    runs: pd.DataFrame,
    now: dt.datetime | None = None,
    sla_hours: float = FRESHNESS_SLA_HOURS,
) -> list[Finding]:
    """Age of the most recent successful run, per model."""
    now = now or dt.datetime.now(dt.UTC).replace(tzinfo=None)

    if runs.empty:
        return [
            Finding(
                kind="freshness", subject="(all models)", status=BREACH,
                observed=float("inf"), expected=sla_hours,
                detail="no runs recorded at all",
            )
        ]

    successful = runs[runs["status"] == "success"]
    if successful.empty:
        return [
            Finding(
                kind="freshness", subject="(all models)", status=BREACH,
                observed=float("inf"), expected=sla_hours,
                detail="no successful run recorded",
            )
        ]

    findings = []
    latest = successful.groupby("model")["completed_at"].max()
    for model, completed_at in latest.items():
        age_hours = (now - pd.Timestamp(completed_at).to_pydatetime()).total_seconds() / 3600
        status = BREACH if age_hours > sla_hours else OK
        findings.append(
            Finding(
                kind="freshness", subject=str(model), status=status,
                observed=round(age_hours, 2), expected=sla_hours,
                detail=(
                    f"last success {age_hours:.1f}h ago "
                    f"(SLA {sla_hours:.0f}h)"
                ),
            )
        )
    return findings


def check_volume(
    runs: pd.DataFrame,
    tolerance: float = VOLUME_TOLERANCE,
    baseline_runs: int = BASELINE_RUNS,
) -> list[Finding]:
    """Latest partition's row count against the trailing median, per model."""
    if runs.empty:
        return []

    findings = []
    for model, group in runs[runs["status"] == "success"].groupby("model"):
        ordered = group.sort_values("completed_at")
        if len(ordered) < MIN_BASELINE_RUNS + 1:
            continue

        latest = ordered.iloc[-1]
        baseline = ordered.iloc[-(baseline_runs + 1):-1]["row_count"]
        median = float(baseline.median())

        if median <= 0:
            continue

        observed = float(latest["row_count"])
        deviation = (observed - median) / median
        status = BREACH if abs(deviation) > tolerance else OK

        findings.append(
            Finding(
                kind="volume", subject=str(model), status=status,
                observed=observed, expected=median,
                detail=(
                    f"{observed:,.0f} rows vs median {median:,.0f} "
                    f"over {len(baseline)} run(s) ({deviation:+.1%})"
                ),
            )
        )
    return findings


def check_drift(
    checks: pd.DataFrame,
    tolerance_pp: float = DRIFT_TOLERANCE_PP,
    baseline_runs: int = BASELINE_RUNS,
) -> list[Finding]:
    """Each check's failure rate against its own recent history."""
    if checks.empty or "failure_rate" not in checks.columns:
        return []

    findings = []
    grouped = checks.groupby(["dataset", "check_name"])

    for (dataset, check_name), group in grouped:
        ordered = group.sort_values("checked_at")
        runs_seen = ordered["run_id"].nunique()
        if runs_seen < MIN_BASELINE_RUNS + 1:
            continue

        per_run = (
            ordered.groupby("run_id", sort=False)["failure_rate"].max().reset_index()
        )
        if len(per_run) < MIN_BASELINE_RUNS + 1:
            continue

        latest = float(per_run.iloc[-1]["failure_rate"])
        baseline = per_run.iloc[-(baseline_runs + 1):-1]["failure_rate"]
        median = float(baseline.median())

        rise_pp = (latest - median) * 100
        status = BREACH if rise_pp > tolerance_pp else OK

        findings.append(
            Finding(
                kind="drift", subject=f"{dataset}.{check_name}", status=status,
                observed=latest, expected=median,
                detail=(
                    f"failure rate {latest:.2%} vs median {median:.2%} "
                    f"({rise_pp:+.2f}pp)"
                ),
            )
        )
    return findings


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def load_history(warehouse, ops_schema: str = "ops", audit_schema: str = "audit"):
    """Read both history tables, tolerating their absence on a fresh warehouse."""
    runs = pd.DataFrame()
    checks = pd.DataFrame()

    if warehouse.table_exists(ops_schema, "pipeline_runs"):
        runs = warehouse.query(f'SELECT * FROM "{ops_schema}"."pipeline_runs"')
    if warehouse.table_exists(audit_schema, "quality_checks"):
        checks = warehouse.query(f'SELECT * FROM "{audit_schema}"."quality_checks"')

    return runs, checks


def run(
    warehouse,
    now: dt.datetime | None = None,
    persist: bool = True,
    ops_schema: str = "ops",
) -> MonitorReport:
    """Run every monitor and optionally record the findings."""
    runs, checks = load_history(warehouse)

    report = MonitorReport()
    report.extend(check_freshness(runs, now=now))
    report.extend(check_volume(runs))
    report.extend(check_drift(checks))

    log.info("monitoring: %s", report.summary())

    if persist and report.findings:
        frame = report.to_frame()
        warehouse.ensure_schema(ops_schema)
        warehouse.append_rows(frame, ops_schema, "monitor_findings")

    return report
