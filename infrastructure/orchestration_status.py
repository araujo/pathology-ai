"""Status, inspection and run reports from a read-only ledger (SPEC-009 Unit 004 spec §8).

Nothing here writes. Reports distinguish:
- a successful publication reported by the worker (`worker-result`);
- a success established by reconciliation without a worker report (`reconciliation`: the
  worker died or could not publish its result after the artifact was finalized);
- a success whose worker was contaminated afterwards (an incident; the artifact is valid).
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any

from domain.orchestration import (
    ENGINEERING_ONLY,
    AttemptState,
    ExtractionWork,
    JobState,
)
from infrastructure.ledger import AttemptRow, JobRow, LedgerReader

INCIDENT_EVENTS = (
    "incident",
    "ownership-unknown",
    "lease-expired-worker-alive",
    "worker-exited-lock-held",
    "artifact-identity-mismatch",
    "admissions-suspended-storage",
)


def _subject(job: JobRow) -> str:
    work = job.spec.work
    return work.image_id if isinstance(work, ExtractionWork) else "mil"


def _throughput(a: AttemptRow, now: float) -> dict[str, Any]:
    p = a.progress
    if a.started is None or p.get("index") is None:
        return {}
    elapsed = (a.ended or p.get("updated") or now) - a.started
    done = int(p["index"]) + 1
    out: dict[str, Any] = {
        "unit": p.get("unit"),
        "done": done,
        "total": p.get("total"),
        "elapsed_s": round(elapsed, 3),
    }
    if elapsed > 0:
        out[f"{p.get('unit')}s_per_s"] = round(done / elapsed, 4)
    return out


def attempt_summary(a: AttemptRow, now: float) -> dict[str, Any]:
    return {
        "attempt_id": a.attempt_id,
        "number": a.number,
        "state": a.state.value,
        "slot": a.slot,
        "physical_device": a.physical_device,
        "device": a.device,
        "pid": a.pid,
        "lease_expired": a.state is AttemptState.RUNNING and a.lease_expiry < now,
        "started": a.started,
        "ended": a.ended,
        "exit_status": a.exit_status,
        "signal": a.signal,
        "outcome": a.outcome,
        "error_code": a.error_code,
        "disposition": a.disposition,
        "counted": a.counted,
        "contaminated": a.contaminated,
        "phase": a.progress.get("phase"),
        "placement": a.progress.get("placement"),
        "materialized_bytes": a.progress.get("materialized_bytes"),
        "throughput": _throughput(a, now),
        "log": f"{a.attempt_dir}/worker.log",
    }


def job_summary(reader: LedgerReader, job: JobRow, now: float) -> dict[str, Any]:
    attempts = reader.attempts(job.job_id)
    current = next(
        (a for a in reversed(attempts) if a.state in (AttemptState.CLAIMED, AttemptState.RUNNING)),
        None,
    )
    return {
        "job_id": job.job_id,
        "kind": job.spec.kind.value,
        "subject": _subject(job),
        "state": job.state.value,
        "device_kind": job.spec.compute.device_kind.value,
        "accelerator_model": job.spec.compute.accelerator_model,
        "attempts": len(attempts),
        "retries": job.retries,
        "busy_count": job.busy_count,
        "not_before": job.not_before or None,
        "block_reason": None if job.block_reason is None else job.block_reason.value,
        "error_code": job.error_code,
        "error_detail": job.error_detail,
        "artifact_identity": job.artifact_identity,
        "artifact_root": job.artifact_root,
        "artifact_source": (job.artifact_evidence or {}).get("source"),
        "pin": reader.pin(job.job_id),
        "prerequisites": reader.prerequisites(job.job_id),
        "disk_estimate_bytes": job.spec.resources.disk_bytes,
        "materialized_bytes": job.materialized_bytes,
        "current_attempt": None if current is None else attempt_summary(current, now),
    }


def status(reader: LedgerReader, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    jobs = reader.jobs()
    running = {
        a.slot: a for a in reader.attempts(states=(AttemptState.CLAIMED, AttemptState.RUNNING))
    }
    slots = []
    for s in reader.slots():
        a = running.get(s.slot)
        slots.append(
            {
                "slot": s.slot,
                "kind": s.kind,
                "model": s.model,
                "physical_device": s.physical_device,
                "state": s.state,
                "detail": s.detail,
                "job": None if a is None else a.job_id,
                "attempt": None if a is None else attempt_summary(a, now),
            }
        )
    reservations = reader.reservations()
    return {
        "notice": ENGINEERING_ONLY,
        "ledger": str(reader.path),
        "counts": dict(sorted(Counter(j.state.value for j in jobs).items())),
        "slots": slots,
        "reserved_bytes": sum(r.reserved_bytes for r in reservations),
        "outstanding_bytes": sum(r.outstanding for r in reservations),
        "jobs": [job_summary(reader, j, now) for j in jobs],
    }


def inspect(reader: LedgerReader, job_id: str, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    job = reader.job(job_id)
    return {
        **job_summary(reader, job, now),
        "spec": job.spec.document(),
        "artifact_evidence": job.artifact_evidence,
        "attempt_history": [attempt_summary(a, now) for a in reader.attempts(job_id)],
        "events": [
            {
                "seq": e.seq,
                "time": e.time,
                "attempt": e.attempt_id,
                "kind": e.kind,
                "payload": e.payload,
            }
            for e in reader.events(job_id)
        ],
    }


def report(reader: LedgerReader, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    jobs = reader.jobs()
    attempts = reader.attempts()
    events = reader.events()
    by_model: dict[str, list[float]] = {}
    slots = {s.slot: s for s in reader.slots()}
    for a in attempts:
        t = _throughput(a, now)
        rate = next((v for k, v in t.items() if k.endswith("_per_s")), None)
        if rate is not None and a.state is AttemptState.ENDED and a.outcome == "succeeded":
            model = (slots[a.slot].model if a.slot in slots else None) or a.slot.split("-")[0]
            by_model.setdefault(model, []).append(float(rate))
    successes = [j for j in jobs if j.state is JobState.SUCCEEDED]
    return {
        "notice": ENGINEERING_ONLY,
        "ledger": str(reader.path),
        "counts": dict(sorted(Counter(j.state.value for j in jobs).items())),
        "success_sources": dict(
            Counter((j.artifact_evidence or {}).get("source", "unknown") for j in successes)
        ),
        "contaminated_workers": sum(1 for a in attempts if a.contaminated),
        "attempts": len(attempts),
        "counted_retries": sum(1 for a in attempts if a.counted),
        "failure_classes": dict(
            sorted(Counter(a.error_code for a in attempts if a.error_code).items())
        ),
        "dispositions": dict(
            sorted(Counter(a.disposition for a in attempts if a.disposition).items())
        ),
        "blocked": {j.job_id: j.block_reason.value for j in jobs if j.block_reason},
        "incidents": [
            {
                "seq": e.seq,
                "kind": e.kind,
                "job": e.job_id,
                "attempt": e.attempt_id,
                "payload": e.payload,
            }
            for e in events
            if e.kind in INCIDENT_EVENTS
        ],
        "quarantined_slots": [s.slot for s in slots.values() if s.state == "quarantined"],
        "throughput_by_model": {
            m: {"attempts": len(v), "mean_units_per_s": round(sum(v) / len(v), 4)}
            for m, v in sorted(by_model.items())
        },
        "batches": [{"digest": d, "jobs": n} for d, n in reader.batches()],
        "events": len(events),
    }


def _pairs(d: dict[str, Any]) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items()) or "none"


def report_markdown(r: dict[str, Any]) -> str:
    lines = [
        "# Orchestration run report",
        "",
        f"> {r['notice']}",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Jobs by state | {_pairs(r['counts'])} |",
        f"| Success sources | {_pairs(r['success_sources'])} |",
        f"| Attempts / counted retries | {r['attempts']} / {r['counted_retries']} |",
        f"| Contaminated workers | {r['contaminated_workers']} |",
        f"| Quarantined slots | {', '.join(r['quarantined_slots']) or 'none'} |",
        f"| Events | {r['events']} |",
        "",
        "## Failure classes",
        "",
    ]
    lines += [f"- `{k}`: {v}" for k, v in r["failure_classes"].items()] or ["- none"]
    lines += ["", "## Blocked jobs", ""]
    lines += [f"- `{k}`: {v}" for k, v in r["blocked"].items()] or ["- none"]
    lines += ["", "## Incidents", ""]
    lines += [
        f"- #{i['seq']} `{i['kind']}` job `{i['job']}` attempt `{i['attempt']}`"
        for i in r["incidents"]
    ] or ["- none"]
    lines += ["", "## Throughput by device model", ""]
    lines += [
        f"- {m}: {v['mean_units_per_s']} units/s over {v['attempts']} attempts"
        for m, v in r["throughput_by_model"].items()
    ] or ["- none"]
    return "\n".join(lines) + "\n"
