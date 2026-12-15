"""Monitor-mode cron support — hash-suppressed change detection.

A monitor job attaches a cheap source (``monitor_script`` / ``monitor_url``) to an LLM cron job.
Each tick runs the source FIRST and hashes its EXACT output bytes (no timestamp/whitespace
normalization — scripts must emit stable output) against the hash from the last agent-triggering
tick: unchanged → agent run suppressed (silent ``no_change`` run); changed/first run → a "MONITOR
CHANGE DETECTED" block (capped unified diff + new output) is injected into the prompt; source
failure → an ERROR, never a change, and the stored hash is left untouched. State:
``job["monitor_state"]`` in jobs.json (hash + last_changed_at + source fingerprint) and
``OUTPUT_DIR/<job_id>/monitor_last_output.txt`` (for the diff).

Two optional per-job knobs refine that:

* ``monitor_baseline = "future"``: the first observation (and the first after the source changes)
  is recorded silently, so items already present when the job was set up never wake the agent.
  Unset keeps the legacy behaviour: the first observation runs the agent as a baseline.
* ``monitor_select``: treat the output as JSON and compare only chosen fields of each item
  (stable order, optional identity key), firing on the chosen ``new`` / ``changed`` /
  ``removed`` events. A missing required field is a source error, never a deletion.

The stored state remembers which source (and selector) produced it; a different source starts a
new baseline instead of diffing two unrelated outputs. ``preview_monitor`` runs the source
read-only, and ``seed_monitor_baseline`` saves a successful preview as the baseline only while
the job still has the source that was previewed.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Prompt-injection caps: unified diff, and new-output block (mirrors the 8k context_from truncation
# in cron/scheduler.py). Then bounded-GET limits for monitor_url sources.
MAX_DIFF_CHARS = 4000
MAX_OUTPUT_CHARS = 8000
URL_TIMEOUT_SECONDS = 30
MAX_URL_BYTES = 262_144  # 256 KiB
MAX_URL_REDIRECTS = 5

_SNAPSHOT_FILENAME = "monitor_last_output.txt"

BASELINE_FUTURE = "future"
_BASELINE_ALIASES = {"": None, "existing": None, "all": None, "future": BASELINE_FUTURE,
                     "new": BASELINE_FUTURE, "future-only": BASELINE_FUTURE}
SELECT_EVENTS = ("new", "changed", "removed")
_MAX_EVENT_LINES = 40


@dataclass
class MonitorOutcome:
    """Result of one monitor-source evaluation."""

    ok: bool
    changed: bool = False
    first_run: bool = False
    context_block: Optional[str] = None
    error: Optional[str] = None
    # Why an ok, unchanged outcome stayed quiet when it was not a plain hash match.
    quiet_reason: Optional[str] = None


@dataclass(frozen=True)
class MonitorPreview:
    """One read-only run of a job's monitor source (nothing persisted)."""

    ok: bool
    error: Optional[str] = None
    text: str = ""
    output_hash: Optional[str] = None
    source: str = ""
    baseline: str = "none"  # none | matches | differs | ignored | other-source
    item_count: Optional[int] = None
    # With a field selector: the watched item events against the saved baseline, one per line.
    changes: str = ""


def hash_monitor_output(output: str) -> str:
    """Hash the monitor output as exact UTF-8 bytes (no normalization)."""
    return hashlib.sha256(output.encode("utf-8", errors="replace")).hexdigest()


def build_monitor_diff(old: str, new: str) -> str:
    """Unified diff of old vs new monitor output, capped at MAX_DIFF_CHARS."""
    diff = "\n".join(
        difflib.unified_diff(
            old.splitlines(), new.splitlines(), fromfile="previous", tofile="current", lineterm="",
        )
    )
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n... [diff truncated]"
    return diff


# ── Job-field normalizers (used by cron.jobs create/update) ─────────────────────────────


def normalize_monitor_baseline(value: Any) -> Optional[str]:
    """``future`` (only later changes wake the agent) or None (legacy: the first observation
    wakes it). ``existing`` / ``""`` clear back to the legacy default."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text not in _BASELINE_ALIASES:
        raise ValueError("monitor_baseline must be 'existing' (default: the first check wakes "
                         "the agent) or 'future' (only changes after the first check do).")
    return _BASELINE_ALIASES[text]


def _split_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        parts = [str(v) for v in value]
    else:
        parts = str(value or "").split(",")
    return [p.strip() for p in parts if p.strip()]


def _parse_select_spec(text: str) -> dict[str, Any]:
    """``key=id; fields=price,status; on=new,changed; items=data.items`` or a JSON object."""
    if text.startswith("{"):
        try:
            raw = json.loads(text)
        except ValueError as exc:
            raise ValueError(f"monitor_select is not valid JSON: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError("monitor_select JSON must be an object.")
        return raw
    raw: dict[str, Any] = {}
    for part in text.split(";"):
        if not part.strip():
            continue
        name, sep, val = part.partition("=")
        if not sep:
            raise ValueError(f"monitor_select part {part.strip()!r} is not name=value.")
        raw[name.strip().lower()] = val.strip()
    return raw


def normalize_monitor_select(value: Any) -> Optional[dict[str, Any]]:
    """Validate a field selector into ``{"items", "key", "fields", "on"}`` (None/"" clears)."""
    if value is None or value == "" or value == {}:
        return None
    raw = value if isinstance(value, dict) else _parse_select_spec(str(value).strip())
    unknown = set(raw) - {"items", "key", "fields", "on"}
    if unknown:
        raise ValueError(f"monitor_select has unknown part(s): {', '.join(sorted(unknown))} "
                         "(use items, key, fields, on).")
    fields = _split_list(raw.get("fields"))
    if not fields:
        raise ValueError("monitor_select needs fields=<name>[,<name>...] to compare.")
    key = str(raw.get("key") or "").strip() or None
    on = _split_list(raw.get("on")) or [e for e in SELECT_EVENTS if key or e != "changed"]
    bad = [e for e in on if e not in SELECT_EVENTS]
    if bad:
        raise ValueError(f"monitor_select on= accepts new, changed, removed (got {', '.join(bad)}).")
    if "changed" in on and not key:
        raise ValueError("monitor_select on=changed needs key=<field> to tell which item changed.")
    return {"items": str(raw.get("items") or "").strip(), "key": key,
            "fields": list(dict.fromkeys(fields)), "on": [e for e in SELECT_EVENTS if e in on]}


def describe_monitor_select(select: Optional[dict[str, Any]]) -> str:
    """One-line ``key=… fields=… on=…`` rendering for listings."""
    if not select:
        return ""
    parts = [f"items={select['items']}"] if select.get("items") else []
    if select.get("key"):
        parts.append(f"key={select['key']}")
    parts.append("fields=" + ",".join(select.get("fields") or []))
    parts.append("on=" + ",".join(select.get("on") or []))
    return " ".join(parts)


# ── Field selection ──────────────────────────────────────────────────────────────────────


_MISSING = object()


def _dig(node: Any, path: str) -> Any:
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


def _select_items(data: Any, select: dict[str, Any]) -> list[Any]:
    node = _dig(data, select["items"]) if select.get("items") else data
    if node is _MISSING:
        raise ValueError(f"monitor_select: items path {select['items']!r} is missing")
    if isinstance(node, dict) and not select.get("items"):
        return [node]
    if not isinstance(node, list):
        raise ValueError("monitor_select: the selected items are not a JSON list")
    return node


def _project_item(index: int, item: Any, select: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    if not isinstance(item, dict):
        raise ValueError(f"monitor_select: item {index} is not a JSON object")
    projected = {}
    for name in select["fields"]:
        value = _dig(item, name)
        if value is _MISSING:
            raise ValueError(f"monitor_select: item {index} is missing required field {name!r}")
        projected[name] = value
    key = select.get("key")
    if key:
        ident = _dig(item, key)
        if ident is _MISSING:
            raise ValueError(f"monitor_select: item {index} is missing key field {key!r}")
        return str(ident), projected
    return json.dumps(projected, sort_keys=True, ensure_ascii=False), projected


def project_monitor_output(output: str, select: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Map identity → selected fields for every item; raises ValueError on a schema error."""
    try:
        data = json.loads(output)
    except ValueError as exc:
        raise ValueError(f"monitor_select: source output is not JSON ({exc})") from exc
    projected: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(_select_items(data, select)):
        ident, fields = _project_item(index, item, select)
        if ident in projected and select.get("key"):
            raise ValueError(f"monitor_select: duplicate key {ident!r} at item {index}")
        projected[ident] = fields
    return projected


def _canonical_text(projected: dict[str, dict[str, Any]]) -> str:
    """JSON object with one item per line (sorted), so diffs and previews stay readable."""
    rows = [f" {json.dumps(k, ensure_ascii=False)}: "
            f"{json.dumps(projected[k], sort_keys=True, ensure_ascii=False)}"
            for k in sorted(projected)]
    return "{\n" + ",\n".join(rows) + "\n}" if rows else "{}"


def _item_events(old: dict[str, Any], new: dict[str, Any]) -> dict[str, list[str]]:
    return {
        "new": sorted(set(new) - set(old)),
        "changed": sorted(k for k in set(new) & set(old) if new[k] != old[k]),
        "removed": sorted(set(old) - set(new)),
    }


def _load_projection(text: str) -> Optional[dict[str, Any]]:
    try:
        data = json.loads(text) if text else None
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _event_block(events: dict[str, list[str]], old: dict, new: dict, wanted: list[str]) -> str:
    lines: list[str] = []
    render = {
        "new": lambda k: f"+ {k}: {json.dumps(new[k], sort_keys=True, ensure_ascii=False)}",
        "changed": lambda k: (f"~ {k}: {json.dumps(old[k], sort_keys=True, ensure_ascii=False)}"
                              f" → {json.dumps(new[k], sort_keys=True, ensure_ascii=False)}"),
        "removed": lambda k: f"- {k}: {json.dumps(old[k], sort_keys=True, ensure_ascii=False)}",
    }
    for event in wanted:
        for ident in events[event][:_MAX_EVENT_LINES]:
            lines.append(render[event](ident))
        if len(events[event]) > _MAX_EVENT_LINES:
            lines.append(f"... {len(events[event]) - _MAX_EVENT_LINES} more {event}")
    return "\n".join(lines)


# ── Snapshot + state persistence ─────────────────────────────────────────────────────────


def _snapshot_path(job_id: str):
    from cron.jobs import _job_output_dir

    return _job_output_dir(job_id) / _SNAPSHOT_FILENAME


def _read_last_output(job_id: str) -> str:
    try:
        path = _snapshot_path(job_id)
        if path.exists():
            return path.read_text(encoding="utf-8-sig")
    except Exception as exc:
        logger.warning("Monitor: failed to read last output for %r: %s", job_id, exc)
    return ""


def _write_last_output(job_id: str, output: str) -> None:
    try:
        from cron.jobs import _ensure_cron_dir

        path = _snapshot_path(job_id)
        _ensure_cron_dir(path.parent)
        path.write_text(output, encoding="utf-8")
    except Exception as exc:
        logger.warning("Monitor: failed to persist last output for %r: %s", job_id, exc)


def _fetch_monitor_url(url: str) -> tuple[bool, str]:
    """Bounded GET of a monitor URL. Returns (ok, body-or-error).

    The URL can come from the agent's own cronjob tool call and the body is fed back into the
    agent's prompt, so every hop (initial URL and each redirect target) passes the shared SSRF
    policy, and the connection itself goes through the connect-time-guarded client.
    """
    from urllib.parse import urljoin

    from utils.url_safety import create_ssrf_safe_client, is_safe_url

    current_url = str(url)
    if not current_url.lower().startswith(("http://", "https://")):
        return False, f"monitor_url must be http(s): {url!r}"
    try:
        with create_ssrf_safe_client(timeout=URL_TIMEOUT_SECONDS, follow_redirects=False,
                                     headers={"User-Agent": "hermes-cron-monitor",
                                              "Accept-Encoding": "identity"}) as client:
            for _ in range(MAX_URL_REDIRECTS + 1):
                if not is_safe_url(current_url):
                    return False, ("monitor_url blocked: private/internal or unsafe destination "
                                   "(intranet monitors need security.allow_private_urls: true)")
                with client.stream("GET", current_url) as resp:
                    if resp.is_redirect:
                        location = resp.headers.get("location")
                        if not location:
                            return False, "monitor_url redirect without a Location header"
                        current_url = urljoin(current_url, location)
                        continue
                    resp.raise_for_status()
                    body = bytearray()
                    # Raw bytes, as urllib read them: decoding happens before this cap sees a
                    # chunk, and one read of a hostile br/gzip body inflates to GBs.
                    for chunk in resp.iter_raw():
                        body += chunk
                        if len(body) > MAX_URL_BYTES:
                            break
                return True, bytes(body[:MAX_URL_BYTES]).decode("utf-8", errors="replace")
        return False, f"monitor_url exceeded {MAX_URL_REDIRECTS} redirects"
    except Exception as exc:
        return False, f"monitor_url fetch failed: {exc}"


def _field(job: dict, key: str) -> str:
    return (job.get(key) or "").strip()


def _run_monitor_source(job: dict) -> tuple[bool, str]:
    """Run the job's monitor source (script or URL). Returns (ok, output)."""
    monitor_script = _field(job, "monitor_script")
    if monitor_script:
        # Same containment + interpreter rules as the existing `script` field.
        from cron.scheduler_script import _run_job_script

        return _run_job_script(monitor_script, workdir=_field(job, "workdir") or None,
                               interpreter=job.get("interpreter"))
    monitor_url = _field(job, "monitor_url")
    if monitor_url:
        return _fetch_monitor_url(monitor_url)
    return False, "monitor job has neither monitor_script nor monitor_url"


def job_has_monitor(job: dict) -> bool:
    return bool(_field(job, "monitor_script") or _field(job, "monitor_url"))


def monitor_source_fingerprint(job: dict) -> str:
    """Identity of what the stored baseline was taken from: the source and the selector."""
    ident = {"script": _field(job, "monitor_script"), "url": _field(job, "monitor_url"),
             "select": job.get("monitor_select") or None}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class _Observation:
    ok: bool
    text: str = ""
    error: Optional[str] = None
    projection: Optional[dict[str, Any]] = None


def _observe(job: dict) -> _Observation:
    """Run the source and, with a selector, reduce it to the canonical selected fields."""
    ok, output = _run_monitor_source(job)
    if not ok:
        return _Observation(ok=False, error=output)
    select = job.get("monitor_select")
    if not select:
        return _Observation(ok=True, text=output)
    try:
        projected = project_monitor_output(output, select)
    except ValueError as exc:
        return _Observation(ok=False, error=str(exc))
    return _Observation(ok=True, text=_canonical_text(projected), projection=projected)


def _stored_state(job: dict) -> tuple[Optional[str], Optional[str]]:
    raw_state = job.get("monitor_state")
    if not isinstance(raw_state, dict):
        return None, None
    return raw_state.get("last_output_hash"), raw_state.get("source")


def _current_baseline(job: dict) -> tuple[Optional[str], bool]:
    """``(hash to compare against, stored source fingerprint is missing)``. A baseline taken
    from a different source/selector does not count: the job starts a new one."""
    last_hash, stored_source = _stored_state(job)
    if last_hash is not None and stored_source and stored_source != monitor_source_fingerprint(job):
        return None, False
    return last_hash, stored_source is None


def check_monitor(job: dict) -> MonitorOutcome:
    """Run the monitor source and decide whether the agent should run.

    On change (or first run) the new hash + snapshot are persisted BEFORE the agent runs — detection
    time is the state boundary, so a failed agent run doesn't re-alert on the same content forever.
    On failure nothing is persisted.
    """
    job_id = str(job.get("id") or "")
    seen = _observe(job)
    if not seen.ok:
        return MonitorOutcome(ok=False, error=seen.error)

    new_hash = hash_monitor_output(seen.text)
    last_hash, unstamped = _current_baseline(job)
    if last_hash is not None and new_hash == last_hash:
        if unstamped:
            # Legacy state: remember its source once so a later source change re-baselines.
            _persist_monitor_state(job, new_hash, seen.text, keep_changed_at=True)
        return MonitorOutcome(ok=True, changed=False)

    first_run = last_hash is None
    if first_run and job.get("monitor_baseline") == BASELINE_FUTURE:
        _persist_monitor_state(job, new_hash, seen.text)
        return MonitorOutcome(ok=True, changed=False, first_run=True,
                              quiet_reason="baseline recorded; only later changes wake the agent")
    old_output = "" if first_run else _read_last_output(job_id)
    context_block = _change_block(job, seen, old_output, first_run)
    _persist_monitor_state(job, new_hash, seen.text)
    if context_block is None:
        return MonitorOutcome(ok=True, changed=False,
                              quiet_reason="only item changes this job ignores")
    return MonitorOutcome(ok=True, changed=True, first_run=first_run, context_block=context_block)


def _change_block(job: dict, seen: _Observation, old_output: str, first_run: bool) -> Optional[str]:
    """The prompt block for a detected change, or None when a selector filters every event."""
    shown_output = seen.text
    if len(shown_output) > MAX_OUTPUT_CHARS:
        shown_output = shown_output[:MAX_OUTPUT_CHARS] + "\n... [output truncated]"
    current = f"### Current output\n\n```\n{shown_output}\n```"
    if first_run:
        return (
            "## Monitor Baseline (first run)\n\n"
            "This is the first observation of the monitored source — there is "
            "no previous output to diff against.\n\n" + current
        )
    projection = seen.projection
    old_projection = _load_projection(old_output) if projection is not None else None
    if projection is not None and old_projection is not None:
        select = job["monitor_select"]
        events = _item_events(old_projection, projection)
        wanted = [e for e in select["on"] if events[e]]
        if not wanted:
            return None
        counts = ", ".join(f"{len(events[e])} {e}" for e in wanted)
        return (
            "## MONITOR CHANGE DETECTED\n\n"
            f"Watched fields ({', '.join(select['fields'])}) changed: {counts}.\n\n"
            f"### Items\n\n```\n{_event_block(events, old_projection, projection, wanted)}\n```"
            "\n\n" + current
        )
    diff = build_monitor_diff(old_output, seen.text)
    return (
        "## MONITOR CHANGE DETECTED\n\n"
        "The monitored source's output changed since the last run.\n\n"
        f"### Diff (previous → current)\n\n```diff\n{diff}\n```\n\n" + current
    )


def _state_record(job: dict, new_hash: str, keep_changed_at: bool = False) -> dict[str, Any]:
    from cron.jobs import _hermes_now

    raw_state = job.get("monitor_state")
    previous = raw_state if isinstance(raw_state, dict) else {}
    changed_at = previous.get("last_changed_at") if keep_changed_at else None
    return {"last_output_hash": new_hash,
            "last_changed_at": changed_at or _hermes_now().isoformat(),
            "source": monitor_source_fingerprint(job)}


def _persist_monitor_state(job: dict, new_hash: str, output: str,
                           keep_changed_at: bool = False) -> None:
    from cron.jobs import update_job

    job_id = str(job.get("id") or "")
    _write_last_output(job_id, output)
    try:
        update_job(job_id, {"monitor_state": _state_record(job, new_hash, keep_changed_at)})
    except Exception as exc:
        logger.warning("Monitor: failed to persist state for %r: %s", job_id, exc)


# ── Read-only preview and an explicit baseline seed ─────────────────────────────────────


def preview_monitor(job: dict) -> MonitorPreview:
    """Run the job's monitor source once and report what it sees. Writes nothing."""
    source = monitor_source_fingerprint(job)
    if not job_has_monitor(job):
        return MonitorPreview(ok=False, error="this job has no monitor source", source=source)
    seen = _observe(job)
    if not seen.ok:
        return MonitorPreview(ok=False, error=seen.error, source=source)
    new_hash = hash_monitor_output(seen.text)
    last_hash, stored_source = _stored_state(job)
    if last_hash is None:
        baseline = "none"
    elif stored_source and stored_source != source:
        baseline = "other-source"
    else:
        baseline = "matches" if last_hash == new_hash else "differs"
    count = len(seen.projection) if seen.projection is not None else None
    changes = ""
    if baseline == "differs" and seen.projection is not None:
        old = _load_projection(_read_last_output(str(job.get("id") or "")))
        if old is not None:
            events = _item_events(old, seen.projection)
            wanted = [e for e in job["monitor_select"]["on"] if events[e]]
            changes = _event_block(events, old, seen.projection, wanted)
            baseline = "differs" if wanted else "ignored"
    return MonitorPreview(ok=True, text=seen.text, output_hash=new_hash, source=source,
                          baseline=baseline, item_count=count, changes=changes)


def seed_monitor_baseline(job_id: str, preview: MonitorPreview) -> tuple[bool, str]:
    """Save a successful preview as the job's baseline. Refused when the preview failed or the
    job's source/selector changed since it was taken, so only a matching snapshot can seed."""
    output_hash = preview.output_hash
    if not preview.ok or output_hash is None:
        return False, "the preview failed, so nothing was saved"
    from cron.jobs import _with_job, save_jobs

    def apply(jobs, i, job):
        if monitor_source_fingerprint(job) != preview.source:
            return False, "the job's monitor source changed since this preview; preview it again"
        _write_last_output(job_id, preview.text)
        job["monitor_state"] = _state_record(job, output_hash)
        jobs[i] = job
        save_jobs(jobs)
        return True, "baseline saved"

    return _with_job(job_id, apply, missing=(False, f"job not found: {job_id}"))
