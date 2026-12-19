"""Shared contract for the CI review runner and its publishers (stdlib only).

The review job and the publishing job never trust each other: the review job runs with read-only
credentials on code it did not write and hands over a JSON report; the publisher re-validates that
report, re-reads the pull/merge request and its own earlier comment, and decides what is resolved.

A finding's identity is its fingerprint (path + normalized title, never the line number), so a fix
that moves code keeps the identity of findings that are still there.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field

SCHEMA_VERSION = 1
MARKER = "<!-- hermes-ci-review -->"
_STATE_RE = re.compile(r"<!-- hermes-ci-review-state:([A-Za-z0-9+/=]+) -->")
SEVERITIES = ("critical", "major", "minor", "nit")
STATUSES = ("ok", "failed", "timeout", "skipped")
VERDICTS = ("resolved", "still_present", "unverified")
MAX_FINDINGS = 50
_LIMITS = {"path": 300, "title": 200, "body": 2000, "summary": 2000}


class ReportError(ValueError):
    """The model's answer or a handed-over report does not match the contract."""


def _clip(value: object, key: str) -> str:
    text = value if isinstance(value, str) else ""
    return text.strip()[: _LIMITS[key]]


def fingerprint(path: str, title: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", title.lower()).strip()
    return hashlib.sha256(f"{path.strip()}\n{norm}".encode()).hexdigest()[:16]


def _finding(raw: object) -> dict:
    if not isinstance(raw, dict):
        raise ReportError("each finding must be an object")
    path, title = _clip(raw.get("path"), "path"), _clip(raw.get("title"), "title")
    if not path or not title:
        raise ReportError("each finding needs a path and a title")
    line = raw.get("line")
    severity = raw.get("severity") if raw.get("severity") in SEVERITIES else "minor"
    return {
        "fingerprint": fingerprint(path, title),
        "path": path,
        "line": line if isinstance(line, int) and not isinstance(line, bool) and line > 0 else None,
        "severity": severity,
        "title": title,
        "body": _clip(raw.get("body"), "body"),
    }


def _json_candidates(text: str) -> list[str]:
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    return [*reversed(fenced), *([text[start : end + 1]] if 0 <= start < end else [])]


def parse_answer(text: str) -> dict:
    """Parse the model's final answer into ``{summary, findings, verdicts}`` or raise ReportError."""
    for candidate in _json_candidates(text or ""):
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("findings"), list):
            return validate_payload(data)
    raise ReportError("the answer carried no JSON object with a findings list")


def validate_payload(data: dict) -> dict:
    findings, seen = [], set()
    for raw in data.get("findings", [])[:MAX_FINDINGS]:
        item = _finding(raw)
        if item["fingerprint"] not in seen:
            seen.add(item["fingerprint"])
            findings.append(item)
    verdicts = {
        str(fp): v
        for fp, v in (data.get("verdicts") or {}).items()
        if isinstance(fp, str) and re.fullmatch(r"[0-9a-f]{16}", fp) and v in VERDICTS
    }
    return {"summary": _clip(data.get("summary"), "summary"), "findings": findings, "verdicts": verdicts}


def validate_report(report: object) -> dict:
    """Re-validate a handed-over report; the publisher never trusts the review job's shape."""
    if not isinstance(report, dict) or report.get("schema_version") != SCHEMA_VERSION:
        raise ReportError("unsupported report schema")
    if report.get("status") not in STATUSES:
        raise ReportError("unknown report status")
    for key in ("repo", "head_sha"):
        if not isinstance(report.get(key), str) or not report[key]:
            raise ReportError(f"report is missing {key}")
    if not re.fullmatch(r"[0-9a-f]{40}", report["head_sha"]):
        raise ReportError("head_sha must be a full commit id")
    number = report.get("number")
    if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
        raise ReportError("report is missing the pull/merge request number")
    payload = validate_payload(report) if report["status"] == "ok" else {"summary": "", "findings": [], "verdicts": {}}
    return {**report, **payload, "error": _clip(report.get("error"), "summary")}


# ── Stored state (inside the publisher's own comment) ────────────────────────


def encode_state(state: dict) -> str:
    raw = base64.b64encode(json.dumps(state, sort_keys=True, separators=(",", ":")).encode()).decode()
    return f"<!-- hermes-ci-review-state:{raw} -->"


def decode_state(body: str) -> dict | None:
    match = _STATE_RE.search(body or "")
    if not match or MARKER not in body:
        return None
    try:
        state = json.loads(base64.b64decode(match.group(1)))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(state, dict) or not isinstance(state.get("findings"), list):
        return None
    return state


# ── Reconciliation ───────────────────────────────────────────────────────────


@dataclass
class Reconciliation:
    mode: str  # first | incremental | full | failed | duplicate
    new: list[dict] = field(default_factory=list)
    outstanding: list[dict] = field(default_factory=list)
    resolved: list[dict] = field(default_factory=list)
    unverified: list[dict] = field(default_factory=list)
    superseded: list[dict] = field(default_factory=list)


def _prior_verdict(prior: dict, current: set, verdicts: dict, touched: set[str]) -> str:
    if prior["fingerprint"] in current or verdicts.get(prior["fingerprint"]) == "still_present":
        return "outstanding"
    # A finding only counts as resolved when the reviewer says so AND its file changed since the
    # reviewed commit: an untouched file cannot have been fixed, so silence there is unverified.
    if verdicts.get(prior["fingerprint"]) == "resolved" and prior["path"] in touched:
        return "resolved"
    return "unverified"


def reconcile(state: dict | None, report: dict, ancestry: str, touched: set[str]) -> Reconciliation:
    """Classify findings against the publisher's stored state.

    ``ancestry`` is how the reviewed commit relates to the new head: ``ahead`` (fast-forward
    update), ``identical``, or anything else (rewritten history / unknown) which forces a full
    review where nothing is claimed resolved.
    """
    prior = list((state or {}).get("findings") or [])
    current = report["findings"]
    if state and state.get("reviewed_sha") == report["head_sha"] and state.get("status") == "ok":
        return Reconciliation(mode="duplicate")
    if state and report["status"] != "ok" and (state.get("last_attempt_sha"), state.get("last_attempt_status")) == (
            report["head_sha"], report["status"]):
        return Reconciliation(mode="duplicate")
    if report["status"] != "ok":
        return Reconciliation(mode="failed", unverified=prior)
    if not (state and state.get("reviewed_sha")):
        return Reconciliation(mode="first", new=current)
    prior_fps = {p["fingerprint"] for p in prior}
    new = [f for f in current if f["fingerprint"] not in prior_fps]
    by_fp = {f["fingerprint"]: f for f in current}
    if ancestry not in ("ahead", "identical"):
        outstanding = [by_fp[p["fingerprint"]] for p in prior if p["fingerprint"] in by_fp]
        superseded = [p for p in prior if p["fingerprint"] not in by_fp]
        return Reconciliation(mode="full", new=new, outstanding=outstanding, superseded=superseded)
    result = Reconciliation(mode="incremental", new=new)
    current_fps = set(by_fp)
    for p in prior:
        verdict = _prior_verdict(p, current_fps, report["verdicts"], touched)
        target = getattr(result, verdict)
        target.append(by_fp.get(p["fingerprint"], p) if verdict == "outstanding" else p)
    return result


def next_state(state: dict | None, report: dict, rec: Reconciliation) -> dict:
    """What the publisher stores after this run. A failed run never moves the reviewed commit."""
    if rec.mode == "failed":
        kept = dict(state or {"v": SCHEMA_VERSION, "reviewed_sha": None, "findings": []})
        return {**kept, "status": kept.get("status", report["status"]), "last_attempt_sha": report["head_sha"],
                "last_attempt_status": report["status"]}
    keep = [*rec.new, *rec.outstanding, *rec.unverified]
    return {
        "v": SCHEMA_VERSION,
        "status": "ok",
        "reviewed_sha": report["head_sha"],
        "findings": [{k: f[k] for k in ("fingerprint", "path", "line", "severity", "title")} for f in keep],
    }


# ── Rendering ────────────────────────────────────────────────────────────────

_NEUTRALIZE = str.maketrans({"@": "@\u200b", "<": "&lt;", ">": "&gt;"})


def _safe(text: str) -> str:
    # Model text is influenced by the reviewed code: no mentions, no raw HTML/hidden comments.
    return (text or "").translate(_NEUTRALIZE)


def _line(f: dict) -> str:
    where = f"`{_safe(f['path'])}`" + (f":{f['line']}" if f.get("line") else "")
    return f"- **{f['severity']}** {where} — {_safe(f['title'])}"


def _section(title: str, items: list[dict], with_body: bool = False) -> list[str]:
    if not items:
        return []
    out = [f"### {title} ({len(items)})"]
    for f in items:
        out.append(_line(f))
        if with_body and f.get("body"):
            out.append("  " + _safe(f["body"]).replace("\n", "\n  "))
    return [*out, ""]


_HEADLINES = {
    "first": "First review of `{sha}`.",
    "incremental": "Rechecked `{sha}` against the previous review of `{prior}`.",
    "full": "History was rewritten since `{prior}`: full review of `{sha}`; earlier findings are not carried over.",
    "failed": "The recheck of `{sha}` did not finish ({status}). Earlier findings stay unverified; nothing was marked resolved.",
}


def render_comment(report: dict, rec: Reconciliation, state: dict, prior_sha: str | None) -> str:
    sha = report["head_sha"][:12]
    headline = _HEADLINES[rec.mode].format(sha=sha, prior=(prior_sha or "")[:12], status=report["status"])
    lines = [MARKER, "## Hermes review", "", headline, ""]
    if report.get("summary"):
        lines += [_safe(report["summary"]), ""]
    lines += _section("New", rec.new, with_body=True)
    lines += _section("Still outstanding", rec.outstanding)
    lines += _section("Resolved", rec.resolved)
    lines += _section("Unverified", rec.unverified)
    lines += _section("Not carried over", rec.superseded)
    if rec.mode in ("first", "incremental", "full") and not (rec.new or rec.outstanding or rec.unverified):
        lines += ["No open findings.", ""]
    meta = f"provider `{_safe(report.get('provider', ''))}` · model `{_safe(report.get('model', ''))}`"
    if report.get("run_url"):
        meta += f" · [run]({_safe(str(report['run_url']))})"
    lines += [f"<sub>{meta}</sub>", encode_state(state)]
    return "\n".join(lines)


# ── The publish flow shared by every forge ───────────────────────────────────


@dataclass
class PublishResult:
    action: str  # created | updated | skipped | would-create | would-update
    reason: str = ""
    mode: str = ""
    comment_id: object = None
    body: str = ""


def publish(forge, report: dict, *, allow_forks: bool, dry_run: bool = False) -> PublishResult:
    """Verify a report against the forge's fresh state and upsert the single review comment.

    ``forge`` provides: ``change()`` -> {open, head_sha, fork}; ``find_comment()`` -> (id, body)
    or (None, None) among comments the publishing identity wrote; ``compare(base, head)`` ->
    (ancestry, touched paths); ``upsert(comment_id, body)`` -> id.
    """
    change = forge.change()
    if not change["open"]:
        return PublishResult("skipped", "the pull/merge request is closed")
    if change["head_sha"] != report["head_sha"]:
        return PublishResult("skipped", "stale report: the head moved since this review ran")
    if change["fork"] and not allow_forks:
        return PublishResult("skipped", "fork change: publishing fork results is disabled")
    comment_id, body = forge.find_comment()
    state = decode_state(body) if body else None
    prior_sha = (state or {}).get("reviewed_sha")
    ancestry, touched = ("unknown", set())
    if prior_sha and report["status"] == "ok":
        ancestry, touched = forge.compare(prior_sha, report["head_sha"])
    rec = reconcile(state, report, ancestry, touched)
    if rec.mode == "duplicate":
        reason = ("duplicate: this head was already reviewed" if report["status"] == "ok" else
                  f"duplicate: this head's {report['status']} attempt is already recorded; earlier findings stay unverified")
        return PublishResult("skipped", reason, rec.mode, comment_id)
    new_state = next_state(state, report, rec)
    rendered = render_comment(report, rec, new_state, prior_sha)
    if dry_run:
        return PublishResult("would-update" if comment_id else "would-create", "", rec.mode, comment_id, rendered)
    new_id = forge.upsert(comment_id, rendered)
    return PublishResult("updated" if comment_id else "created", "", rec.mode, new_id, rendered)
