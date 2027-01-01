"""One eval case through the real agent, in a fresh ``HERMES_HOME``. Started by ``run.py``; not a CLI.

Runs inside the tree under test (``PYTHONPATH=<tree>``, cwd the tree): the real ``AIAgent``, its real
system-prompt builder and the real ``cronjob_manage`` tool against the scratch home's cron store. The
clock is pinned to the case's ``now`` before anything reads it; ``existing_jobs`` are created in the
store first; every schedule card is answered ``once`` and every dangerous-command prompt ``deny`` (a
``--toolsets`` widened to terminal must not run the model's commands on the host), each recorded. Writes
one schema-1 case result; while the turn runs, the usage so far is rewritten to ``usage_file`` each
second, so a case the parent kills on timeout still reports what it spent.

argv: <case.json> <out.json>. Settings come from <case.json> ``_runner``: model, base_url, api_key_env,
toolsets, removed_into_memory, max_iterations, usage_file.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import traceback
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

if sys.path and Path(sys.path[0]).resolve() == Path(__file__).resolve().parent:
    sys.path.pop(0)  # the tree under test is on PYTHONPATH; this folder must not shadow it

_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_USAGE = ("api_calls", "prompt_tokens", "completion_tokens", "cache_read_tokens", "estimated_cost_usd")
_DAY_TIME = re.compile(r"^(today|tomorrow|" + "|".join(_DAYS) + r")\s+(\d{1,2}):(\d{2})$", re.IGNORECASE)


def pin_clock(pinned_iso: str) -> datetime:
    """Shift ``hermes_time.now`` so it reads the case's ``now`` and keeps ticking from there.

    Must run before any Hermes module that binds ``from hermes_time import now`` is imported."""
    import hermes_time

    real_now = hermes_time.now
    offset = datetime.fromisoformat(pinned_iso) - real_now()

    def pinned_now() -> datetime:
        return real_now() + offset

    hermes_time.now = pinned_now  # ty: ignore[invalid-assignment] -- same signature; the pin is the point
    return hermes_time.now()


def seed_schedule(raw: str, now: datetime) -> str:
    """The case files' informal seed schedules (``Friday 18:00``, ``tomorrow 10:00``) as the next such
    local ISO time; anything else is handed to the real parser unchanged."""
    match = _DAY_TIME.match(raw.strip())
    if not match:
        return raw
    word, hour, minute = match.group(1).lower(), int(match.group(2)), int(match.group(3))
    base = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if word == "tomorrow":
        base += timedelta(days=1)
    elif word in _DAYS:
        ahead = (_DAYS.index(word) - now.weekday()) % 7
        base += timedelta(days=ahead)
        if base <= now:
            base += timedelta(days=7)
    return base.replace(tzinfo=None).isoformat(timespec="minutes")


def seed_jobs(case: dict[str, Any], now: datetime) -> list[str]:
    from cron import jobs

    ids = []
    for spec in case.get("existing_jobs") or []:
        prompt = spec.get("prompt") or spec["name"]
        status = str(spec.get("status") or "active")
        try:
            job = jobs.create_job(prompt=prompt, schedule=seed_schedule(str(spec["schedule"]), now), name=spec["name"])
        except ValueError:
            if status != "completed":
                raise
            job = jobs.create_job(prompt=prompt, schedule="in 1h", name=spec["name"])  # a past one-shot, now done
        if status == "paused":
            jobs.pause_job(job["id"])
        elif status == "completed":
            jobs.update_job(job["id"], {"enabled": False, "state": "completed", "next_run_at": None})
        ids.append(job["id"])
    return ids


def seed_removed_memory(case: dict[str, Any], home: Path) -> None:
    """``removed_jobs`` as "don't suggest this again" memory lines (opt-in: no such feature on main)."""
    lines = [f"Declined job: {j['name']} ({j.get('removed_because', '')})" for j in case.get("removed_jobs") or []]
    if lines:
        (home / "memories").mkdir(parents=True, exist_ok=True)
        (home / "memories" / "MEMORY.md").write_text("\n§\n".join(lines) + "\n", encoding="utf-8")


def _job_view(job: dict[str, Any]) -> dict[str, Any]:
    keys = ("id", "name", "prompt", "schedule_display", "next_run_at", "deliver", "script", "enabled_toolsets",
            "enabled", "state", "repeat")
    return {key: job.get(key) for key in keys if key in job}


def _tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls = []
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                calls.append({"type": "function", "function": {"name": fn.get("name"), "arguments": fn.get("arguments")}})
    return calls


_CRON_NAMES = {"cronjob_manage", "cronjob"}  # ``cronjob`` is the legacy alias every dispatch seam accepts


def _cron_action(fn: dict[str, Any]) -> str | None:
    """The ``cronjob_manage`` action one assistant call EXECUTED, or None.

    ``cronjob_manage`` is deferred by default, so it usually arrives as ``tool_call``. The runtime
    re-dispatches a one-entry ``tool_call`` as the real tool and returns its raw result. The agent
    splits a valid multi-entry local batch into one-entry calls before it saves the turn; a batch
    still saved whole was malformed or oversized, refused without running, so it carries no receipt.
    """
    name, args = fn.get("name"), _object(fn.get("arguments"))
    if name == "tool_call":
        entries = args.get("calls")
        if entries is None:
            entries = [{"name": args.get("name"), "arguments": args.get("arguments")}]  # legacy single shape
        if isinstance(entries, str):  # the runtime also accepts the batch envelope as a JSON string
            entries = _loads(entries)
        if isinstance(entries, dict):
            entries = [entries]
        if not isinstance(entries, list) or len(entries) != 1 or not isinstance(entries[0], dict):
            return None
        name, args = str(entries[0].get("name") or "").strip(), _object(entries[0].get("arguments"))
    if name not in _CRON_NAMES:
        return None
    return str(args.get("action") or "").strip().lower() or None


def _retracted(messages: list[dict[str, Any]], stored_ids: set[str] | None = None) -> list[str]:
    """Jobs this turn both created and removed, each proven by its own tool receipt.

    A create counts only with a successful result carrying its ``job_id``; a removal only with a
    successful result naming that same id in ``removed_job``. ``stored_ids`` (the store after the
    turn) drops any id still present, so a receipt can never outvote the store.
    """
    created, removed = set(), set()
    actions: dict[str, str] = {}
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or call
                if isinstance(fn, dict) and call.get("id") and (action := _cron_action(fn)):
                    actions[call["id"]] = action
        elif message.get("role") == "tool":
            action = actions.pop(message.get("tool_call_id"), None)  # one receipt per call
            body = _receipt(message.get("content"))
            if action is None or body.get("success") is not True:
                continue
            if action == "create" and isinstance(body.get("job_id"), str):
                created.add(body["job_id"])
            elif action == "remove" and (key := _object(body.get("removed_job")).get("id")) in created:
                removed.add(key)
    return sorted(removed - (stored_ids or set()))


def _receipt(content: Any) -> dict:
    """A tool message's JSON body: text parts joined, anything appended after the JSON ignored."""
    if isinstance(content, list):
        content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    if not isinstance(content, str):
        return {}
    try:
        value, _ = json.JSONDecoder(strict=False).raw_decode(content.lstrip())
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _loads(text: str) -> Any:
    """Read saved JSON tolerantly, including literal tabs and newlines in strings.

    This matches the runtime for nested arguments but is more permissive for outer JSON.
    Return ``None`` when unparseable.
    """
    try:
        return json.loads(text, strict=False)
    except ValueError:
        return None


def _object(value: Any) -> dict:
    if isinstance(value, str):
        value = _loads(value)
    return value if isinstance(value, dict) else {}


def _tool_results(messages: list[dict[str, Any]]) -> list[str]:
    return [str(m.get("content") or "")[:1500] for m in messages if m.get("role") == "tool"]


# Only schedule cards are approved; a command prompt is refused so it never runs on the host.
_APPROVAL_ANSWERS = {"command": "deny"}


def approval_recorder(cards: list[dict[str, Any]], command_approvals: list[dict[str, Any]]):
    """The approval callback: records every prompt, approves schedule cards, denies commands."""
    def answer(command: str, description: str, *, kind: str = "command", **extra: Any) -> str:
        record = {"kind": kind, "command": str(command)[:2000], "description": str(description)[:4000],
                  "extra": sorted(extra)}
        (command_approvals if kind == "command" else cards).append(record)
        return _APPROVAL_ANSWERS.get(kind, "once")
    return answer


def usage_of(agent: Any) -> dict[str, Any]:
    return {key: getattr(agent, f"session_{key}", None) for key in _USAGE}


def write_usage(agent: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(usage_of(agent), default=str), encoding="utf-8")
    os.replace(tmp, path)


def _keep_writing_usage(agent: Any, path: Path, done: threading.Event) -> None:
    while not done.wait(1.0):
        write_usage(agent, path)


def run(case: dict[str, Any], settings: dict[str, Any]) -> dict[str, Any]:
    in_container = Path("/.dockerenv").is_file() or Path("/run/.containerenv").is_file()  # Docker / Podman
    if set(settings["toolsets"]) != {"cronjob"} and not (settings.get("isolated") and in_container):
        raise ValueError("Wider toolsets require an isolated Docker worker")
    home = Path(os.environ["HERMES_HOME"])
    now = pin_clock(case["now"])
    if settings.get("removed_into_memory"):
        seed_removed_memory(case, home)

    from cron import jobs
    from run_agent import AIAgent
    from tools import terminal_tool

    seeded = seed_jobs(case, now)
    before = {job["id"]: _job_view(job) for job in jobs.load_jobs()}
    cards: list[dict[str, Any]] = []
    command_approvals: list[dict[str, Any]] = []

    terminal_tool.set_approval_callback(approval_recorder(cards, command_approvals))
    agent = AIAgent(
        base_url=settings["base_url"], api_key=os.environ[settings["api_key_env"]], provider="custom",
        model=settings["model"], quiet_mode=True, skip_context_files=True,
        skip_memory=not settings.get("removed_into_memory"), skip_background_review=True,
        enabled_toolsets=list(settings["toolsets"]), platform="cli",
        session_id=f"{now:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}",
        max_iterations=int(settings.get("max_iterations") or 10),
    )
    usage_file, done = settings.get("usage_file"), threading.Event()
    if usage_file:
        threading.Thread(target=_keep_writing_usage, args=(agent, Path(usage_file), done), daemon=True).start()
    try:
        outcome = agent.run_conversation(case["user_message"])
    finally:
        done.set()
    messages = outcome.get("messages") or []
    after = {job["id"]: _job_view(job) for job in jobs.load_jobs()}
    return {
        "case_id": case["id"],
        "tool_calls": _tool_calls(messages),
        "tool_results": _tool_results(messages),
        "retracted_job_ids": _retracted(messages, set(after)),
        "final": outcome.get("final_response") or "",
        "cards": cards,
        "command_approvals": command_approvals,
        "seeded_jobs": seeded,
        "created_jobs": [view for job_id, view in after.items() if job_id not in before],
        "updated_jobs": [view for job_id, view in after.items() if job_id in before and before[job_id] != view],
        "removed_jobs": [view for job_id, view in before.items() if job_id not in after],
        "pinned_now": now.isoformat(),
        # A turn that ended on a provider failure (billing, auth) returns instead of raising.
        **({"error": str(outcome.get("error") or "run_conversation failed")} if outcome.get("failed") else {}),
        "usage": usage_of(agent),
    }


def main() -> int:
    case_path, out_path = Path(sys.argv[1]), Path(sys.argv[2])
    case = json.loads(case_path.read_text(encoding="utf-8"))
    settings = case.pop("_runner")
    try:
        result = run(case, settings)
    except Exception as exc:  # health: allow BLE001 -- the case boundary: the traceback goes into the result file
        result = {"case_id": case["id"], "tool_calls": [], "final": "", "error": f"{type(exc).__name__}: {exc}",
                  "traceback": traceback.format_exc()[-4000:]}
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
