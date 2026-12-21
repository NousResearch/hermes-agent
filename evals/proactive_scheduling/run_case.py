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


def _retracted(messages: list[dict[str, Any]]) -> list[str]:
    """Count only a confirmed create followed by a confirmed removal of the very same id."""
    created, removed = set(), set()
    actions = {}
    for message in messages:
        if message.get("role") == "assistant":
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or call
                if fn.get("name") == "cronjob_manage" and call.get("id"):
                    args = _object(fn.get("arguments"))
                    actions[call["id"]] = args.get("action")
        elif message.get("role") == "tool":
            action = actions.get(message.get("tool_call_id"))
            body = _object(message.get("content"))
            if body.get("success") is not True:
                continue
            if action == "create" and isinstance(body.get("job_id"), str):
                created.add(body["job_id"])
            if action == "remove" and (key := _object(body.get("removed_job")).get("id")) in created:
                removed.add(key)
    return sorted(removed)


def _object(value: Any) -> dict:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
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
    if set(settings["toolsets"]) != {"cronjob"} and not (settings.get("isolated") and Path("/.dockerenv").is_file()):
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
        "retracted_job_ids": _retracted(messages),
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
