"""auto-resume plugin — continue a session by itself when its usage limit resets.

``/autoresume on`` saves the calling session. When a turn of that session stops on a usage limit,
``on_session_end`` schedules a one-shot cron job for the reset time; the job (``resume_session.py``)
reopens the session and tells the agent to continue.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from agent import account_usage
from agent.runtime_cwd import resolve_agent_cwd
from gateway.session_context import get_session_env
from hermes_constants import get_hermes_home
from utils import atomic_json_write, read_json_or_empty

logger = logging.getLogger(__name__)

_ON = "Auto-resume is ON. If a usage limit is hit, I will schedule a one-time task to resume when it resets."
_OFF = "Auto-resume is OFF."
_RESET_MARGIN_SECONDS = 10
_UNKNOWN_RESET_SECONDS = 300
_MAX_GUESSES = 2  # the five-minute guess and one re-check
# Hermes reports a plan limit without a reset time as "billing", and a routed provider's 429 as
# "upstream_rate_limit". An account that is out of credit also lands here: two guesses, then it stops.
_LIMIT_CLASSES = frozenset({"rate_limit", "upstream_rate_limit", "billing"})

_LOG_TAIL_BYTES = 256 * 1024
_LOG_MAX_AGE_SECONDS = 600
_RESETS_IN = re.compile(r"(?:resets_in_seconds|retry[-_ ]after)\W{1,4}(\d+(?:\.\d+)?)", re.IGNORECASE)
_RESETS_AT = re.compile(
    r"resets?_at\W{1,4}(\d{4}-\d\d-\d\dT[\d:.]+(?:Z|[+-]\d\d:?\d\d)?|\d{10}(?:\.\d+)?)", re.IGNORECASE)


def _state_path() -> Path:
    return get_hermes_home() / "auto-resume-state.json"


def _read_state() -> dict[str, Any]:
    """``resume_at`` is when the current job may run; the job's script does nothing without it, so a
    job that is already due when its resume becomes obsolete stays harmless."""
    return {"enabled": False, "session_id": "", "workdir": "", "session_key": "", "deliver": "local",
            "guesses": 0, "resume_at": None, **read_json_or_empty(_state_path())}


def _save_state(state: dict[str, Any]) -> None:
    atomic_json_write(_state_path(), state)


def _job_name(state: dict[str, Any]) -> str:
    return f"auto-resume-{state['session_id']}"


def _delivery_target(platform: str, source: Any) -> str:
    """The chat that gets the resumed answer. A local session shows it in its own history instead."""
    if source is None or platform == "local":
        return "local"
    return ":".join(str(part) for part in (platform, source.chat_id, source.thread_id) if part)


def _reset_from_usage(provider: str | None) -> float | None:
    """When the provider's used-up plan windows have all reopened, from its usage endpoint."""
    snapshot = account_usage.fetch_account_usage(provider, read_only=True) if provider else None
    full = [(w.scope, w.reset_at.timestamp()) for w in (snapshot.windows if snapshot else ())
            if w.reset_at and (w.used_percent or 0) >= 100]
    # A full single-model window may belong to another model, so it counts only on its own.
    account = [reset for scope, reset in full if scope == "account"]
    return max(account or [reset for _, reset in full], default=None)


def _reset_in_line(line: str, logged_at: float) -> float | None:
    if match := _RESETS_AT.search(line):
        value = match[1]
        return datetime.fromisoformat(value).timestamp() if "T" in value.upper() else float(value)
    match = _RESETS_IN.search(line)
    return logged_at + float(match[1]) if match else None


def _reset_from_log(session_id: str) -> float | None:
    """The newest reset time ``agent.log`` recorded for this session in the last ten minutes."""
    try:
        with (get_hermes_home() / "logs" / "agent.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2) - _LOG_TAIL_BYTES))
            lines = log.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if session_id not in line:
            continue
        try:
            logged_at = datetime.fromisoformat(line[:19]).timestamp()
            if logged_at < time.time() - _LOG_MAX_AGE_SECONDS:
                return None
            reset = _reset_in_line(line, logged_at)
        except ValueError:
            continue
        if reset is not None:
            return reset
    return None


class AutoResume:
    def __init__(self, ctx: Any) -> None:
        self._ctx = ctx
        self._lock = threading.Lock()
        self._failed_provider: dict[str, str] = {}  # session id -> provider of its last failed request

    def _cron(self, action: str, **args: Any) -> dict[str, Any]:
        result = json.loads(self._ctx.dispatch_tool("cronjob_manage", {"action": action, **args}))
        if not result.get("success"):
            raise RuntimeError(f"cron {action} failed: {result.get('error')}")
        return result

    def _pending_job(self, state: dict[str, Any]) -> dict[str, Any] | None:
        """The session's job that has not started. A running one is left out: removing it kills the run."""
        for job in self._cron("list")["jobs"]:
            if (job["name"] == _job_name(state) and job["next_run_at"]
                    and datetime.fromisoformat(job["next_run_at"]).timestamp() > time.time()):
                return job
        return None

    def _cancel(self, state: dict[str, Any]) -> None:
        if job := self._pending_job(state):
            self._cron("remove", job_id=job["job_id"])

    def command(self, raw_args: str, *, session_id: str = "", session_key: str = "", platform: str = "",
                source: Any = None) -> str:
        action = raw_args.strip().lower()
        with self._lock:
            state = _read_state()
            if action == "on":
                moved = state["session_id"] != session_id
                if moved:
                    self._cancel(state)
                _save_state({
                    "enabled": True, "session_id": session_id, "workdir": str(resolve_agent_cwd()),
                    "session_key": session_key, "deliver": _delivery_target(platform, source), "guesses": 0,
                    "resume_at": None if moved else state["resume_at"]})
                return _ON
            if action == "off":
                _save_state({**state, "enabled": False, "resume_at": None})
                self._cancel(state)
                return _OFF
            if action:
                return "Usage: /autoresume [on|off]"
            if not state["enabled"]:
                return _OFF
            job = self._pending_job(state)
        if job is None:
            return "Auto-resume is ON. No resume is scheduled."
        run_at = datetime.fromisoformat(job["next_run_at"]).astimezone()
        return f"Auto-resume is ON. Resume scheduled for {run_at:%Y-%m-%d %H:%M}."

    def on_api_request_error(self, *, session_id: str, provider: str, **_: Any) -> None:
        self._failed_provider[session_id] = provider

    def on_session_end(self, *, session_id: str, completed: bool = False, failure_class: str | None = None,
                       failure_resets_at: float | None = None, **_: Any) -> None:
        provider = self._failed_provider.pop(session_id, None)
        with self._lock:
            state = _read_state()
            if not state["enabled"]:
                return
            if not state["session_id"] and state["session_key"] == get_session_env("HERMES_SESSION_KEY"):
                state["session_id"] = session_id  # turned on before the chat had a session
                _save_state(state)
            if state["session_id"] != session_id:
                return
            if completed:
                self._cancel(state)
                if state["guesses"] or state["resume_at"]:
                    _save_state({**state, "guesses": 0, "resume_at": None})
            elif failure_class in _LIMIT_CLASSES:
                # Hermes binds the session's own folder during a turn, not while a slash command runs.
                state["workdir"] = self._ctx.session_cwd() or state["workdir"]
                self._schedule(
                    state, failure_resets_at or _reset_from_usage(provider) or _reset_from_log(session_id))

    def _schedule(self, state: dict[str, Any], resets_at: float | None) -> None:
        if self._pending_job(state):
            return
        now = time.time()
        if resets_at is None or resets_at <= now:
            if state["guesses"] >= _MAX_GUESSES:
                logger.warning("auto-resume: %s is still limited and no reset time is known; giving up",
                               state["session_id"])
                return
            state["guesses"] += 1
            run_at = int(now + _UNKNOWN_RESET_SECONDS)
        else:
            run_at = int(resets_at + _RESET_MARGIN_SECONDS)
        script = get_hermes_home() / "scripts" / "auto_resume_session.py"
        script.parent.mkdir(exist_ok=True)
        shutil.copyfile(Path(__file__).with_name("resume_session.py"), script)
        # catch_up: a machine asleep at the reset time resumes when it wakes.
        self._cron("create", name=_job_name(state), script=script.name, no_agent=True, repeat=1, catch_up=True,
                   schedule=datetime.fromtimestamp(run_at).astimezone().isoformat(), workdir=state["workdir"],
                   deliver=state["deliver"], wrap_response="off")
        _save_state({**state, "resume_at": run_at})
        logger.info("auto-resume: %s resumes at %s", state["session_id"], datetime.fromtimestamp(run_at))


def register(ctx: Any) -> None:
    plugin = AutoResume(ctx)
    ctx.register_command("autoresume", plugin.command, args_hint="[on|off]",
                         description="Resume this session by itself when a usage limit resets")
    ctx.register_hook("api_request_error", plugin.on_api_request_error)
    ctx.register_hook("on_session_end", plugin.on_session_end)
