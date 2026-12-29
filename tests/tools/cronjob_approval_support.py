"""Shared fixtures and helpers for the cronjob approval tests (create, edit and quote review)."""


import contextlib
import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

import model_tools  # discovery registers cronjob_manage
from tools import terminal_tool
from tools.registry import registry


_CREATE = {"action": "create", "schedule": "every day at 8am", "repeat": 3, "name": "Water",
           "prompt": "Remind the user to drink a glass of water."}


def cron_store_env(tmp_path, monkeypatch):
    """The body of each test module's ``cron_store`` fixture: a private cron store, no ask context."""
    from cron import jobs
    for name in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_SESSION_PLATFORM",
                 "HERMES_SINGLE_QUERY_SESSION", "HERMES_YOLO_MODE"):
        monkeypatch.delenv(name, raising=False)
    with jobs.use_cron_store(tmp_path):
        yield jobs
    terminal_tool.set_approval_callback(None)
    from approval.gate import clear_session
    from approval.context import get_current_session_key
    clear_session(get_current_session_key())  # an "allow new jobs" grant must not outlive its test


def _asking(monkeypatch, answer, late=False):
    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", **_):
        asked.append((kind, description))
        if late:  # the user answers an hour after the card appeared
            from cron import jobs
            real_now = jobs._hermes_now
            monkeypatch.setattr(jobs, "_hermes_now", lambda: real_now() + timedelta(hours=1))
        return answer
    terminal_tool.set_approval_callback(callback)
    return asked


def _local(iso):
    from hermes_time import now as hermes_now
    return datetime.fromisoformat(iso).astimezone(hermes_now().tzinfo).strftime("%a %b %d %H:%M %Z")


def _mode_off(monkeypatch):
    from approval import context as approval_context
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")


def _api_server_stream(monkeypatch):
    """A streaming /v1/chat/completions turn: the gateway's ask flag plus a registered notifier."""
    from approval import gate as approval
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "api_server")
    monkeypatch.setattr(approval, "_gateway_notify_cb", lambda _k: (lambda *_a: None))


def _kanban_worker(monkeypatch):
    from gateway import session_policy
    monkeypatch.setattr(session_policy, "active_policy", lambda: SimpleNamespace(source="kanban", request_json="{}"))


_NO_CARD_CONTEXTS = {
    "no_ui": lambda mp: mp.delenv("HERMES_INTERACTIVE"),
    "api_server": _api_server_stream, "kanban": _kanban_worker,
}


def _no_card_context(monkeypatch, how):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    _NO_CARD_CONTEXTS[how](monkeypatch)


def _existing_job(cron_store):
    return cron_store.create_job(prompt="Remind the user to drink a glass of water.", schedule="every day at 8am",
                                 name="Water", repeat=3)


class _Kept(str):
    """A batched card's answer that keeps only some jobs (``include``, 1-based)."""

    def __new__(cls, value, include):
        obj = super().__new__(cls, value)
        obj.include = include
        return obj


def _asking_batch(monkeypatch, answer):
    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", jobs=None, allow_permanent=True, **_):
        asked.append((kind, description, jobs, allow_permanent))
        return answer
    terminal_tool.set_approval_callback(callback)
    return asked


@contextlib.contextmanager
def _user_said(text):
    from agent.subagent_lifecycle import bind_subagent_parent
    with bind_subagent_parent(SimpleNamespace(_turn_user_request=text)):
        yield


def _in_turn(*creates, session="sess-turn"):
    """Dispatch *creates* inside one turn (``turn_job_proposals``): proposals wait for its one end card."""
    from tools.cronjob_turn_proposals import turn_job_proposals
    with turn_job_proposals(SimpleNamespace(session_id=session)) as turn:
        results = [json.loads(registry.dispatch("cronjob_manage", c)) for c in creates]
        turn.result = {"completed": True}
    return results


def _replacing(monkeypatch, path, code, answer="once"):
    """A card answered after the script file it showed was replaced."""
    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, *, kind="command", **_):
        asked.append(description)
        path.write_text(code, encoding="utf-8")
        return answer
    terminal_tool.set_approval_callback(callback)
    return asked


def _answered_after(monkeypatch, change):
    """A card allowed once *change* has run while it waited."""
    asked = []
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def callback(command, description, **_):
        asked.append(description)
        change()
        return "once"
    terminal_tool.set_approval_callback(callback)
    return asked


def _main_model(name):
    """Make ``model-<name>`` on its own named endpoint the main model, in the profile's real config.yaml."""
    from hermes_constants import get_hermes_home
    endpoints = [{"name": n, "base_url": f"http://{n}.invalid/v1", "api_key": "test-key"} for n in ("one", "two")]
    (get_hermes_home() / "config.yaml").write_text(json.dumps({
        "model": {"default": f"model-{name}", "provider": f"custom:{name}"}, "custom_providers": endpoints}),
        encoding="utf-8")


def _release_link(tmp_path):
    """``current -> release1`` beside ``release2``: ``(link, release1, release2)``."""
    old, new, link = tmp_path / "release1", tmp_path / "release2", tmp_path / "current"
    old.mkdir()
    new.mkdir()
    link.symlink_to(old, target_is_directory=True)
    return link, old, new


def _repoint(link, target):
    link.unlink()
    link.symlink_to(target, target_is_directory=True)


def _script(code="print(1)\n"):
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "scripts").mkdir(parents=True, exist_ok=True)
    path = get_hermes_home() / "scripts" / "check.py"
    path.write_text(code, encoding="utf-8")
    return path


def _edit_answered_after(cron_store, monkeypatch, wait, *, ran=False):
    """Edit a job to every 2h with the clock frozen at T0; the card is answered *wait* later."""
    job = _existing_job(cron_store)
    t0 = cron_store._hermes_now().replace(microsecond=0)
    monkeypatch.setattr(cron_store, "_hermes_now", lambda: t0)
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")

    def answer(*_a, **_k):
        if ran:  # the scheduler finished a run while the card waited
            cron_store.update_job(job["id"], {"last_run_at": (t0 + timedelta(minutes=5)).isoformat(),
                                              "repeat": {"times": 3, "completed": 1}})
        monkeypatch.setattr(cron_store, "_hermes_now", lambda: t0 + wait)
        return "once"
    terminal_tool.set_approval_callback(answer)
    result = json.loads(registry.dispatch("cronjob_manage", {"action": "update", "job_id": job["id"],
                                                             "schedule": "every 2h"}))
    assert result["success"] is True, result
    return t0, cron_store._parse_aware(cron_store.get_job(job["id"])["next_run_at"])
