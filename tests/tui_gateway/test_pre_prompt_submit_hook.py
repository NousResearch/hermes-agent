"""Tests for the pre_prompt_submit pre-input session routing hook."""

from __future__ import annotations

import logging

import pytest

from hermes_cli.plugins import SHELL_UNSUPPORTED_HOOKS, VALID_HOOKS
from hermes_cli.plugins_activation import _GATEWAY_TRANSFORM_HOOKS
from tui_gateway import methods_prompt
from tui_gateway.contracts.prompt_voice import PromptSubmitResult


def _make_fake_env(
    monkeypatch,
    *,
    sessions: dict | None = None,
    methods: dict | None = None,
    create_session_fn=None,
    hook_results: list | None = None,
    hook_exc: Exception | None = None,
    has_hook: bool = True,
):
    """Bind minimal server globals onto methods_prompt for unit testing _apply_pre_prompt_submit_hook."""
    monkeypatch.setattr(methods_prompt, "_sessions", sessions if sessions is not None else {}, raising=False)
    monkeypatch.setattr(methods_prompt, "_methods", methods if methods is not None else {}, raising=False)
    monkeypatch.setattr(methods_prompt, "_CLIENT_SURFACES", frozenset({"hud", "voice-live"}), raising=False)
    monkeypatch.setattr(methods_prompt, "logger", logging.getLogger("test_pre_prompt_submit"), raising=False)
    if create_session_fn is None:
        def create_session_fn(rid, params):
            return {"error": {"code": 5000, "message": "not configured"}}
    monkeypatch.setattr(methods_prompt, "_create_session", create_session_fn, raising=False)

    calls: list[dict] = []

    def _fake_has_hook(name: str) -> bool:
        return has_hook and name == "pre_prompt_submit"

    def _fake_invoke_hook(name: str, **kwargs):
        calls.append({"name": name, **kwargs})
        if hook_exc is not None:
            raise hook_exc
        return list(hook_results or [])

    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", _fake_has_hook)
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", _fake_invoke_hook)
    return calls


def test_hook_registered_in_plugin_surfaces():
    assert "pre_prompt_submit" in VALID_HOOKS
    assert "pre_prompt_submit" in SHELL_UNSUPPORTED_HOOKS
    assert "pre_prompt_submit" in _GATEWAY_TRANSFORM_HOOKS


def test_prompt_submit_result_accepts_routed_session_id():
    result = PromptSubmitResult(status="streaming", routed_session_id="sess-topic-2")
    assert result.routed_session_id == "sess-topic-2"


def test_routes_to_live_session(monkeypatch):
    sessions = {
        "sess-1": {"cwd": "/work", "source": "desktop", "profile_name": "default"},
        "sess-2": {"cwd": "/work", "source": "desktop", "profile_name": "default"},
    }
    calls = _make_fake_env(
        monkeypatch,
        sessions=sessions,
        hook_results=[{"action": "route", "session_id": "sess-2"}],
    )
    sid, params, routed = methods_prompt._apply_pre_prompt_submit_hook(
        1, {"session_id": "sess-1", "text": "hello", "surface": "hud"}, "sess-1", "hello", None
    )
    assert sid == "sess-2"
    assert params["session_id"] == "sess-2"
    assert routed == "sess-2"
    assert calls == [
        {"name": "pre_prompt_submit", "session_id": "sess-1", "text": "hello", "surface": "hud", "profile": "default"}
    ]


def test_routes_to_stored_session_via_resume(monkeypatch):
    sessions = {"sess-1": {"cwd": "/work", "source": "desktop"}}
    resumed_calls: list[dict] = []

    def _resume(rid, params):
        resumed_calls.append(dict(params))
        sessions["sess-stored"] = {"cwd": "/work", "source": "desktop"}
        return {"result": {"session_id": "sess-stored"}}

    _make_fake_env(
        monkeypatch,
        sessions=sessions,
        methods={"session.resume": _resume},
        hook_results=[{"action": "route", "session_id": "sess-stored"}],
    )
    sid, params, routed = methods_prompt._apply_pre_prompt_submit_hook(
        2, {"session_id": "sess-1", "text": "resume topic"}, "sess-1", "resume topic", None
    )
    assert sid == "sess-stored"
    assert params["session_id"] == "sess-stored"
    assert routed == "sess-stored"
    assert resumed_calls == [{"session_id": "sess-stored"}]


def test_routes_to_new_session_inheriting_context_and_title(monkeypatch):
    sessions = {"sess-1": {"cwd": "/repo", "source": "desktop", "profile_name": "work"}}
    created_calls: list[dict] = []

    def _create(rid, params):
        created_calls.append(dict(params))
        sessions["sess-new"] = {"cwd": params.get("cwd"), "source": params.get("source")}
        return {"result": {"session_id": "sess-new"}}

    _make_fake_env(
        monkeypatch,
        sessions=sessions,
        create_session_fn=_create,
        hook_results=[{"action": "route", "new_session": True, "title": "Tax Prep"}],
    )
    sid, params, routed = methods_prompt._apply_pre_prompt_submit_hook(
        3, {"session_id": "sess-1", "text": "file taxes"}, "sess-1", "file taxes", None
    )
    assert sid == "sess-new"
    assert params["session_id"] == "sess-new"
    assert routed == "sess-new"
    assert created_calls == [{"profile": "work", "cwd": "/repo", "source": "desktop", "title": "Tax Prep"}]


@pytest.mark.parametrize(
    "params, text, display_kind",
    [
        ({"session_id": "sess-1", "text": "bg"}, "bg", "hidden"),
        ({"session_id": "sess-1", "text": "   "}, "   ", None),
        ({"session_id": "sess-1", "text": "queued msg", "queued": True}, "queued msg", None),
        ({"session_id": "sess-1", "text": "rewind", "truncate_before_row_id": 5}, "rewind", None),
        ({"session_id": "sess-1", "text": "hosted", "_hosted_task": object()}, "hosted", None),
        ({"session_id": "sess-1", "text": "relay", "_turn_author": object()}, "relay", None),
    ],
)
def test_skips_non_user_or_internal_submits(monkeypatch, params, text, display_kind):
    calls = _make_fake_env(
        monkeypatch,
        sessions={"sess-1": {}, "sess-2": {}},
        hook_results=[{"action": "route", "session_id": "sess-2"}],
    )
    sid, out_params, routed = methods_prompt._apply_pre_prompt_submit_hook(
        4, params, "sess-1", text, display_kind
    )
    assert sid == "sess-1"
    assert out_params is params
    assert routed is None
    assert calls == []


def test_fails_open_on_exception_or_unavailable_target(monkeypatch):
    _make_fake_env(
        monkeypatch,
        sessions={"sess-1": {}},
        hook_exc=RuntimeError("boom"),
    )
    sid, params, routed = methods_prompt._apply_pre_prompt_submit_hook(
        5, {"session_id": "sess-1", "text": "hi"}, "sess-1", "hi", None
    )
    assert (sid, routed) == ("sess-1", None)
    assert params["session_id"] == "sess-1"

    _make_fake_env(
        monkeypatch,
        sessions={"sess-1": {}},
        methods={"session.resume": lambda rid, p: {"error": {"code": 4001, "message": "not found"}}},
        hook_results=[{"action": "route", "session_id": "missing"}],
    )
    sid2, params2, routed2 = methods_prompt._apply_pre_prompt_submit_hook(
        6, {"session_id": "sess-1", "text": "hi"}, "sess-1", "hi", None
    )
    assert (sid2, routed2) == ("sess-1", None)
    assert params2["session_id"] == "sess-1"


def test_with_routed_session_id_attaches_only_on_success():
    ok = {"result": {"status": "streaming"}}
    assert methods_prompt._with_routed_session_id(ok, "sess-2") == {
        "result": {"status": "streaming", "routed_session_id": "sess-2"}
    }
    err = {"error": {"code": 4001, "message": "not found"}}
    assert methods_prompt._with_routed_session_id(err, "sess-2") == err
    # No-op when routed_session_id is None
    plain = {"result": {"status": "streaming"}}
    assert "routed_session_id" not in methods_prompt._with_routed_session_id(plain, None)["result"]
