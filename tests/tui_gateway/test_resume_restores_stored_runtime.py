"""LIVE E2E (#103498): ``session.resume`` must rebuild with the STORED runtime.

Report shape: a chat stored as ``gemini-flash`` + thinking off is resumed
while the profile defaults are ``vision-exp`` + high. Pre-fix, the
recreated agent silently adopted the profile defaults:

* cold/deferred resume of a row WITHOUT a provider pin (default-routing
  shape) kept the model but rebuilt thinking from the profile (off→high);
* lazy resume dropped the whole stored runtime (model AND thinking).

Both go through the REAL ``session.resume`` dispatch with a REAL
``state.db`` row; the cold path additionally runs the REAL ``_make_agent``
→ ``AIAgent`` construction (offline-safe: the default route is a fake
local custom provider, same trick as test_stale_provider_resume_live.py).

Run:  scripts/run_tests.sh tests/tui_gateway/test_resume_restores_stored_runtime.py
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import pytest

STORED_MODEL = "gemini-flash"
THINKING_OFF = {"enabled": False}


def _reset_config_caches() -> None:
    import hermes_cli.config as hconfig

    hconfig._LOAD_CONFIG_CACHE.clear()
    hconfig._RAW_CONFIG_CACHE.clear()


@pytest.fixture()
def live_home(monkeypatch, tmp_path):
    """Isolated HERMES_HOME whose profile defaults differ from the stored row."""
    home = tmp_path / ".hermes"
    home.mkdir(parents=True)
    (home / "config.yaml").write_text(json.dumps({
        "model": {"default": "vision-exp", "provider": "custom:def"},
        "agent": {"reasoning_effort": "high"},
        "custom_providers": [
            {
                "name": "def",
                "base_url": "https://default.invalid/v1",
                "api_key": "fake-key-for-construction-only",
                "api_mode": "chat_completions",
            }
        ],
    }))
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home_token = set_hermes_home_override(str(home))

    for var in list(os.environ):
        if var.endswith("_API_KEY") or var in ("OPENROUTER_KEY", "NOUS_KEY"):
            monkeypatch.delenv(var, raising=False)

    _reset_config_caches()

    import hermes_state
    from tui_gateway import server

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", home / "state.db")
    monkeypatch.setattr(server, "_db", None, raising=False)
    monkeypatch.setattr(server, "_db_error", None, raising=False)
    monkeypatch.setattr(server, "_hermes_home", str(home), raising=False)
    yield home, server
    try:
        if server._db is not None:
            server._db.close()
    except Exception:
        pass
    server._db = None
    try:
        reset_hermes_home_override(home_token)
    except Exception:
        pass


def _seed_row(home: Path, *, model_config: dict) -> str:
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    sid = "s-" + uuid.uuid4().hex[:10]
    with open_persistence(profile_scope(home=home)) as db:
        seed_session(
            db, sid, "tui", model=STORED_MODEL, model_config=dict(model_config),
            title=f"stored-runtime {sid}",
        )
    return sid


def _close(server, resp) -> None:
    live_sid = (resp.get("result") or {}).get("session_id")
    if live_sid:
        server.handle_request({
            "id": "close",
            "method": "session.close",
            "params": {"session_id": live_sid},
        })


def _deferred_kwargs(server, record: dict) -> dict:
    """The kwargs the deferred first-prompt build gets for ``record`` — the copy rebound to server's globals."""
    return server._deferred_build_agent_kwargs(record, None)


class TestResumeRestoresStoredRuntime:
    def test_cold_resume_rebuilds_thinking_off_without_provider_pin(
        self,
        live_home,
    ):
        """Default-routing row (no provider pin): the rebuilt agent keeps
        the stored model AND the stored thinking-off, not the profile high."""
        home, server = live_home
        sid = _seed_row(
            home,
            model_config={
                "model": STORED_MODEL,
                "reasoning_config": dict(THINKING_OFF),
            },
        )
        resp = server.handle_request({
            "id": "rid",
            "method": "session.resume",
            "params": {"session_id": sid, "omit_messages": True},
        })
        try:
            assert "error" not in resp, f"resume failed live: {resp.get('error')}"
            record = server._sessions[resp["result"]["session_id"]]
            agent = server._make_agent(
                resp["result"]["session_id"],
                sid,
                **_deferred_kwargs(server, record),
            )
            assert agent.model == STORED_MODEL
            assert agent.reasoning_config == THINKING_OFF
        finally:
            _close(server, resp)

    def test_lazy_resume_carries_stored_runtime(self, live_home):
        """A lazy (watch) resume pins the stored runtime on the record so
        the deferred first-prompt build restores model + thinking."""
        home, server = live_home
        sid = _seed_row(
            home,
            model_config={
                "model": STORED_MODEL,
                "reasoning_config": dict(THINKING_OFF),
            },
        )
        resp = server.handle_request({
            "id": "rid",
            "method": "session.resume",
            "params": {"session_id": sid, "lazy": True, "omit_messages": True},
        })
        try:
            assert "error" not in resp, f"resume failed live: {resp.get('error')}"
            record = server._sessions[resp["result"]["session_id"]]
            overrides = record.get("resume_runtime_overrides") or {}
            assert (record.get("model_override") or {}).get("model") == STORED_MODEL
            assert overrides.get("reasoning_config_override") == THINKING_OFF
            assert (resp["result"].get("info") or {}).get("model") == STORED_MODEL
            kw = _deferred_kwargs(server, record)
            assert (kw.get("model_override") or {}).get("model") == STORED_MODEL
            assert kw.get("reasoning_config_override") == THINKING_OFF
        finally:
            _close(server, resp)

    def test_deferred_resume_restores_stored_runtime_when_provider_is_gone(self, live_home):
        """A row whose provider was renamed/removed keeps its stored model and
        thinking: only the dead provider pin may fall back."""
        home, server = live_home
        # Builtin profile route: a deleted custom provider cannot be healed back to one.
        (home / "config.yaml").write_text(json.dumps({"model": {"default": "vision-exp"}}))
        _reset_config_caches()
        sid = _seed_row(
            home,
            model_config={
                "model": STORED_MODEL,
                "provider": "removed-provider",
                "reasoning_config": dict(THINKING_OFF),
            },
        )
        resp = server.handle_request({
            "id": "rid",
            "method": "session.resume",
            "params": {"session_id": sid, "defer_history": True, "omit_messages": True},
        })
        try:
            assert "error" not in resp, f"resume failed live: {resp.get('error')}"
            record = server._sessions[resp["result"]["session_id"]]
            kw = _deferred_kwargs(server, record)
            assert (kw.get("model_override") or {}).get("model") == STORED_MODEL
            assert "provider_override" not in kw
            assert kw.get("reasoning_config_override") == THINKING_OFF
        finally:
            _close(server, resp)

    def test_follow_profile_session_still_follows_the_profile(self, live_home):
        """A Bot-Chat row follows the member profile by design: no runtime pinned."""
        home, server = live_home
        sid = _seed_row(home, model_config={"follow_profile_config": True})
        resp = server.handle_request({
            "id": "rid",
            "method": "session.resume",
            "params": {"session_id": sid, "lazy": True, "omit_messages": True},
        })
        try:
            assert "error" not in resp, f"resume failed live: {resp.get('error')}"
            record = server._sessions[resp["result"]["session_id"]]
            assert record.get("follow_profile_config") is True
            assert not record.get("resume_runtime_overrides")
            kw = _deferred_kwargs(server, record)
            assert "model_override" not in kw
            assert "reasoning_config_override" not in kw
        finally:
            _close(server, resp)
