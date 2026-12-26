"""Regression tests for #173520: mid-turn model switches preserve reasoning_effort,
apply during turn settle before settled session.info, sync with follow-up reasoning
changes, and clear on later idle switches."""

from __future__ import annotations

import threading
import time
import types

import pytest

from tui_gateway import server


def _make_agent(
    *,
    model: str = "openai/gpt-5.2",
    provider: str = "openai",
    reasoning_config: dict | None = None,
    api_mode: str = "openai_responses",
    base_url: str = "https://api.openai.com/v1",
):
    class _FakeAgent:
        def __init__(self):
            self.model = model
            self.provider = provider
            self.requested_provider = provider
            self.reasoning_config = dict(reasoning_config) if reasoning_config is not None else {"enabled": True, "effort": "medium"}
            self.api_mode = api_mode
            self.base_url = base_url
            self.api_key = "test-key"
            self.tools = []
            self.session_id = "sess-key-1"
            self.service_tier = None
            self.interim_assistant_callback = None
            self.switched: list[dict] = []

        def switch_model(self, *, new_model, new_provider, api_key="", base_url="", api_mode="", capabilities=None):
            self.switched.append({"model": new_model, "provider": new_provider})
            self.model = new_model
            self.provider = new_provider
            self.requested_provider = new_provider
            self.api_key = api_key
            self.base_url = base_url
            self.api_mode = api_mode
            # Mirror AIAgent.switch_model resetting reasoning_config to config default before _apply_switch_reasoning.
            self.reasoning_config = {"enabled": True, "effort": "medium"}

    return _FakeAgent()


def _make_session(agent=None, **extra):
    ready = threading.Event()
    if agent is not None:
        ready.set()
    base = {
        "agent": agent,
        "agent_ready": ready,
        "session_key": "sess-key-1",
        "history": [],
        "history_version": 0,
        "history_lock": threading.Lock(),
        "running": False,
        "attached_images": [],
        "image_counter": 0,
        "cols": 80,
        "slash_worker": None,
        "show_reasoning": False,
        "tool_progress_mode": "all",
        "inflight_turn": None,
        "created_at": time.time(),
        "last_active": time.time(),
    }
    base.update(extra)
    return base


def _fake_switch_result(new_model: str, target_provider: str, *, base_url: str = "https://api.openai.com/v1", api_mode: str = "openai_responses"):
    return types.SimpleNamespace(
        success=True,
        error_message="",
        new_model=new_model,
        target_provider=target_provider,
        api_key="test-key",
        base_url=base_url,
        api_mode=api_mode,
        warning_message="",
        model_info=None,
        runtime_capabilities=None,
    )


class TestPendingSwitchPreservesReasoningEffort:
    def test_mid_turn_stash_records_display_reasoning_effort_and_emits_session_info(self, monkeypatch):
        agent = _make_agent(model="openai/gpt-5.2", provider="openai", reasoning_config={"enabled": True, "effort": "medium"})
        session = _make_session(agent=agent, running=True)
        server._sessions["sid-1"] = session
        emitted: list[tuple] = []
        monkeypatch.setattr(server, "_emit", lambda *a: emitted.append(a))
        monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *_a, **_k: None)
        try:
            resp = server.handle_request({
                "id": "1",
                "method": "config.set",
                "params": {
                    "session_id": "sid-1",
                    "key": "model",
                    "value": "anthropic/claude-opus-4-6 --provider anthropic --session --reasoning xhigh",
                },
            })
            assert not resp.get("error")
            assert resp["result"]["deferred"] is True
            pending = session["pending_model_switch"]
            assert pending["display_model"] == "anthropic/claude-opus-4-6"
            assert pending["display_provider"] == "anthropic"
            assert pending["display_reasoning_effort"] == "xhigh"

            info_events = [a[2] for a in emitted if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-1"]
            assert info_events, "stashing a mid-turn model switch should emit session.info"
            latest = info_events[-1]
            assert latest["model"] == "anthropic/claude-opus-4-6"
            assert latest["provider"] == "anthropic"
            assert latest["reasoning_effort"] == "xhigh"
            assert latest["reasoning_effort_wire"] == "xhigh"

            direct = server._session_info(agent, session)
            assert direct["model"] == "anthropic/claude-opus-4-6"
            assert direct["provider"] == "anthropic"
            assert direct["reasoning_effort"] == "xhigh"
            assert direct["reasoning_effort_wire"] == "xhigh"
        finally:
            server._sessions.pop("sid-1", None)

    def test_mid_turn_stash_normalizes_disabled_reasoning_and_off_alias(self, monkeypatch):
        agent = _make_agent(reasoning_config={"enabled": True, "effort": "high"})
        session = _make_session(agent=agent, running=True)
        server._sessions["sid-off"] = session
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *_a, **_k: None)
        try:
            resp = server.handle_request({
                "id": "1",
                "method": "config.set",
                "params": {
                    "session_id": "sid-off",
                    "key": "model",
                    "value": "gpt-5.4 --provider openai --session --reasoning false",
                },
            })
            assert resp["result"]["deferred"] is True
            assert session["pending_model_switch"]["display_reasoning_effort"] == "none"

            info = server._session_info(agent, session)
            assert info["reasoning_effort"] == "none"
            assert info["reasoning_effort_wire"] == ""

            # Manual/legacy "off" value in pending_model_switch normalizes identically.
            session["pending_model_switch"]["display_reasoning_effort"] = "off"
            info_off = server._session_info(agent, session)
            assert info_off["reasoning_effort"] == "none"
            assert info_off["reasoning_effort_wire"] == ""
        finally:
            server._sessions.pop("sid-off", None)

    def test_mid_turn_reset_leaves_display_reasoning_effort_empty(self, monkeypatch):
        agent = _make_agent(reasoning_config={"enabled": True, "effort": "high"})
        session = _make_session(agent=agent, running=True)
        server._sessions["sid-reset"] = session
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        monkeypatch.setattr(server, "_config_model_target", lambda: ("default/model", "openai"))
        try:
            resp = server.handle_request({
                "id": "1",
                "method": "config.set",
                "params": {"session_id": "sid-reset", "key": "model", "value": "reset"},
            })
            assert resp["result"]["deferred"] is True
            assert session["pending_model_switch"]["display_model"] == "default/model"
            assert session["pending_model_switch"]["display_reasoning_effort"] == ""
            info = server._session_info(agent, session)
            assert info["model"] == "default/model"
            assert info["reasoning_effort"] == "high"
        finally:
            server._sessions.pop("sid-reset", None)


class TestPendingSwitchAppliesAtTurnSettle:
    def _run_turn_with_mid_turn_switch(self, monkeypatch, *, outcome: str, fail_drop_notice=False):
        agent = _make_agent(model="openai/gpt-5.2", provider="openai", reasoning_config={"enabled": True, "effort": "medium"})
        session = _make_session(agent=agent)
        server._sessions["sid-turn"] = session

        emitted: list[tuple] = []
        persisted_snapshots: list[tuple[str, str, dict | None]] = []

        def _emit(*event):
            emitted.append(event)
            if fail_drop_notice and event[0] == "notification.show" and event[2].get("key") == "model_switch.dropped":
                raise RuntimeError("drop notice failed")

        def _fake_persist(sess):
            ag = sess.get("agent")
            if ag is not None:
                persisted_snapshots.append((ag.model, ag.provider, dict(ag.reasoning_config or {})))

        def _run_conversation(prompt, conversation_history=None, **_kwargs):
            # Simulate client issuing a mid-turn model + reasoning switch while running.
            resp = server.handle_request({
                "id": "mid-1",
                "method": "config.set",
                "params": {
                    "session_id": "sid-turn",
                    "key": "model",
                    "value": "claude-opus-4-6 --provider anthropic --session --reasoning xhigh",
                },
            })
            assert resp["result"]["deferred"] is True
            assert "pending_model_switch" in session
            if outcome == "error":
                raise RuntimeError("boom mid-turn")
            if outcome == "interrupted":
                return {"final_response": "", "interrupted": True, "messages": list(conversation_history or [])}
            return {
                "final_response": "done",
                "messages": [
                    *(conversation_history or []),
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "done"},
                ],
            }

        agent.run_conversation = _run_conversation

        turn_done = threading.Event()
        orig_start_work = server._start_session_work

        def _track_work(fn, **kw):
            def _wrapped():
                try:
                    return fn()
                finally:
                    turn_done.set()

            return orig_start_work(_wrapped, **kw)

        monkeypatch.setattr(server, "_start_session_work", _track_work)
        monkeypatch.setattr(server, "_ensure_session_db_row", lambda _s: True)
        monkeypatch.setattr(server, "_routing_provenance_db", lambda _s: _null_cm())
        monkeypatch.setattr(server, "_sync_agent_model_with_config", lambda *_a: None)
        monkeypatch.setattr(server, "_sync_agent_compression_with_config", lambda *_a: None)
        monkeypatch.setattr(server, "_sync_agent_fallback_with_config", lambda *_a: None)
        monkeypatch.setattr(server, "_sync_bot_capabilities", lambda *_a: None)
        monkeypatch.setattr(server, "_adopt_out_of_band_turns", lambda *_a: None)
        monkeypatch.setattr(server, "_get_usage", lambda _a: {})
        monkeypatch.setattr(server, "render_message", lambda *_a: "")
        monkeypatch.setattr(server, "_emit", _emit)
        monkeypatch.setattr(server, "_persist_live_session_runtime", _fake_persist)
        monkeypatch.setattr(server, "_persist_live_session_system_prompt", lambda _s: None)
        monkeypatch.setattr(server, "_append_model_switch_marker", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_expensive_model_confirm", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_merge_preflight_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_reconcile_session_cwd_from_terminal", lambda *_a, **_k: False)
        monkeypatch.setattr(
            "hermes_cli.model_switch.switch_model",
            lambda **kw: _fake_switch_result(
                kw["raw_input"],
                kw["explicit_provider"] or kw["current_provider"],
                base_url="https://api.anthropic.com",
                api_mode="anthropic_messages",
            ),
        )
        try:
            resp = server.handle_request({
                "id": "p1",
                "method": "prompt.submit",
                "params": {"session_id": "sid-turn", "text": "hello"},
            })
            assert not resp.get("error"), f"prompt.submit failed: {resp}"
            assert turn_done.wait(timeout=10.0), "turn worker did not finish"
            return session, agent, emitted, persisted_snapshots
        finally:
            server._sessions.pop("sid-turn", None)

    def test_normal_turn_end_applies_pending_switch_persists_and_emits_settled_tuple(self, monkeypatch):
        session, agent, emitted, persisted = self._run_turn_with_mid_turn_switch(monkeypatch, outcome="complete")

        assert "pending_model_switch" not in session
        assert session["running"] is False
        assert agent.model == "claude-opus-4-6"
        assert agent.provider == "anthropic"
        assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}
        assert persisted and persisted[-1] == ("claude-opus-4-6", "anthropic", {"enabled": True, "effort": "xhigh"})

        idle_infos = [
            a[2] for a in emitted
            if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-turn" and a[2].get("running") is False
        ]
        assert len(idle_infos) == 1
        settled = idle_infos[0]
        assert settled["model"] == "claude-opus-4-6"
        assert settled["provider"] == "anthropic"
        assert settled["reasoning_effort"] == "xhigh"
        assert settled["reasoning_effort_wire"] == "xhigh"

    def test_post_commit_info_failure_still_settles(self, monkeypatch):
        emit_info = server._emit_session_info
        failed = []

        def fail_after_commit(sid, session):
            agent = session["agent"]
            if agent.switched and agent.reasoning_config.get("effort") == "xhigh":
                failed.append(sid)
                raise RuntimeError("post-commit session.info failed")
            emit_info(sid, session)

        monkeypatch.setattr(server, "_emit_session_info", fail_after_commit)
        session, agent, emitted, _ = self._run_turn_with_mid_turn_switch(monkeypatch, outcome="complete")

        assert failed
        assert agent.model == "claude-opus-4-6"
        assert "pending_model_switch" not in session
        assert session["running"] is False
        assert not any(e[0] == "notification.show" and e[2].get("key") == "model_switch.dropped" for e in emitted)
        settled = [e[2] for e in emitted if e[0] == "session.info" and e[2].get("running") is False]
        assert [(i["model"], i["provider"], i["reasoning_effort"]) for i in settled] == [
            ("claude-opus-4-6", "anthropic", "xhigh"),
        ]

        # A subsequent prompt.submit must succeed rather than being refused as busy.
        turn2_done = threading.Event()
        turn2_models: list[str] = []
        orig_start_work = server._start_session_work

        def _track_turn2(fn, **kw):
            def _wrapped():
                try:
                    return fn()
                finally:
                    turn2_done.set()

            return orig_start_work(_wrapped, **kw)

        agent.run_conversation = lambda prompt, conversation_history=None, **_kw: (
            turn2_models.append(agent.model)
            or {
                "final_response": "second reply",
                "messages": [
                    *(conversation_history or []),
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": "second reply"},
                ],
            }
        )
        monkeypatch.setattr(server, "_start_session_work", _track_turn2)
        server._sessions["sid-turn"] = session
        try:
            resp2 = server.handle_request({
                "id": "p2",
                "method": "prompt.submit",
                "params": {"session_id": "sid-turn", "text": "follow up"},
            })
            assert not resp2.get("error"), f"follow-up prompt.submit should succeed: {resp2}"
            assert turn2_done.wait(timeout=10.0), "follow-up turn did not finish"
            assert turn2_models == ["claude-opus-4-6"]
            assert session["running"] is False
        finally:
            server._sessions.pop("sid-turn", None)

    def test_replacement_pick_stashed_mid_commit_survives_s1_and_applies_at_settle(self, monkeypatch):
        """Regression for #173589 re-review: if a new deferred pick S2 arrives while running is
        still True just before S1 commits, S1 must not clobber S2, and settle drains S2 cleanly."""
        s2_injected = {"done": False, "resp": None}
        real_commit = server._commit_agent_switch

        def _commit_with_mid_commit_s2(sid, session, agent, result, current_model, snapshot, **kwargs):
            if not s2_injected["done"] and result.new_model == "claude-opus-4-6":
                s2_injected["done"] = True
                assert session["running"] is True
                # Interleave S2 arriving on the RPC thread right before S1 commits.
                s2_injected["resp"] = server.handle_request({
                    "id": "mid-2",
                    "method": "config.set",
                    "params": {
                        "session_id": sid,
                        "key": "model",
                        "value": "gpt-5.4 --provider openai --session --reasoning low",
                    },
                })
                assert s2_injected["resp"]["result"]["deferred"] is True
            return real_commit(sid, session, agent, result, current_model, snapshot, **kwargs)

        monkeypatch.setattr(server, "_commit_agent_switch", _commit_with_mid_commit_s2)
        session, agent, emitted, persisted = self._run_turn_with_mid_turn_switch(monkeypatch, outcome="complete")

        assert s2_injected["done"] is True
        assert [entry["model"] for entry in agent.switched] == ["claude-opus-4-6", "gpt-5.4"]
        assert agent.model == "gpt-5.4"
        assert agent.provider == "openai"
        assert agent.reasoning_config == {"enabled": True, "effort": "low"}
        assert persisted and persisted[-1] == ("gpt-5.4", "openai", {"enabled": True, "effort": "low"})
        assert "pending_model_switch" not in session
        assert session["running"] is False

        idle_infos = [
            a[2] for a in emitted
            if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-turn" and a[2].get("running") is False
        ]
        assert len(idle_infos) == 1
        assert (idle_infos[0]["model"], idle_infos[0]["provider"], idle_infos[0]["reasoning_effort"]) == (
            "gpt-5.4", "openai", "low",
        )

    def test_direct_pending_apply_does_not_clobber_replacement_pick_stashed_mid_commit(self, monkeypatch):
        """In isolation (e.g. turn-start _apply_pending_model_switch), S1's commit and trailing
        cleanup must not pop a newer replacement pick S2 stashed while S1 was committing."""
        agent = _make_agent(model="openai/gpt-5.2", provider="openai", reasoning_config={"enabled": True, "effort": "medium"})
        session = _make_session(
            agent=agent,
            running=True,
            pending_model_switch={
                "raw": "claude-sonnet-4-6 --provider anthropic --session --reasoning low",
                "confirm_expensive_model": False,
                "display_model": "claude-sonnet-4-6",
                "display_provider": "anthropic",
                "display_reasoning_effort": "low",
            },
        )
        server._sessions["sid-s1s2"] = session
        emitted: list[tuple] = []
        orig_switch_model = agent.switch_model
        s2_stashed = {"done": False}

        def _switch_model_injecting_s2(**kw):
            orig_switch_model(**kw)
            if not s2_stashed["done"] and kw["new_model"] == "claude-sonnet-4-6":
                s2_stashed["done"] = True
                resp = server.handle_request({
                    "id": "s2",
                    "method": "config.set",
                    "params": {
                        "session_id": "sid-s1s2",
                        "key": "model",
                        "value": "claude-opus-4-6 --provider anthropic --session --reasoning xhigh",
                    },
                })
                assert resp["result"]["deferred"] is True

        agent.switch_model = _switch_model_injecting_s2
        monkeypatch.setattr(server, "_emit", lambda *a: emitted.append(a))
        monkeypatch.setattr(server, "_persist_live_session_runtime", lambda _s: None)
        monkeypatch.setattr(server, "_persist_live_session_system_prompt", lambda _s: None)
        monkeypatch.setattr(server, "_append_model_switch_marker", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_expensive_model_confirm", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_merge_preflight_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(
            "hermes_cli.model_switch.switch_model",
            lambda **kw: _fake_switch_result(
                kw["raw_input"], kw["explicit_provider"] or kw["current_provider"],
                base_url="https://api.anthropic.com", api_mode="anthropic_messages",
            ),
        )
        try:
            server._apply_pending_model_switch("sid-s1s2", session)
            assert s2_stashed["done"] is True
            assert agent.model == "claude-sonnet-4-6"
            pending = session.get("pending_model_switch")
            assert pending is not None, "S1 commit clobbered accepted replacement pick S2"
            assert pending["display_model"] == "claude-opus-4-6"
            assert pending["display_provider"] == "anthropic"
            assert pending["display_reasoning_effort"] == "xhigh"

            # UI overlay still shows S2, and applying pending again adopts S2 cleanly.
            info = server._session_info(agent, session)
            assert (info["model"], info["provider"], info["reasoning_effort"]) == (
                "claude-opus-4-6", "anthropic", "xhigh",
            )
            server._apply_pending_model_switch("sid-s1s2", session)
            assert "pending_model_switch" not in session
            assert agent.model == "claude-opus-4-6"
            assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}
        finally:
            server._sessions.pop("sid-s1s2", None)

    def test_direct_pending_reset_does_not_clobber_replacement_pick_stashed_mid_reset(self, monkeypatch):
        """A queued /model reset must not pop a newer replacement pick S2 stashed while reset runs."""
        agent = _make_agent(model="claude-sonnet-4-6", provider="anthropic")
        session = _make_session(
            agent=agent,
            running=True,
            pending_model_switch={
                "raw": "reset",
                "confirm_expensive_model": False,
                "display_model": "default/model",
                "display_provider": "openai",
                "display_reasoning_effort": "",
            },
        )
        server._sessions["sid-reset-s2"] = session
        orig_switch_model = agent.switch_model
        s2_stashed = {"done": False}

        def _switch_model_injecting_s2(**kw):
            orig_switch_model(**kw)
            if not s2_stashed["done"] and kw["new_model"] == "default/model":
                s2_stashed["done"] = True
                resp = server.handle_request({
                    "id": "s2-after-reset",
                    "method": "config.set",
                    "params": {
                        "session_id": "sid-reset-s2",
                        "key": "model",
                        "value": "claude-opus-4-6 --provider anthropic --session --reasoning xhigh",
                    },
                })
                assert resp["result"]["deferred"] is True

        agent.switch_model = _switch_model_injecting_s2
        monkeypatch.setattr(server, "_emit", lambda *a: None)
        monkeypatch.setattr(server, "_config_model_target", lambda: ("default/model", "openai"))
        monkeypatch.setattr(server, "_persist_live_session_runtime", lambda _s: None)
        monkeypatch.setattr(server, "_persist_live_session_system_prompt", lambda _s: None)
        monkeypatch.setattr(server, "_append_model_switch_marker", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_pending_switch_selection_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_expensive_model_confirm", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_merge_preflight_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(
            "hermes_cli.model_switch.switch_model",
            lambda **kw: _fake_switch_result(kw["raw_input"], kw["explicit_provider"] or kw["current_provider"]),
        )
        try:
            server._apply_pending_model_switch("sid-reset-s2", session)
            assert s2_stashed["done"] is True
            assert agent.model == "default/model"
            pending = session.get("pending_model_switch")
            assert pending is not None, "queued reset clobbered accepted replacement pick S2"
            assert pending["display_model"] == "claude-opus-4-6"
            assert pending["display_reasoning_effort"] == "xhigh"
        finally:
            server._sessions.pop("sid-reset-s2", None)

    @pytest.mark.parametrize("fail_drop_notice", [False, True], ids=["warn", "notice-fails"])
    def test_failed_switch_resyncs_and_settles_on_old_model(self, monkeypatch, fail_drop_notice):
        def fail_switch(*args, **kwargs):
            raise ValueError("model unavailable")

        monkeypatch.setattr(server, "_apply_model_switch", fail_switch)
        session, agent, emitted, _ = self._run_turn_with_mid_turn_switch(
            monkeypatch, outcome="complete", fail_drop_notice=fail_drop_notice,
        )

        assert "pending_model_switch" not in session
        assert agent.model == "openai/gpt-5.2"
        assert session["running"] is False
        notice = next(e for e in emitted if e[0] == "notification.show" and e[2].get("key") == "model_switch.dropped")
        assert notice[2]["level"] == "warn"
        # Even a failed notice must leave the pre-settle resync and the final idle event intact.
        infos = [e[2] for e in emitted[emitted.index(notice) + 1:] if e[0] == "session.info"]
        assert [(i["running"], i["model"], i["provider"], i["reasoning_effort"]) for i in infos] == [
            (True, "openai/gpt-5.2", "openai", "medium"),
            (False, "openai/gpt-5.2", "openai", "medium"),
        ]

    def test_unexpected_pending_apply_error_does_not_skip_settle(self, monkeypatch):
        def fail_pending(sid, session):
            if session.get("pending_model_switch"):
                raise RuntimeError("unexpected apply failure")

        monkeypatch.setattr(server, "_apply_pending_model_switch", fail_pending)
        session, _, emitted, _ = self._run_turn_with_mid_turn_switch(monkeypatch, outcome="complete")

        assert session["running"] is False
        assert any(e[0] == "session.info" and e[2].get("running") is False for e in emitted)

    def test_interrupted_turn_applies_pending_switch_before_settled_session_info(self, monkeypatch):
        session, agent, emitted, persisted = self._run_turn_with_mid_turn_switch(monkeypatch, outcome="interrupted")

        assert "pending_model_switch" not in session
        assert session["running"] is False
        assert agent.model == "claude-opus-4-6"
        assert agent.provider == "anthropic"
        assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}
        assert persisted and persisted[-1] == ("claude-opus-4-6", "anthropic", {"enabled": True, "effort": "xhigh"})

        idle_infos = [
            a[2] for a in emitted
            if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-turn" and a[2].get("running") is False
        ]
        assert len(idle_infos) == 1
        assert idle_infos[0]["model"] == "claude-opus-4-6"
        assert idle_infos[0]["provider"] == "anthropic"
        assert idle_infos[0]["reasoning_effort"] == "xhigh"

    def test_errored_turn_still_applies_pending_switch_during_settle(self, monkeypatch):
        session, agent, emitted, _persisted = self._run_turn_with_mid_turn_switch(monkeypatch, outcome="error")

        assert "pending_model_switch" not in session
        assert session["running"] is False
        assert agent.model == "claude-opus-4-6"
        assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}
        idle_infos = [
            a[2] for a in emitted
            if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-turn" and a[2].get("running") is False
        ]
        assert idle_infos and idle_infos[-1]["reasoning_effort"] == "xhigh"

    def test_compute_host_and_closing_sessions_skip_in_process_settle_apply(self, monkeypatch):
        calls: list[str] = []
        monkeypatch.setattr(server, "_apply_pending_model_switch", lambda sid, _s: calls.append(sid))

        compute_sess = _make_session(
            agent=_make_agent(),
            _compute_host_active=True,
            pending_model_switch={"raw": "claude-opus-4-6 --provider anthropic", "display_model": "claude-opus-4-6"},
        )
        server._apply_pending_switch_at_settle("sid-ch", compute_sess)
        assert calls == []
        assert "pending_model_switch" in compute_sess

        closing_sess = _make_session(
            agent=_make_agent(),
            _closing=True,
            pending_model_switch={"raw": "claude-opus-4-6 --provider anthropic", "display_model": "claude-opus-4-6"},
        )
        server._apply_pending_switch_at_settle("sid-close", closing_sess)
        assert calls == []
        assert "pending_model_switch" in closing_sess


class TestIdleModelSwitchClearsStalePendingSwitch:
    def test_idle_config_set_model_clears_stale_pending_and_prevents_next_turn_clobber(self, monkeypatch):
        agent = _make_agent(model="openai/gpt-5.2", provider="openai", reasoning_config={"enabled": True, "effort": "medium"})
        session = _make_session(
            agent=agent,
            running=False,
            pending_model_switch={
                "raw": "stale/model --provider openrouter --session --reasoning low",
                "confirm_expensive_model": False,
                "display_model": "stale/model",
                "display_provider": "openrouter",
                "display_reasoning_effort": "low",
            },
        )
        server._sessions["sid-idle"] = session
        emitted: list[tuple] = []
        monkeypatch.setattr(server, "_emit", lambda *a: emitted.append(a))
        monkeypatch.setattr(server, "_persist_live_session_runtime", lambda _s: None)
        monkeypatch.setattr(server, "_persist_live_session_system_prompt", lambda _s: None)
        monkeypatch.setattr(server, "_append_model_switch_marker", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_expensive_model_confirm", lambda *_a, **_k: None)
        monkeypatch.setattr(server, "_merge_preflight_warning", lambda *_a, **_k: None)
        monkeypatch.setattr(
            "hermes_cli.model_switch.switch_model",
            lambda **kw: _fake_switch_result(kw["raw_input"], kw["explicit_provider"] or kw["current_provider"]),
        )
        try:
            resp = server.handle_request({
                "id": "1",
                "method": "config.set",
                "params": {
                    "session_id": "sid-idle",
                    "key": "model",
                    "value": "fresh/model --provider openai --session --reasoning xhigh",
                },
            })
            assert not resp.get("error")
            assert "pending_model_switch" not in session
            assert agent.model == "fresh/model"
            assert agent.provider == "openai"
            assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}

            info = server._session_info(agent, session)
            assert info["model"] == "fresh/model"
            assert info["provider"] == "openai"
            assert info["reasoning_effort"] == "xhigh"

            info_events = [a[2] for a in emitted if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-idle"]
            assert info_events and info_events[-1]["model"] == "fresh/model"
            assert all(p["model"] != "stale/model" for p in info_events)

            # Next turn's _apply_pending_model_switch must be a no-op and keep fresh/model.
            server._apply_pending_model_switch("sid-idle", session)
            assert agent.model == "fresh/model"
            assert agent.reasoning_config == {"enabled": True, "effort": "xhigh"}
        finally:
            server._sessions.pop("sid-idle", None)

    def test_idle_confirm_required_does_not_clear_existing_pending_switch(self, monkeypatch):
        agent = _make_agent()
        stale = {
            "raw": "stale/model --provider anthropic",
            "display_model": "stale/model",
            "display_provider": "anthropic",
            "display_reasoning_effort": "high",
        }
        session = _make_session(agent=agent, running=False, pending_model_switch=dict(stale))
        server._sessions["sid-confirm"] = session
        monkeypatch.setattr(
            server,
            "_apply_model_switch",
            lambda *_a, **_k: {
                "value": "expensive/model",
                "warning": "needs confirmation",
                "confirm_required": True,
                "confirm_message": "needs confirmation",
                "scope": "session",
            },
        )
        try:
            resp = server.handle_request({
                "id": "1",
                "method": "config.set",
                "params": {"session_id": "sid-confirm", "key": "model", "value": "expensive/model"},
            })
            assert resp["result"]["confirm_required"] is True
            assert session["pending_model_switch"] == stale
        finally:
            server._sessions.pop("sid-confirm", None)

    def test_idle_reset_clears_stale_pending_switch_even_when_already_on_default(self, monkeypatch):
        agent = _make_agent(model="default/model", provider="openai")
        session = _make_session(
            agent=agent,
            running=False,
            pending_model_switch={
                "raw": "stale/model --provider anthropic",
                "display_model": "stale/model",
                "display_provider": "anthropic",
                "display_reasoning_effort": "xhigh",
            },
        )
        server._sessions["sid-idle-reset"] = session
        emitted: list[tuple] = []
        monkeypatch.setattr(server, "_emit", lambda *a: emitted.append(a))
        monkeypatch.setattr(server, "_config_model_target", lambda: ("default/model", "openai"))
        monkeypatch.setattr(server, "_persist_live_session_runtime", lambda _s: None)
        try:
            resp = server.handle_request({
                "id": "1",
                "method": "config.set",
                "params": {"session_id": "sid-idle-reset", "key": "model", "value": "reset"},
            })
            assert not resp.get("error")
            assert "pending_model_switch" not in session
            info_events = [a[2] for a in emitted if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-idle-reset"]
            assert info_events and info_events[-1]["model"] == "default/model"
            assert info_events[-1]["reasoning_effort"] == "medium"
        finally:
            server._sessions.pop("sid-idle-reset", None)


class TestReasoningSetSyncsPendingModelSwitch:
    def test_reasoning_effort_update_syncs_pending_switch_and_display_words_do_not(self, tmp_path, monkeypatch):
        monkeypatch.setattr(server, "_hermes_home", tmp_path)
        (tmp_path / "config.yaml").write_text("agent:\n  reasoning_effort: medium\n", encoding="utf-8")
        agent = _make_agent(model="openai/gpt-5.2", provider="openai", reasoning_config={"enabled": True, "effort": "medium"})
        session = _make_session(
            agent=agent,
            running=True,
            pending_model_switch={
                "raw": "claude-opus-4-6 --provider anthropic --session --reasoning low",
                "confirm_expensive_model": False,
                "display_model": "claude-opus-4-6",
                "display_provider": "anthropic",
                "display_reasoning_effort": "low",
            },
        )
        server._sessions["sid-r"] = session
        emitted: list[tuple] = []
        monkeypatch.setattr(server, "_emit", lambda *a: emitted.append(a))
        monkeypatch.setattr(server, "_persist_live_session_runtime", lambda _s: None)
        try:
            resp = server.handle_request({
                "id": "1",
                "method": "config.set",
                "params": {"session_id": "sid-r", "key": "reasoning", "value": "xhigh"},
            })
            assert resp["result"]["value"] == "xhigh"
            assert session["pending_model_switch"]["display_reasoning_effort"] == "xhigh"
            assert session["pending_model_switch"]["raw"] == "claude-opus-4-6 --provider anthropic --session --reasoning xhigh"
            info_events = [a[2] for a in emitted if len(a) >= 3 and a[0] == "session.info" and a[1] == "sid-r"]
            assert info_events and info_events[-1]["model"] == "claude-opus-4-6"
            assert info_events[-1]["reasoning_effort"] == "xhigh"

            # Display-only words must not touch pending_model_switch.
            for word in ("show", "hide", "full", "clamp"):
                resp_disp = server.handle_request({
                    "id": f"d-{word}",
                    "method": "config.set",
                    "params": {"session_id": "sid-r", "key": "reasoning", "value": word},
                })
                assert resp_disp["result"]["value"] == word
                assert session["pending_model_switch"]["display_reasoning_effort"] == "xhigh"
                assert "--reasoning xhigh" in session["pending_model_switch"]["raw"]
        finally:
            server._sessions.pop("sid-r", None)


class _null_cm:
    def __enter__(self):
        return None

    def __exit__(self, *_a):
        return False
