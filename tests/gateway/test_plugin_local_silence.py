"""Regression for #156465: an intentional silence must stay quiet on the LOCAL viewer.

Adapted from the reproduction by @100yenadmin (715de128bc7a)."""
import asyncio
import json
from pathlib import Path

import pytest

from gateway.config import GatewayConfig, StreamingConfig
from gateway.response_filters import silence_allowed
from gateway.run import GatewayRunner
from gateway.session_authority import admission_row, initialize_session_authority
from gateway.session_contract import SessionActor, Submission
from gateway.session_local import create_local_session
from gateway.session_results import finish_result
from hermes_cli import plugins
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from tests.fakes.fake_llm_provider import MODEL_ID, FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import conversation
from tests.waiting import async_wait_until

SILENT = "[SILENT]"
PROSE = "A streamed reply."
WAKE = "Check the fixture."
HIDDEN = "A hidden assistant answer."
PLUGIN = "silence-fixture"
CAPABILITIES = frozenset({"session:create", "session:submit", "session:read"})


@pytest.mark.asyncio
@pytest.mark.parametrize("case", [
    "A-marker-red", "B-transform-red", "C-normal-control", "D-human-control",
    "E-held-transform-red", "F-retry-red", "H3-hidden-context-control", "C-marker-prefix-control",
])
async def test_local_viewer_silence(case, tmp_path, monkeypatch, record_property):
    human = case.startswith(("D-", "H3-"))
    transformed = case.startswith(("B-", "E-", "F-"))
    held = case.startswith("E-")
    answer = SILENT if case.startswith(("A-", "D-")) else "No reply needed? Here it is." if case == "C-marker-prefix-control" else PROSE
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("gateway.run._hermes_home", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-e2e")
    checks = []

    def track_silence_allowed(display_kind, reply_expected, **kwargs):
        allowed = silence_allowed(display_kind, reply_expected, **kwargs)
        if not kwargs:
            checks.append([display_kind, reply_expected, allowed])
        return allowed

    monkeypatch.setattr("gateway.response_filters.silence_allowed", track_silence_allowed)
    plugins._reset_plugin_managers_for_tests()
    with FakeLLMServer([Text(answer, chunk_chars=4)]) as model:
        write_hermes_home(tmp_path, model.base_url, extra_config=(
            "platform_toolsets: {tui: [todo]}\n"
            'tools: {tool_search: {enabled: "off"}}\n'
            "skills: {creation_nudge_interval: 0}\n"
            "memory: {nudge_interval: 0}\n"
            f"plugins: {{entries: {{{PLUGIN}: {{allow_gateway_injection: true}}}}}}\n"
        ))
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", streaming=StreamingConfig()))
        runner._running = True
        runner._gateway_loop = asyncio.get_running_loop()
        authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id="fixture")
        try:
            actor = SessionActor("fixture", authority.profile_id, CAPABILITIES, "fixture")
            ref = create_local_session(authority, actor, {
                "request_id": "create", "source": "tui", "cwd": str(tmp_path), "model": MODEL_ID,
                "toolsets": ["todo"],
            })
            live = authority.sessions[ref.session_id]
            frames = []
            live.event_stream.observers.add(lambda frame: frames.append(frame["params"]))
            runner._install_plugin_message_injector()
            plugins.discover_plugins()
            ctx = plugins.PluginContext(
                plugins.PluginManifest(name=PLUGIN, key=PLUGIN, source="user"), plugins.get_plugin_manager(),
            )
            if transformed:
                ctx.register_hook("transform_llm_output", lambda **_: SILENT, hold_stream=held)
            if case.startswith("H3-"):
                target = authority.persistence.bindings.receipt(ref.session_id).current_target
                authority.persistence.messages.append(target, NewMessage(role="user", content="Earlier prompt."))
                authority.persistence.messages.append(target, NewMessage(
                    role="assistant", content=HIDDEN, display_kind="hidden",
                ))
            if human:
                await authority.submit(actor, Submission("prompt", ref, {"text": WAKE}, "queue"))
            else:
                assert ctx.inject_message(WAKE, session_key=live.route) is True
            await async_wait_until(
                lambda: any(f["type"] == "message.complete" for f in frames),
                timeout=15, what="the LOCAL viewer's completion",
            )
            await asyncio.wait_for(asyncio.shield(live.task), timeout=10)
            saved, = authority.persistence.admissions.list(session_id=ref.session_id, pending_only=False)
            target = authority.persistence.bindings.receipt(ref.session_id).current_target
            rows = conversation(authority.persistence, target, ConversationRequest(view=TranscriptView.ALL))
            user = next(r for r in rows if r["role"] == "user" and r["content"] == WAKE)
            final = next(r for r in reversed(rows) if r["role"] == "assistant")
            complete, = [f["payload"] for f in frames if f["type"] == "message.complete"]
            deltas = [f["payload"].get("text") for f in frames if f["type"] == "message.delta"]
            receipt = {
                "deltas": deltas, "complete_text": complete.get("text"),
                "response_transformed": complete.get("response_transformed", "<absent>"),
                "final": [final["content"], final.get("display_kind")],
                "user": [user["content"], user.get("display_kind")],
                "silence_args_and_result": checks, "outcome": complete.get("outcome"),
            }
            if case.startswith("F-"):
                _, retry_text = finish_result(
                    authority.persistence, epoch=authority.epoch, row=admission_row(saved),
                    response="", outcome="completed",
                )
                receipt["retry_text"] = retry_text
            if case.startswith("H3-"):
                requests = model.main_requests()
                hidden_on_wire = next(m for m in requests[0]["messages"] if m.get("content") == HIDDEN)
                receipt["api_hidden_row"] = hidden_on_wire
                receipt["api_history"] = [
                    [m["role"], m.get("content")] for m in requests[0]["messages"] if m["role"] != "system"
                ]
                receipt["hidden_row"] = [
                    [r["content"], r.get("display_kind")] for r in rows if r["content"] == HIDDEN
                ]
            record_property("phase0", json.dumps(receipt))
            assert complete["outcome"] == "completed", receipt
            assert any(kind == user.get("display_kind") and allowed is not human
                       for kind, _, allowed in checks), receipt

            if case.startswith("H3-"):
                assert receipt["hidden_row"] == [[HIDDEN, "hidden"]]
                assert hidden_on_wire == {"role": "assistant", "content": HIDDEN}
            elif case.startswith("F-"):
                assert retry_text == "", receipt
            elif case.startswith(("A-", "B-", "E-")):
                # Prose a later transform silences already streamed live (normal streaming is kept);
                # a bare marker never shows, and nothing of a silenced turn completes or stays visible.
                assert "".join(t for t in deltas if t) == (PROSE if case.startswith("B-") else ""), receipt
                assert not complete.get("text") and final.get("display_kind") == "hidden", receipt
            else:
                assert "".join(t for t in deltas if t) == answer, receipt
                if human:
                    assert "needed a reply" in complete["text"], receipt
                else:
                    assert not complete.get("text") or complete["text"] == answer, receipt
                assert final["content"] == answer and final.get("display_kind") != "hidden", receipt
        finally:
            runner._clear_plugin_message_injector()
            runner.session_store.close_all_db_handles()
            plugins._reset_plugin_managers_for_tests()
