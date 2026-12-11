"""Automated multi-client (Desktop + Kyllene + untagged) origin dogfood test."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sqlite3
import threading
from types import SimpleNamespace
import pytest

import run_agent
from agent.client_origin import CLIENT_ORIGIN_KEY, COMPACTION_LAST_ORIGIN_KEY
from agent.context_compressor import ContextCompressor, _HandoffScan
from agent.turn_context import build_api_messages
import gateway.session_managed_worker as _worker_mod

# Ensure module-scope imports precede HomeIOGuard activation in worktree runs.
_ = (_worker_mod,)


class _StubModelHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length))
        if body.get("messages"):
            self.server.requests.append(body)
        user_msgs = [m for m in body.get("messages", []) if m.get("role") == "user"]
        last_user = user_msgs[-1]["content"] if user_msgs else ""
        if isinstance(last_user, list):
            last_user = " ".join(p.get("text", "") for p in last_user if isinstance(p, dict))
        message = {"role": "assistant", "content": f"ACK: {last_user}"}
        if body.get("stream"):
            chunk = {
                "id": "stub-1",
                "choices": [{"index": 0, "delta": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            }
            payload = ("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode("utf-8")
            content_type = "text/event-stream"
        else:
            reply = {
                "id": "stub-1",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            }
            payload = json.dumps(reply).encode("utf-8")
            content_type = "application/json"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _start_stub_model():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubModelHandler)
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.mark.asyncio
async def test_multi_client_desktop_kyllene_untagged_and_compaction_dogfood(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.response_filters import display_kind_for_event, persisted_user_metadata_for_event
    from gateway.session import SessionStore
    from gateway.session_authority import initialize_session_authority
    from gateway.session_controls import AuthorityConnection

    home = tmp_path / "hermes_home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        json.dumps({"auxiliary": {"title_generation": {"enabled": False}}})
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    model_srv = _start_stub_model()
    base_url = f"http://127.0.0.1:{model_srv.server_port}/v1"

    try:
        store = SessionStore(home / "sessions", GatewayConfig())
        agent_holder = {"agent": None}
        history_holder = {"history": []}
        observed_origins = []

        async def answer(event):
            user_meta = persisted_user_metadata_for_event(event)
            display_kind = display_kind_for_event(event)
            active_agent = agent_holder["agent"]
            result = active_agent.run_conversation(
                event.text,
                conversation_history=history_holder["history"],
                persist_user_message=event.text,
                persist_user_display_kind=display_kind,
                persist_user_display_metadata=user_meta or None,
            )
            history_holder["history"] = result.get("messages", history_holder["history"])
            observed_origins.append(active_agent.current_turn_origin)
            return result.get("final_response", "")

        runner = SimpleNamespace(
            _session_db=store._db,
            session_store=store,
            adapters={},
            _draining=False,
            _running=True,
            _restart_requested=False,
            _hermes_home=home,
            _handle_message=answer,
            _adapter_for_source=lambda _src: None,
            _cached_agent_for=lambda *_a, **_kw: agent_holder["agent"],
        )
        authority = await initialize_session_authority(runner, profile_id=str(home), instance_id="owner")
        runner.session_authority = authority

        conn = AuthorityConnection(authority, object(), {"user_id": "owner"})
        try:
            create_res = await conn.dispatch(
                {
                    "id": 1,
                    "method": "session.create",
                    "params": {
                        "request_id": "dogfood-create",
                        "source": "gui",
                        "cwd": str(home),
                        "model": "stub-model",
                        "toolsets": [],
                    },
                }
            )
            assert "result" in create_res, create_res
            session_id = create_res["result"]["session_id"]
            agent = run_agent.AIAgent(
                model="stub-model",
                provider="custom",
                base_url=base_url,
                api_key="test-key",
                quiet_mode=True,
                save_trajectories=False,
                skip_context_files=True,
                skip_memory=True,
                platform="local",
                session_id=session_id,
                enabled_toolsets=[],
                session_db=store._db,
            )
            agent_holder["agent"] = agent

            turns = [
                ("t1", "hello from mac 1", {"client_origin": {"client_id": "desktop", "input_kind": "text"}}),
                ("t2", "hello from mac 2", {"client_origin": {"client_id": "desktop", "input_kind": "text"}}),
                ("t3", "dictated on phone", {"client_origin": {"client_id": "kyllene", "input_kind": "mic"}}),
                ("t4", "typed on phone", {"client_origin": {"client_id": "kyllene"}}),
                ("t5", "from untagged client", {}),
            ]
            for idx, (rid, text, extra) in enumerate(turns, start=2):
                res = await conn.dispatch(
                    {
                        "id": idx,
                        "method": "prompt.submit",
                        "params": {"session_id": session_id, "submission_id": rid, "text": text, **extra},
                    }
                )
                assert res.get("result", {}).get("status") == "queued", res
                await authority.sessions[session_id].task

            # Verify outgoing LLM payloads for Turns 1..5
            turn_requests = [
                r
                for r in model_srv.requests
                if any(
                    m.get("role") == "system" and "You are Hermes Agent" in str(m.get("content", ""))
                    for m in r.get("messages", [])
                )
            ]
            assert len(turn_requests) == 5
            turn5_wire_users = [
                m["content"] for m in turn_requests[4]["messages"] if m["role"] == "user"
            ]
            assert turn5_wire_users == [
                "[client: desktop | text]\nhello from mac 1",
                "hello from mac 2",  # same surface = zero tokens
                "[client: kyllene | voice]\ndictated on phone",
                "[client: kyllene | text]\ntyped on phone",  # voice did NOT stick
                "[client: unknown | text]\nfrom untagged client",  # untagged = transition
            ]
            assert observed_origins == [
                {"client_id": "desktop", "input_kind": "text"},
                {"client_id": "desktop", "input_kind": "text"},
                {"client_id": "kyllene", "input_kind": "voice"},
                {"client_id": "kyllene", "input_kind": "text"},
                {"client_id": "unknown", "input_kind": "text"},
            ]

            # Verify SQLite state.db rows: zero markers in content, exact client_origin in display_metadata
            db_path = Path(store._db.db_path)
            with sqlite3.connect(db_path) as sql:
                rows = sql.execute(
                    "SELECT content, display_metadata FROM messages "
                    "WHERE session_id = ? AND role = 'user' AND active = 1 ORDER BY id",
                    (session_id,),
                ).fetchall()
            assert len(rows) == 5
            for content, _raw_meta in rows:
                assert "[client:" not in content

            decoded_metas = [json.loads(meta) if meta else {} for _c, meta in rows]
            assert decoded_metas[0][CLIENT_ORIGIN_KEY] == {"client_id": "desktop", "input_kind": "text"}
            assert decoded_metas[1][CLIENT_ORIGIN_KEY] == {"client_id": "desktop", "input_kind": "text"}
            assert decoded_metas[2][CLIENT_ORIGIN_KEY] == {"client_id": "kyllene", "input_kind": "voice"}
            assert decoded_metas[3][CLIENT_ORIGIN_KEY] == {"client_id": "kyllene", "input_kind": "text"}
            assert CLIENT_ORIGIN_KEY not in decoded_metas[4]

            # Step 7: Compact away ALL user rows (leaving zero-user-row window: [summary, assistant(tool_calls), tool]),
            # persist via replace_messages, reload from state.db, and verify stability + Turn 6 transition.
            comp_src = [
                *history_holder["history"],
                {
                    "role": "assistant",
                    "content": "running tool",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "noop", "arguments": "{}"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "done"},
            ]
            compressor = ContextCompressor.__new__(ContextCompressor)
            compressor._summary_has_user_turn = True
            compressor.quiet_mode = True
            compressor._protect_head = 0
            compressor._protect_tail_min = 1
            compress_end = len(history_holder["history"])
            scan = _HandoffScan(
                tail_start=compress_end,
                summary_indices=set(),
                turns_to_summarize=comp_src[:compress_end],
                previous_summary_before=None,
                has_user_turn_before=None,
            )
            compressed = compressor._assemble_compressed(
                comp_src, 0, compress_end, scan, "[CONTEXT COMPACTION]\nUser spoke on multiple clients."
            )
            store._db.replace_messages(session_id, compressed, active_only=True)

            reloaded = store._db.get_messages_as_conversation(session_id, repair_alternation=True)
            assert reloaded[0]["_compressed_summary"] is True
            assert reloaded[0]["display_metadata"][COMPACTION_LAST_ORIGIN_KEY] == {
                "client_id": "unknown",
                "input_kind": "text",
            }

            # Zero-user-row window: build_api_messages + current_turn_origin
            agent._current_turn_timestamp = 1700000100.0
            zero_user_wire, _ = build_api_messages(
                agent,
                reloaded,
                current_turn_user_idx=None,
                ext_prefetch_cache="",
                plugin_user_context="",
                moa_config=None,
                active_system_prompt="SYS",
            )
            summary_wire_before = zero_user_wire[1]["content"]
            assert summary_wire_before.startswith("[client: unknown | text]\n")

            # Reloaded history gets Turn 6 from desktop via AuthorityConnection
            history_holder["history"] = reloaded
            res6 = await conn.dispatch(
                {
                    "id": 99,
                    "method": "prompt.submit",
                    "params": {
                        "session_id": session_id,
                        "submission_id": "t6",
                        "text": "back on mac after compaction",
                        "client_origin": {"client_id": "desktop", "input_kind": "text"},
                    },
                }
            )
            assert res6.get("result", {}).get("status") == "queued", res6
            await authority.sessions[session_id].task

            turn_requests_after = [
                r
                for r in model_srv.requests
                if any(
                    m.get("role") == "system" and "You are Hermes Agent" in str(m.get("content", ""))
                    for m in r.get("messages", [])
                )
            ]
            assert len(turn_requests_after) == 6
            turn6_wire_msgs = turn_requests_after[-1]["messages"]
            turn6_user_wires = [m["content"] for m in turn6_wire_msgs if m["role"] == "user"]
            assert turn6_user_wires[0] == summary_wire_before  # byte-identical summary prefix
            assert turn6_user_wires[1] == "[client: desktop | text]\nback on mac after compaction"
            assert agent.current_turn_origin == {"client_id": "desktop", "input_kind": "text"}
        finally:
            await conn.close()
    finally:
        model_srv.shutdown()
        model_srv.server_close()
