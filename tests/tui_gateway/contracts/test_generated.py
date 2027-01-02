"""The committed TypeScript + OpenRPC contract files are exactly what ``tui_gateway/contracts``
renders, and the contract catalog covers the whole wire.

Regenerate with ``.venv/bin/python scripts/gen_gateway_contracts.py`` when a model changes. The
two files are listed in ``scripts/ci/classify_changes.py::_PY_RELEVANT_CONTRACT_FILES`` so a
TS-only PR that edits them still runs this test.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

from hermes_agent.compat.paths import current_path

REPO = Path(__file__).resolve().parents[3]
GEN = REPO / "scripts" / "gen_gateway_contracts.py"


@pytest.fixture(scope="module")
def gen():
    spec = importlib.util.spec_from_file_location("gen_gateway_contracts", GEN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_generated_files_are_current(gen):
    """Both committed artefacts equal an in-memory regeneration (byte-for-byte)."""
    stale = [path.relative_to(REPO) for path, text in gen.render_all().items()
             if (path.read_text(encoding="utf-8") if path.exists() else None) != text]
    assert not stale, f"stale generated contract files {stale}: run scripts/gen_gateway_contracts.py"


# The emitter inventory the old gateway-events.json scan used, kept as the completeness oracle:
# names must come from CODE the gateway runs, never from the contract tables themselves.
_EMIT_HELPERS = ("_emit", "_broadcast_global_event", "_voice_emit", "_pet_emit", "_emit_tool_lifecycle")
_LITERAL_EMIT = re.compile(r"\b(?:{})\(\s*\"([a-z_][a-z0-9_.]*)\"".format("|".join(_EMIT_HELPERS)))
_OWNER_EMIT = re.compile(r"\b_fd_emit\(\s*\w+,\s*\"([a-z_][a-z0-9_.]*)\"")  # methods_voice: (owner, event, payload)
_REQUEST_HELPERS = ("server_requests\\.send", "server_requests\\.send_async", "_ask", "_read_block")
_LITERAL_REQUEST = re.compile(r"\b(?:{})\(\s*\"([a-z_][a-z0-9_.]*)\"".format("|".join(_REQUEST_HELPERS)))
# The user-device requests go to the one declaring connection through its route (tools/user_device).
_DEVICE_REQUEST = re.compile(r"\broute\.request\(\s*\"(device\.[a-z_]+)\"")
_DEVICE_REQUEST_SENDERS = ("tools/user_device/dispatch.py", "terminal_backends/device.py")
# Session-authority senders (gateway/) ask the chat's viewers, all or one:
# ask_viewer_result / ask_viewer / ask_transport / ask_connections(stream, key, "<method>", …).
_VIEWER_REQUEST = re.compile(r"\bask_(?:viewer_result|viewer|transport|connections)\(\s*[^,()]+,\s*[^,()]+,\s*\"([a-z_][a-z0-9_.]*)\"")
_LITERAL_FRAME = re.compile(r"\"method\":\s*\"event\".{0,120}?\"type\":\s*\"([a-z_][a-z0-9_.]*)\"", re.DOTALL)
_SIDE_AGENT = re.compile(r"_spawn_side_agent\((?:[^()]|\([^()]*\))*?\"([a-z_][a-z0-9_.]*\.complete)\"", re.DOTALL)
_SUBAGENT_RELAY = re.compile(r"\"(subagent\.[a-z_]+)\"")
_DESKTOP_UI_EMIT = re.compile(r"desktop_ui\.(?:emit|emit_or_error)\(\s*\"([a-z_][a-z0-9_.]*)\"")
_SETUP_READY = re.compile(r"^SETUP_READY_EVENT = \"([a-z_.]+)\"", re.MULTILINE)
_FREE_TIER_CHALLENGE = re.compile(r"^CHALLENGE_EVENT = \"([a-z_.]+)\"", re.MULTILINE)
# Session-authority local-viewer turn projections (gateway/local_viewer_events.py).
_LOCAL_VIEWER_PUBLISH = re.compile(r"\b(?:publish|_publish_execution)\(\s*\"([a-z_][a-z0-9_.]*)\"")
# A note row's live event (gateway/session_completion_notes.py: plugin.card) and the next-prompt
# suggestion (gateway/session_prompt_suggestion.py).
_NOTE_PUBLISH = re.compile(r"event_type=\s*['\"]([a-z_][a-z0-9_.]*)['\"]")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def emitted_event_names() -> set[str]:
    names: set[str] = set()
    for src in (REPO / current_path("tui_gateway")).glob("*.py"):
        text = _read(src)
        names.update(_LITERAL_EMIT.findall(text))
        names.update(_OWNER_EMIT.findall(text))
        names.update(_LITERAL_FRAME.findall(text))
        names.update(_SIDE_AGENT.findall(text))
    from tui_gateway.agent_callbacks import _CHILD_DELTA_EVENTS
    from tui_gateway.change_watcher import _CHANGE_WATCHES

    names.update(_CHANGE_WATCHES)
    names.update(_CHILD_DELTA_EVENTS.values())
    for src in (REPO / current_path("agent/subagents")).glob("*.py"):
        names.update(_SUBAGENT_RELAY.findall(_read(src)))
    names.discard("subagent.text")  # mirrored into the watch window as message.delta, never emitted
    tools_dir = REPO / current_path("tools")
    for src in [*tools_dir.glob("*.py"), *tools_dir.glob("*/tool.py")]:
        names.update(_DESKTOP_UI_EMIT.findall(_read(src)))
    names.update(_SETUP_READY.findall(_read(REPO / current_path("hermes_cli/free_tier_bootstrap.py"))))
    names.update(_FREE_TIER_CHALLENGE.findall(_read(REPO / current_path("hermes_cli/anon_challenge.py"))))
    names.update(_LOCAL_VIEWER_PUBLISH.findall(_read(REPO / current_path("gateway/local_viewer_events.py"))))
    for sender in ("gateway/session_completion_notes.py", "gateway/session_prompt_suggestion.py"):
        names.update(_NOTE_PUBLISH.findall(_read(REPO / current_path(sender))))
    return names


def sent_server_requests() -> set[str]:
    names: set[str] = set()
    for src in (REPO / current_path("tui_gateway")).glob("*.py"):
        names.update(_LITERAL_REQUEST.findall(_read(src)))
    for sender in _DEVICE_REQUEST_SENDERS:
        names.update(_DEVICE_REQUEST.findall(_read(REPO / current_path(sender))))
    for src in (REPO / "gateway").glob("*.py"):
        names.update(_VIEWER_REQUEST.findall(_read(src)))
    return names


async def _append_event(home):
    """Record through the real owner and count only the event a client can actually receive."""
    from types import SimpleNamespace

    from gateway.session_authority import LiveSession, SessionAuthority
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    with open_persistence(profile_scope(home=home)) as db:
        seed_session(db, "s", "test")
        authority = SessionAuthority(SimpleNamespace(_draining=False), profile_id=str(home), instance_id="owner",
                                     epoch=db.runtime.begin_epoch(instance_id="owner"), persistence=db)
        live = authority.sessions["s"] = LiveSession(None, "route")
        owner = AuthorityConnection(authority, object(), {"user_id": "owner"})
        request = {"id": 1, "method": "session.append_message", "params": {
            "session_id": "s", "client_id": "one", "role": "user", "content": "Hello"}}
        watermark = live.event_stream.watermark()
        try:
            reply = await owner.dispatch(request)
            event, = live.event_stream.since(*watermark)["events"]
            assert event["type"] == "session.messages.appended"
            assert event["payload"] == {"session_id": "s", "message_ids": [reply["result"]["id"]]}
            assert await owner.dispatch(request) == reply
            assert live.event_stream.since(*watermark)["events"] == [event]
            return event["type"]
        finally:
            await owner.close()


@pytest.mark.asyncio
async def test_catalog_covers_the_whole_wire(tmp_path):
    """Every registered method, every emitted event and every sent server request has a contract,
    and no contract is orphaned (a deleted handler must take its contract with it)."""
    from tui_gateway import server
    from tui_gateway.contracts import registry

    registry.assert_complete(server._methods, emitted_event_names() | {await _append_event(tmp_path)}, sent_server_requests())
