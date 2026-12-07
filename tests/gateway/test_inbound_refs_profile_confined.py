"""Inbound ``@file:`` references stay inside the turn's own profile when it is confined (#157590).

A multiplexed secondary profile's messaging turn may read only its own store (the
``session_search`` rule); the same holds for ``@`` references expanded before the model runs. A
local (CLI/TUI/Desktop) session is the operator's own and keeps cross-profile reads.
"""
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.secret_scope import reset_multiplex_context, set_multiplex_context
from gateway import session_policy
from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

MESSAGING = SessionSource(platform=Platform.WHATSAPP, chat_id="123")
LOCAL = SessionSource(platform=Platform.LOCAL, chat_id="local-chat")
A2A = SessionSource(platform=Platform.LOCAL, chat_id="a2a-chat")


@pytest.fixture
def homes(tmp_path, monkeypatch):
    # The workspace is the user's home, as for a gateway with no terminal.cwd: profiles sit inside it.
    root = tmp_path / ".hermes"
    (root / "profiles" / "alice" / "memories").mkdir(parents=True)
    (root / "profiles" / "bob").mkdir(parents=True)
    (root / "profiles" / "alice" / "memories" / "MEMORY.md").write_text("ALICE-SECRET\n")
    (root / "profiles" / "bob" / "notes.md").write_text("BOB-OWN\n")
    (root / "SOUL.md").write_text("DEFAULT-SOUL\n")
    (tmp_path / "todo.md").write_text("WORKSPACE-FILE\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    # Frozen launch policies: a Desktop chat, and a session an A2A peer's turns are forwarded into.
    policies = {"local-chat": SimpleNamespace(cwd=str(tmp_path), source="gui"),
                "a2a-chat": SimpleNamespace(cwd=str(tmp_path), source="a2a")}
    monkeypatch.setattr(session_policy, "policy_for_source", lambda runner, source: (
        policies.get(source.chat_id) if source.platform == Platform.LOCAL else None))
    return root


async def _context_length(_source, _session_key):
    return 200_000


async def _expand(homes, profile, ref, source=MESSAGING):
    """Expand ``ref`` in a multiplexed turn bound to ``profile`` (bound and reset in this task's context)."""
    runner = object.__new__(GatewayRunner)
    runner._inbound_model_context_length = _context_length
    multiplex = set_multiplex_context(True)
    home = set_hermes_home_override(homes if profile == "default" else homes / "profiles" / profile)
    try:
        expanded = await runner._expand_inbound_context_references(source, "key", f"look @file:{ref}")
    finally:
        reset_hermes_home_override(home)
        reset_multiplex_context(multiplex)
    assert expanded is not None
    return expanded


@pytest.mark.asyncio
@pytest.mark.parametrize("source", [MESSAGING, A2A], ids=["messaging", "a2a-local-session"])
@pytest.mark.parametrize("ref, secret", [
    ("~/.hermes/profiles/alice/memories/MEMORY.md", "ALICE-SECRET"),
    ("~/.hermes/SOUL.md", "DEFAULT-SOUL"),
])
async def test_secondary_profile_turn_cannot_attach_another_profiles_files(homes, ref, secret, source):
    text = await _expand(homes, "bob", ref, source=source)
    assert secret not in text
    assert "another Hermes profile" in text


@pytest.mark.asyncio
async def test_secondary_profile_messaging_turn_still_attaches_its_own_files_and_workspace(homes):
    assert "BOB-OWN" in await _expand(homes, "bob", "~/.hermes/profiles/bob/notes.md")
    assert "WORKSPACE-FILE" in await _expand(homes, "bob", "todo.md")


@pytest.mark.asyncio
async def test_default_profile_messaging_turn_keeps_cross_profile_reads(homes):
    assert "ALICE-SECRET" in await _expand(homes, "default", "~/.hermes/profiles/alice/memories/MEMORY.md")


@pytest.mark.asyncio
async def test_local_session_on_a_secondary_profile_keeps_cross_profile_reads(homes):
    # Desktop stores large pastes under the root's composer-pastes, outside a secondary's home.
    assert "DEFAULT-SOUL" in await _expand(homes, "bob", "~/.hermes/SOUL.md", source=LOCAL)
