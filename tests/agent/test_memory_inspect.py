"""``hermes memory inspect``: why a saved note cannot be selected, as a read-only dry run."""

import socket

from agent.memory_inspect import IndexedNote, check_indexed_notes
from agent.memory_provider import MemoryProvider
from hermes_cli import memory_setup


class _OpaqueProvider(MemoryProvider):
    name = "opaque"

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        raise AssertionError("inspect must not initialize (and so connect) the provider")

    def get_tool_schemas(self):
        return []


def test_indexed_notes_flag_missing_title_and_stale_link_and_hide_scoped_out_notes():
    notes = [
        IndexedNote("deploy.md", "Deploy steps", "Run the deploy script. See [[rollback]] and [[old-runbook]]."),
        IndexedNote("rollback.md", "", "Rollback the deploy with the previous tag."),
        IndexedNote("secret.md", "Deploy keys", "deploy keys for the other team",
                     visible=False, hidden_reason="belongs to another profile"),
    ]
    report = check_indexed_notes("indexed", notes, query="deploy")
    codes = {n.ref: [w.code for w in n.warnings] for n in report.notes}

    assert codes["deploy.md"] == ["broken_link"]  # old-runbook is gone; rollback resolves by stem
    assert "old-runbook" in report.notes[0].warnings[0].message
    assert codes["rollback.md"] == ["missing_title"]
    assert codes["secret.md"] == ["not_visible"]
    assert report.matches == ["deploy.md", "rollback.md"]  # the scoped-out match never appears


def test_cli_inspect_is_offline_read_only_and_says_when_a_provider_is_unsupported(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mem = tmp_path / "memories"
    mem.mkdir()
    (mem / "MEMORY.md").write_text("Staging deploy uses blue/green\n§\nPrefers tabs", encoding="utf-8")
    (mem / "USER.md").write_text("Deploy owner is Sam", encoding="utf-8")
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in mem.iterdir()}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda: {
        "memory": {"provider": "opaque", "user_profile_enabled": False}})
    monkeypatch.setattr(memory_setup, "_get_available_providers",
                        lambda: [("opaque", "remote", _OpaqueProvider())])

    def _no_network(*_a, **_k):
        raise AssertionError("memory inspect made a network call")
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)

    class _Args:
        query = "deploy"
        json = False
    memory_setup.memory_command(type("A", (_Args,), {"memory_command": "inspect"})())
    out = capsys.readouterr().out

    assert 'Preview "deploy": MEMORY.md#1\n' in out  # USER.md#1 matches too but is switched off
    assert "USER.md#1" in out and "memory.user_profile_enabled: false" in out
    assert "opaque: not supported" in out
    assert {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in mem.iterdir()} == before
