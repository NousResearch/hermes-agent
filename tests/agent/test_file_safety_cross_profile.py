"""The active-profile resolver in agent/file_safety never crashes the tool that asks."""
from __future__ import annotations


def test_falls_back_to_default_on_resolution_failure(monkeypatch):
    """If HERMES_HOME resolution raises, return 'default' rather than crashing the tool."""
    import agent.file_safety as fs

    def _boom():
        raise RuntimeError("simulated")

    monkeypatch.setattr(fs, "_hermes_home_path", _boom)
    assert fs._resolve_active_profile_name() == "default"
