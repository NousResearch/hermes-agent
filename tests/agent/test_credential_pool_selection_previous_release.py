"""``agent.credential_pool_selection`` loads against a v0.23.6-cached ``utils.files``."""

from __future__ import annotations

import importlib
import sys
import types

import agent
import utils


def test_credential_pool_selection_imports_against_v0236_utils_files(tmp_path, monkeypatch):
    current = importlib.import_module("agent.credential_pool_selection")
    monkeypatch.setattr(agent, "credential_pool_selection", current)
    monkeypatch.delitem(sys.modules, "agent.credential_pool_selection")

    real_files = importlib.import_module("utils.files")
    legacy = types.ModuleType("utils.files")
    for name, value in vars(real_files).items():
        if name != "probe_atomic_write":
            setattr(legacy, name, value)
    monkeypatch.setitem(sys.modules, "utils.files", legacy)
    monkeypatch.setattr(utils, "files", legacy)

    selection = importlib.import_module("agent.credential_pool_selection")

    pool = selection.CredentialPoolSelectionMixin()
    pool.provider = "openai-codex"
    entry = types.SimpleNamespace(id="entry-12345678", label="work", source="oauth")
    monkeypatch.setattr(selection, "borrowed_pool_root", lambda _provider: None)
    monkeypatch.setattr("agent.credential_pool._singleton_target_for_entry", lambda _pool, _entry: None)
    monkeypatch.setattr("hermes_cli.auth._auth_file_path", lambda: tmp_path / "auth.json")
    assert pool._store_can_save_rotation(entry) is False
