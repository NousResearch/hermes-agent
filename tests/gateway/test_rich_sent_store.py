"""The sent-message index holds message text, so only the gateway's account may read it."""
import os
import stat

import pytest

from gateway import rich_sent_store


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("existing_mode", [None, 0o644])
def test_index_is_owner_only_under_a_permissive_umask(tmp_path, monkeypatch, existing_mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    index = tmp_path / "state" / "rich_sent_index.json"
    if existing_mode is not None:  # written by an earlier release
        index.parent.mkdir()
        index.write_text('{"chat-1:41": {"t": "older", "ts": 1}}', encoding="utf-8")
        index.chmod(existing_mode)
    previous = os.umask(0o022)
    try:
        assert rich_sent_store.record("chat-1", 42, "preview")
    finally:
        os.umask(previous)
    assert stat.S_IMODE(index.stat().st_mode) == 0o600
    assert rich_sent_store.lookup("chat-1", 42) == "preview"
    assert rich_sent_store.lookup("chat-1", 41) == ("older" if existing_mode is not None else None)
