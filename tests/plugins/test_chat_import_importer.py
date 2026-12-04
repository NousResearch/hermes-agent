from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from persistence import StoreContention
from persistence.housekeeping.maintenance import ImportResult
from persistence_assembly import open_persistence, profile_scope

PLUGIN_DIR = Path(__file__).resolve().parents[2] / "plugins" / "chat-import"


def _load(relative: str, name: str):
    spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


parsers = _load("parsers.py", "hermes_chat_import_parsers_importer_test")
importer = _load("importer.py", "hermes_chat_import_importer_test")


def _conversation(conv_id="conv-1", title="Hello", created_at=1710500000000, messages=None):
    return parsers.ImportedConversation(
        id=conv_id,
        provider="chatgpt",
        title=title,
        created_at=created_at,
        messages=messages
        if messages is not None
        else [
            parsers.ImportedMessage(id="m2", role="assistant", content="Hi there", created_at=1710500005000),
            parsers.ImportedMessage(id="m1", role="user", content="Hi", created_at=1710500000000),
        ],
    )


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as handle:
        yield handle


class _Maintenance:
    def __init__(self, store, import_sessions):
        self._store, self._import_sessions = store, import_sessions

    def import_sessions(self, sessions):
        return self._import_sessions(self._store, sessions)


class _Store:
    """A real store whose import refuses or fails for chosen conversations."""

    def __init__(self, store, import_sessions):
        self.maintenance = _Maintenance(store, import_sessions)


@pytest.mark.parametrize(("value", "expected"), [(None, None), (1710500000, 1710500000), (1710500000000, 1710500000)])
def test_to_seconds(value, expected):
    assert importer.to_seconds(value) == expected


def test_to_session_matches_the_hermes_import_contract():
    session = importer.to_session(_conversation())

    assert session == {
        "id": "conv-1",
        "source": "chatgpt",
        "title": "Hello",
        "started_at": 1710500000,
        "messages": [
            {"role": "user", "content": "Hi", "timestamp": 1710500000},
            {"role": "assistant", "content": "Hi there", "timestamp": 1710500005},
        ],
    }


def test_to_session_falls_back_to_the_first_message_time():
    conversation = _conversation(
        created_at=None,
        messages=[
            parsers.ImportedMessage(id="m0", role="user", content="no time"),
            parsers.ImportedMessage(id="m1", role="assistant", content="later", created_at=1710500009000),
        ],
    )

    session = importer.to_session(conversation)

    assert session["started_at"] == 1710500009
    assert session["messages"][-1] == {"role": "user", "content": "no time"}


def test_invisible_suffix_matches_hermes_chat_sync():
    suffix = importer.invisible_suffix_for("thread-1")

    assert suffix
    assert set(suffix) <= {"\u200b", "\u200c", "\u200d"}
    assert suffix == importer.invisible_suffix_for("thread-1")
    assert suffix != importer.invisible_suffix_for("thread-2")


def test_imports_then_skips_the_same_conversation(store):
    first = importer.import_conversations(store, [_conversation()])
    second = importer.import_conversations(store, [_conversation()])

    assert first.imported == ["conv-1"] and not first.failed
    assert second.skipped == ["conv-1"] and not second.failed
    assert store.sessions.get("conv-1").as_session_row()["source"] == "chatgpt"
    assert [m.as_wire_row()["content"] for m in store.messages.read_transcript("conv-1")] == ["Hi", "Hi there"]


def test_duplicate_titles_get_an_invisible_suffix(store):
    result = importer.import_conversations(store, [_conversation("conv-1"), _conversation("conv-2")])

    assert result.imported == ["conv-1", "conv-2"] and not result.failed
    assert store.sessions.get("conv-2").as_session_row()["title"] == "Hello" + importer.invisible_suffix_for("conv-2")


def test_reports_progress_and_failures(store):
    seen = []

    def refuse(real, sessions):
        if sessions[0]["id"] == "conv-bad":
            return ImportResult(ok=False, imported=0, skipped=0, detached=0, errors=({"error": "refused"},))
        return real.maintenance.import_sessions(sessions)

    result = importer.import_conversations(
        _Store(store, refuse), [_conversation("conv-bad"), _conversation("conv-ok", title="Ok")],
        on_progress=seen.append)

    assert seen == ["conv-ok"]
    assert result.imported == ["conv-ok"]
    assert result.failed == {"conv-bad": "refused"}


def test_a_database_error_fails_only_that_conversation(store):
    def lock(real, sessions):
        if sessions[0]["id"] == "conv-locked":
            raise StoreContention("database is locked")
        return real.maintenance.import_sessions(sessions)

    result = importer.import_conversations(
        _Store(store, lock), [_conversation("conv-locked"), _conversation("conv-ok", title="Ok")])

    assert result.imported == ["conv-ok"]
    assert result.failed == {"conv-locked": "database is locked"}
