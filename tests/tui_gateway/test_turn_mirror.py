"""Turn mirroring (``tui_gateway/turn_mirror.py``): gateway-owned sessions continued from a local
surface (Desktop chat, TUI, dashboard) optionally forward each completed exchange to the session's
own platform chat.

Contract pinned here:

* ``compose_mirror_message`` renders marker + quoted user message + reply, multi-line, keeping
  blank lines inside the quote;
* ``build_mirror_plan`` is the single decision point: synthetic turns (``display_kind``,
  ``__``-prefixed rids), silent/empty replies, empty user text without images, missing targets,
  disabled config and group chats (unless explicitly allowed) all yield ``None``; ``MEDIA:``
  markers become attachments; the split switch maps to page-indicator retention;
* ``resolve_mirror_target`` reads the session row fail-closed — missing pieces skip rather than
  guess a delivery target;
* ``mirror_turn`` never raises and only enqueues complete turns of gateway-owned sessions.
"""

from __future__ import annotations

import contextlib
import re
from types import SimpleNamespace
from typing import Any

import pytest

from tui_gateway import turn_mirror


def _cfg(**platform_overrides):
    return {"display": {"platforms": {"telegram": platform_overrides}}}


def _patch_db(monkeypatch, db_or_exc):
    """Patch the session-DB context manager ``turn_mirror`` resolves at call time."""

    @contextlib.contextmanager
    def fake_db(session):
        if isinstance(db_or_exc, Exception):
            raise db_or_exc
        yield db_or_exc

    monkeypatch.setattr("tui_gateway.session_workdir._session_db", fake_db)


class _FakeDB:
    def __init__(self, row):
        self._row = row

    def get_session(self, session_id):
        return self._row


class TestComposeMirrorMessage:
    def test_quotes_multiline_and_keeps_blank_lines(self):
        msg = turn_mirror.compose_mirror_message("line1\n\nline3", "reply", "📲")
        assert msg == "📲\n\n> line1\n>\n> line3\n\nreply"

    def test_empty_label_hides_the_marker(self):
        assert turn_mirror.compose_mirror_message("hi", "yo", "") == "> hi\n\nyo"

    def test_reply_is_right_trimmed(self):
        assert turn_mirror.compose_mirror_message("q", "reply\n\n\n", "") == "> q\n\nreply"

    def test_timestamp_joins_the_marker_line(self):
        assert turn_mirror.compose_mirror_message("q", "r", "📲", "2026-12-09 16:40") == (
            "📲 2026-12-09 16:40\n\n> q\n\nr")


class TestMirrorSettings:
    def test_disabled_by_default(self):
        assert turn_mirror.mirror_settings({}, "telegram") is None

    def test_enabled_resolution_and_defaults(self):
        assert turn_mirror.mirror_settings(_cfg(mirror_local_turns=True), "telegram") == {
            "silent": True, "chunk_indicators": True, "label": "📲",
            "timestamp": False, "allow_groups": False, "attachments": True,
        }

    def test_truthy_tokens_normalise(self):
        assert turn_mirror.mirror_settings(_cfg(mirror_local_turns="off"), "telegram") is None
        assert turn_mirror.mirror_settings(_cfg(mirror_local_turns="on"), "telegram") is not None
        settings = turn_mirror.mirror_settings(
            _cfg(mirror_local_turns=True, mirror_local_turns_silent=False), "telegram")
        assert settings is not None
        assert settings["silent"] is False

    def test_split_switch_maps_to_chunk_indicators(self):
        plain = turn_mirror.mirror_settings(_cfg(mirror_local_turns=True), "telegram")
        split = turn_mirror.mirror_settings(
            _cfg(mirror_local_turns=True, mirror_local_turns_4096_split=True), "telegram")
        assert plain is not None and split is not None
        assert plain["chunk_indicators"] is True
        assert split["chunk_indicators"] is False


def _plan(**overrides: Any):
    kwargs: dict[str, Any] = dict(
        platform="telegram", chat_id="123", thread_id=None, chat_type="dm",
        user_text="hello", reply_text="world", display_kind=None, rid="rid-1",
        cfg=_cfg(mirror_local_turns=True),
    )
    kwargs.update(overrides)
    return turn_mirror.build_mirror_plan(**kwargs)


class TestBuildMirrorPlan:
    def test_basic_plan_fields(self):
        plan = _plan(thread_id="77")
        assert plan is not None
        assert plan.platform == "telegram"
        assert plan.chat_id == "123"
        assert plan.thread_id == "77"
        assert plan.message == "📲\n\n> hello\n\nworld"
        assert plan.silent is True
        assert plan.chunk_indicators is True
        assert plan.dedupe_key

    def test_synthetic_turns_blocked(self):
        assert _plan(display_kind="auto_continue") is None
        assert _plan(rid="__auto_continue__123") is None

    def test_silent_and_empty_replies_blocked(self):
        assert _plan(reply_text="[SILENT]") is None
        assert _plan(reply_text=" [SILENT] ") is None
        assert _plan(reply_text="") is None
        assert _plan(reply_text=None) is None

    def test_empty_or_nonstring_user_text_blocked(self):
        assert _plan(user_text="") is None
        assert _plan(user_text="   ") is None
        assert _plan(user_text=None) is None
        assert _plan(user_text=123) is None
        assert _plan(user_text=[{"type": "text", "text": "hi"}]) is None

    def test_missing_target_and_disabled_config_blocked(self):
        assert _plan(platform="") is None
        assert _plan(chat_id="") is None
        assert _plan(cfg={}) is None

    def test_group_chat_blocked_unless_allowed(self):
        assert _plan(chat_type="group") is None
        assert _plan(chat_type="channel") is None
        allowed = _plan(chat_type="group", cfg=_cfg(
            mirror_local_turns=True, mirror_local_turns_allow_groups=True))
        assert allowed is not None
        assert _plan(chat_type="dm") is not None

    def test_timestamp_appended_when_enabled(self):
        plan = _plan(cfg=_cfg(mirror_local_turns=True, mirror_local_turns_timestamp=True))
        assert plan is not None
        assert re.search(r"📲 \d{4}-\d{2}-\d{2} \d{2}:\d{2}\n\n> hello\n\nworld", plan.message)

    def test_media_markers_become_attachments(self, tmp_path):
        image = tmp_path / "shot.png"
        image.write_bytes(b"x")
        plan = _plan(reply_text=f"see MEDIA:{image}\n\ndone")
        assert plan is not None
        assert plan.media_files == ((str(image), False),)
        assert "MEDIA:" not in plan.message
        assert "see" in plan.message and "done" in plan.message

    def test_image_only_turn_is_mirrored(self, tmp_path):
        image = tmp_path / "shot.png"
        image.write_bytes(b"x")
        plan = _plan(user_text="", images=[str(image)])
        assert plan is not None
        assert "> [image]" in plan.message
        assert plan.media_files == ((str(image), False),)

    def test_file_only_reply_is_mirrored(self, tmp_path):
        doc = tmp_path / "report.pdf"
        doc.write_bytes(b"x")
        plan = _plan(reply_text=f"MEDIA:{doc}")
        assert plan is not None
        assert "[file]" in plan.message
        assert plan.media_files == ((str(doc), False),)

    def test_negative_chat_id_without_type_is_treated_as_group(self):
        assert _plan(chat_id="-100123", chat_type=None) is None

    def test_unknown_chat_type_is_not_mirrored_by_default(self):
        assert _plan(chat_type=None) is None
        assert _plan(chat_type="", chat_id="860") is None

    def test_attachments_can_be_disabled(self, tmp_path):
        image = tmp_path / "shot.png"
        image.write_bytes(b"x")
        plan = _plan(reply_text=f"see MEDIA:{image}",
                     cfg=_cfg(mirror_local_turns=True, mirror_local_turns_attachments=False))
        assert plan is not None
        assert plan.media_files == ()
        assert "MEDIA:" not in plan.message


class TestResolveMirrorTarget:
    def test_reads_row_facts(self, monkeypatch):
        _patch_db(monkeypatch, _FakeDB({"source": "telegram", "chat_id": "860",
                                        "thread_id": None, "chat_type": "dm"}))
        session = {"session_key": "agent:main:telegram:dm:860"}
        assert turn_mirror.resolve_mirror_target(session, SimpleNamespace(session_id="sid1")) == (
            "telegram", "860", None, "dm")

    def test_thread_id_passthrough(self, monkeypatch):
        _patch_db(monkeypatch, _FakeDB({"source": "telegram", "chat_id": "860",
                                        "thread_id": "77", "chat_type": "group"}))
        session = {"session_key": "s1"}
        assert turn_mirror.resolve_mirror_target(session, SimpleNamespace(session_id="sid1")) == (
            "telegram", "860", "77", "group")

    def test_missing_fields_fail_closed(self, monkeypatch):
        _patch_db(monkeypatch, _FakeDB({}))
        session = {"session_key": "s1"}
        assert turn_mirror.resolve_mirror_target(session, SimpleNamespace(session_id="sid1")) == ("", "", None, "")

    def test_db_failure_fails_closed(self, monkeypatch):
        _patch_db(monkeypatch, RuntimeError("db unavailable"))
        session = {"session_key": "s1"}
        assert turn_mirror.resolve_mirror_target(session, SimpleNamespace(session_id="sid1")) == ("", "", None, "")

    def test_no_session_id_skips_without_db(self, monkeypatch):
        def boom(session):  # pragma: no cover - must not be reached
            raise AssertionError("db must not be opened without a session id")

        monkeypatch.setattr("tui_gateway.session_workdir._session_db", boom)
        assert turn_mirror.resolve_mirror_target({}, SimpleNamespace(session_id="")) == ("", "", None, "")


class TestMirrorTurn:
    @pytest.fixture
    def enqueued(self, monkeypatch):
        plans = []
        monkeypatch.setattr("tui_gateway.turn_mirror_outbox.resume_pending", lambda: None)
        monkeypatch.setattr("tui_gateway.turn_mirror_outbox.enqueue",
                            lambda plan, key: plans.append((plan, key)))
        monkeypatch.setattr(
            "tui_gateway.server._load_cfg", lambda: _cfg(mirror_local_turns=True))
        return plans

    def test_enqueues_for_gateway_owned_session(self, monkeypatch, enqueued):
        _patch_db(monkeypatch, _FakeDB({"source": "telegram", "chat_id": "860",
                                        "thread_id": None, "chat_type": "dm"}))
        session = {"session_key": "agent:main:telegram:dm:860"}
        turn_mirror.mirror_turn(session, SimpleNamespace(session_id="sid1"), "hello", "world",
                                rid="r1")
        assert len(enqueued) == 1
        plan, key = enqueued[0]
        assert plan.platform == "telegram"
        assert plan.chat_id == "860"
        assert "> hello" in plan.message
        assert key == "sid1:r1"

    def test_skips_group_by_default(self, monkeypatch, enqueued):
        _patch_db(monkeypatch, _FakeDB({"source": "telegram", "chat_id": "-100",
                                        "thread_id": None, "chat_type": "group"}))
        turn_mirror.mirror_turn({"session_key": "s1"}, SimpleNamespace(session_id="sid1"),
                                "hello", "world")
        assert enqueued == []

    def test_skips_non_gateway_sources(self, monkeypatch, enqueued):
        _patch_db(monkeypatch, _FakeDB({"source": "tui", "chat_id": "860", "thread_id": None}))
        turn_mirror.mirror_turn({"session_key": "s1"}, SimpleNamespace(session_id="sid1"), "hello", "world")
        assert enqueued == []

    def test_skips_disabled_config(self, monkeypatch, enqueued):
        monkeypatch.setattr("tui_gateway.server._load_cfg", dict)
        _patch_db(monkeypatch, _FakeDB({"source": "telegram", "chat_id": "860", "thread_id": None}))
        turn_mirror.mirror_turn({"session_key": "s1"}, SimpleNamespace(session_id="sid1"), "hello", "world")
        assert enqueued == []

    def test_never_raises_on_db_failure(self, monkeypatch, enqueued):
        _patch_db(monkeypatch, RuntimeError("db unavailable"))
        turn_mirror.mirror_turn({"session_key": "s1"}, SimpleNamespace(session_id="sid1"), "hello", "world")
        assert enqueued == []
