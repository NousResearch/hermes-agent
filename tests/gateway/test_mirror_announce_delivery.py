"""Tests for gateway.mirror.announce_delivery() and cron delivery mail stamping."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from unittest.mock import MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.mirror import announce_delivery
from gateway.session import SessionSource, SessionStore
from persistence.conversation.sessions import MAX_TITLE_LENGTH, NewSession, TitleSource
from persistence_assembly import open_persistence, profile_scope


def _create_session(session_id: str, *, title: str | None = None, hidden: bool = False) -> None:
    with open_persistence(profile_scope()) as store:
        store.sessions.create(NewSession(session_id=session_id, source="telegram"))
        if title is not None:
            store.sessions.set_title(session_id, title)
        if hidden:
            store.sessions.set_hidden(session_id, True)


class TestAnnounceDelivery:
    def test_stamps_activity_unread_and_derived_title(self):
        """An untitled session gets activity bumped, marked unread, and a DERIVED title."""
        _create_session("sess_mail_001")
        with open_persistence(profile_scope()) as store:
            store.sessions.set_read("sess_mail_001", True)

        now = time.time() + 60.0
        announce_delivery("sess_mail_001", "Morning Brief", now=now)

        with open_persistence(profile_scope()) as store:
            rec = store.sessions.get("sess_mail_001")
            summary = store.sessions.summary("sess_mail_001")
            title_source = store.sessions.get_title_source("sess_mail_001")
        assert rec is not None
        assert rec.last_activity_at == pytest.approx(now)
        assert rec.last_read_at == 0.0
        assert summary is not None and summary.unread is True
        assert rec.title == "Morning Brief"
        assert title_source is TitleSource.DERIVED

    def test_preserves_existing_user_llm_and_derived_titles(self):
        """announce_delivery never overwrites an existing title, while still marking unread."""
        now = time.time() + 60.0
        for sid, setup in (
            ("sess_user_titled", lambda s, i: s.sessions.set_title(i, "My Chat")),
            ("sess_llm_titled", lambda s, i: s.sessions.set_auto_title(i, "LLM Title", source=TitleSource.LLM)),
            ("sess_derived_titled", lambda s, i: s.sessions.set_auto_title(i, "First Brief", source=TitleSource.DERIVED)),
        ):
            _create_session(sid)
            with open_persistence(profile_scope()) as store:
                setup(store, sid)
                store.sessions.set_read(sid, True)

            announce_delivery(sid, "New Brief", now=now)

            with open_persistence(profile_scope()) as store:
                rec = store.sessions.get(sid)
            assert rec is not None
            assert rec.title != "New Brief"
            assert rec.last_read_at == 0.0
            assert rec.last_activity_at == pytest.approx(now)

    def test_preserves_hidden_canonical_bot_chat_title(self):
        """Hidden canonical Bot Chat keeps its identity title while still receiving unread/activity."""
        _create_session("sess_bot_chat", title="Bot Chat", hidden=True)
        with open_persistence(profile_scope()) as store:
            store.sessions.set_read("sess_bot_chat", True)

        now = time.time() + 60.0
        announce_delivery("sess_bot_chat", "Daily Digest", now=now)

        with open_persistence(profile_scope()) as store:
            rec = store.sessions.get("sess_bot_chat")
        assert rec is not None
        assert rec.title == "Bot Chat"
        assert rec.last_read_at == 0.0
        assert rec.last_activity_at == pytest.approx(now)

    def test_title_uniqueness_fallback_ladder(self):
        """Duplicate titles fall back: base -> base · timestamp -> base · timestamp (id suffix)."""
        ts = datetime(2026, 12, 21, 7, 5).timestamp()
        for sid in ("sess_dup_aaa111", "sess_dup_bbb222", "sess_dup_ccc333"):
            _create_session(sid)

        announce_delivery("sess_dup_aaa111", "Daily Brief", now=ts)
        announce_delivery("sess_dup_bbb222", "Daily Brief", now=ts)
        announce_delivery("sess_dup_ccc333", "Daily Brief", now=ts)

        with open_persistence(profile_scope()) as store:
            t1 = store.sessions.get("sess_dup_aaa111").title
            t2 = store.sessions.get("sess_dup_bbb222").title
            t3 = store.sessions.get("sess_dup_ccc333").title

        assert t1 == "Daily Brief"
        assert t2 == "Daily Brief · Dec 21, 7:05 AM"
        assert t3 == "Daily Brief · Dec 21, 7:05 AM (ccc333)"

    def test_timestamp_fallback_uses_profile_timezone(self, tmp_path, monkeypatch):
        """Disambiguated delivery titles follow the active profile's timezone, not UTC host clock."""
        import hermes_time

        home = tmp_path / "tz_profile"
        home.mkdir()
        (home / "config.yaml").write_text("timezone: America/New_York\n", encoding="utf-8")
        monkeypatch.setenv("HERMES_HOME", str(home))
        hermes_time.reset_cache()
        try:
            # 2026-12-21 15:05 UTC == 10:05 AM EST in America/New_York.
            ts = datetime(2026, 12, 21, 15, 5, tzinfo=UTC).timestamp()
            _create_session("sess_tz_1")
            _create_session("sess_tz_2")
            announce_delivery("sess_tz_1", "Market Brief", now=ts)
            announce_delivery("sess_tz_2", "Market Brief", now=ts)
            with open_persistence(profile_scope()) as store:
                t2 = store.sessions.get("sess_tz_2").title
        finally:
            hermes_time.reset_cache()

        assert t2 == "Market Brief · Dec 21, 10:05 AM"

    def test_whitespace_session_id_is_noop(self):
        """A whitespace-only session_id skips persistence without opening or writing state.db."""
        with patch("persistence_assembly.open_persistence") as mock_open:
            announce_delivery("   ", "Ignored")
        mock_open.assert_not_called()

    def test_long_and_control_char_titles_sanitized_within_max_length(self):
        """Overlong titles and control/invisible chars clamp cleanly across all fallback rungs."""
        ts = datetime(2026, 12, 21, 15, 30).timestamp()
        noisy = "\x00\u200b  " + ("Report " * 25) + "\n\ttrailing  "
        for sid in ("sess_long_111111", "sess_long_222222", "sess_long_333333"):
            _create_session(sid)
            announce_delivery(sid, noisy, now=ts)

        with open_persistence(profile_scope()) as store:
            titles = [store.sessions.get(sid).title for sid in ("sess_long_111111", "sess_long_222222", "sess_long_333333")]

        assert len(set(titles)) == 3
        for title in titles:
            assert title is not None
            assert len(title) <= MAX_TITLE_LENGTH
            assert "\x00" not in title and "\u200b" not in title
        assert titles[2].endswith("(333333)")

    def test_empty_title_still_stamps_activity_and_unread(self):
        """No title or whitespace-only title still bumps activity and marks unread."""
        _create_session("sess_notitle")
        with open_persistence(profile_scope()) as store:
            store.sessions.set_read("sess_notitle", True)

        now = time.time() + 60.0
        announce_delivery("sess_notitle", "   \x00  ", now=now)

        with open_persistence(profile_scope()) as store:
            rec = store.sessions.get("sess_notitle")
        assert rec is not None
        assert rec.title is None
        assert rec.last_read_at == 0.0
        assert rec.last_activity_at == pytest.approx(now)

    def test_raises_on_store_failure_by_contract(self):
        """announce_delivery propagates store errors so callers control failure policy."""
        broken_store = MagicMock()
        broken_store.sessions.touch_activity.side_effect = OSError("disk full")

        from persistence_assembly import Persistence

        def _fake_open(_scope):
            return Persistence(profile_scope(), read_only=False, bind=lambda: broken_store, release=lambda: None)

        with patch("persistence_assembly.open_persistence", _fake_open):
            with pytest.raises(OSError, match="disk full"):
                announce_delivery("sess_fail", "Morning Brief")

    def test_profile_isolation_follows_active_hermes_home(self, tmp_path, monkeypatch):
        """announce_delivery writes only to the active profile's state.db."""
        home_a = tmp_path / "profile_a"
        home_b = tmp_path / "profile_b"
        home_a.mkdir()
        home_b.mkdir()

        monkeypatch.setenv("HERMES_HOME", str(home_a))
        _create_session("sess_shared_id")
        monkeypatch.setenv("HERMES_HOME", str(home_b))
        _create_session("sess_shared_id")

        announce_delivery("sess_shared_id", "Profile B Brief", now=time.time() + 60.0)

        with open_persistence(profile_scope()) as store_b:
            rec_b = store_b.sessions.get("sess_shared_id")
        monkeypatch.setenv("HERMES_HOME", str(home_a))
        with open_persistence(profile_scope()) as store_a:
            rec_a = store_a.sessions.get("sess_shared_id")

        assert rec_b is not None and rec_b.title == "Profile B Brief" and rec_b.last_read_at == 0.0
        assert rec_a is not None and rec_a.title is None and rec_a.last_read_at is None


class TestCronMirrorAnnounceIntegration:
    def test_maybe_mirror_cron_delivery_stamps_real_session_and_redacts_job_name(self, tmp_path):
        """A confirmed cron mirror stamps the target session unread, active, and titled with the
        redacted display name (never leaking secrets from the job name into the title)."""
        from cron.scheduler_delivery import _maybe_mirror_cron_delivery

        fake_secret = "sk-" + "Z" * 32
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        source = SessionSource(platform=Platform.TELEGRAM, chat_id="4242", chat_type="dm")
        entry = store.get_or_create_session(source)
        with open_persistence(profile_scope()) as p:
            p.sessions.set_read(entry.session_id, True)

        _maybe_mirror_cron_delivery(
            {"id": "j-mail", "name": f"Digest {fake_secret}"},
            "telegram", "4242", "All systems nominal.", enabled=True,
        )

        with open_persistence(profile_scope()) as p:
            rec = p.sessions.get(entry.session_id)
            summary = p.sessions.summary(entry.session_id)
        assert rec is not None
        assert rec.last_read_at == 0.0
        assert summary is not None and summary.unread is True
        assert rec.title is not None and "Digest" in rec.title
        assert fake_secret not in rec.title

    def test_seed_cron_session_stamps_newly_created_thread_session(self, tmp_path):
        """Seeding a fresh cron thread session marks it unread and titles it from the job name."""
        from cron.scheduler_delivery import _seed_cron_thread_session

        session_store = SessionStore(tmp_path / "sessions", GatewayConfig())
        adapter = MagicMock()
        adapter._session_store = session_store

        _seed_cron_thread_session(
            {"id": "j-seed", "name": "Ops Morning Check"},
            adapter, "slack", "C123", "1700.99", "Everything green.", chat_name="ops",
        )

        seeded_source = SessionSource(
            platform=Platform.SLACK, chat_id="C123", chat_type="group",
            user_id="system:cron", thread_id="1700.99",
        )
        entry = session_store.get_or_create_session(seeded_source)
        with open_persistence(profile_scope()) as p:
            rec = p.sessions.get(entry.session_id)
            summary = p.sessions.summary(entry.session_id)
        assert rec is not None
        assert rec.title == "Ops Morning Check"
        assert rec.last_read_at == 0.0
        assert summary is not None and summary.unread is True
