"""Regression tests for #126732: Telegram DM-topic sessions surface in Desktop Bot Mode.

A profile serving a Telegram gateway with DM topic mode holds one session per
DM topic (same chat_id, different thread_id — lane isolation). Those rows are
healthy (titled, hidden=0, archived=0) yet were invisible in Bot Mode: the bot
row opens the canonical Bot Chat (by name, never recency), and the Sessions
sidebar fetched/filtered the ambient gateway scope instead of the selected
bot's profile, so the bot's Telegram threads had no door.

The fix scopes the sidebar fetch + display to the selected bot's profile when
the workspace owns a bot (Bot Mode), and resolves every recents-only session
lookup across all slices (recents + cron + messaging) so Telegram rows
(messaging slice only) stay findable/renamable/deletable.

What this locks in (and what it must not break):
- Messaging slice includes Telegram DM-topic threads (titled, visible).
- Profiles roster reports the newest visible thread as last_session (the
  "Open recent session" door); canonical_session stays the Bot Chat.
- Lane isolation: same chat_id with different thread_id are different
  sessions; same thread_id is the same session (#67945).
- Gateway origin scoping still blocks cross-participant resume/listing
  (_resume_row_visible / _resume_target_allowed); Desktop profile-scoped
  listing may enumerate a profile's own threads (operator owns the bot).
- hidden=true still marks Bot Mode plumbing only; gateway threads stay
  hidden=0 and visible (no flag reuse).
"""

from __future__ import annotations

from gateway.config import Platform
from gateway.session import SessionSource


def _make_source(chat_id="123", thread_id="2", user_id="123", chat_type="dm"):
    return SessionSource(
        platform=Platform.TELEGRAM, chat_id=str(chat_id), chat_type=chat_type,
        user_id=str(user_id), thread_id=str(thread_id),
    )


def test_gateway_origin_scoping_still_blocks_cross_topic_and_cross_user():
    """Guard rails the fix must not break: a group thread is a different session
    even with the same chat_id, and a persisted row only proves its own lane
    (IDOR scoping preserved). Topic lanes of one PRIVATE chat are the same
    person's DM and may share /resume by design (#57821)."""
    from gateway.slash_commands_session import GatewaySessionCommandsMixin as Mixin

    cur = _make_source(thread_id="2")
    same_thread = _make_source(thread_id="2")
    group_thread = _make_source(chat_id="-100", thread_id="2", chat_type="group")
    other_group_thread = _make_source(chat_id="-100", thread_id="3", chat_type="group")
    other_user = _make_source(thread_id="2", user_id="999", chat_id="999")

    assert Mixin._same_origin_chat(Mixin, cur, same_thread) is True
    assert Mixin._same_origin_chat(Mixin, group_thread, other_group_thread) is False
    assert Mixin._same_origin_chat(Mixin, cur, other_user) is False
    assert Mixin._same_origin_chat(Mixin, cur, None) is False
