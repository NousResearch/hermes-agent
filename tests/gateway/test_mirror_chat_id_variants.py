"""A platform-declared chat-id variant resolves the delivery mirror to the same session.

Reported on a live install, 2026-12-21: photon (iMessage) DM sessions are keyed ``any;-;+E.164``
inbound, while ``PHOTON_HOME_CHANNEL`` carried the bare ``+E.164`` the sidecar accepts for sends.
``_find_session_id`` matched ``chat_id`` exactly, so every cron/reminder delivery mirror landed
nowhere ("Mirror: no session found for photon:…" — 16 drops on that install, Nov 29–Dec 21 2026)
and the user's plain-text replies arrived with no context of the message they answered.

The fix: platforms may declare alternate spellings of a chat id (``PlatformEntry.chat_id_variants_fn``);
the mirror probes them after the raw id, so exact matches keep winning and single-id platforms are
unchanged.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import gateway.mirror as mirror_mod
from gateway.mirror import _find_session_id, mirror_to_session
from gateway.platform_registry import platform_registry
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

PHONE = "+447****0123"  # test-only fixture, not a real number
GUID = f"any;-;{PHONE}"


def _variants(chat_id: str) -> list[str]:
    if chat_id == PHONE:
        return [GUID]
    if chat_id == GUID:
        return [PHONE]
    return []


@pytest.fixture()
def db(tmp_path, monkeypatch):
    """The store of the profile in scope: mirror opens ``profile_scope()``, so the tmp home is the active one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    return storage_handle(tmp_path / "home")


@pytest.fixture()
def wired(db, tmp_path):
    """Point mirror's lookups at the tmp store; the sessions.json fallback stays absent."""
    with patch.object(mirror_mod, "_SESSIONS_INDEX", tmp_path / "sessions" / "sessions.json"):
        yield db


def _dm_session(db, session_id, chat_id, *, user_id="u1"):
    seed_session(db, session_id, "photon", user_id=user_id,
                 session_key=f"agent:main:photon:dm:{chat_id}",
                 chat_id=chat_id, chat_type="dm")


def _with_variants():
    return patch.object(platform_registry, "get",
                        return_value=SimpleNamespace(chat_id_variants_fn=_variants))


def test_bare_phone_target_resolves_to_guid_session(wired):
    """The reported bug: the session is keyed by the GUID, the target by the bare phone."""
    _dm_session(wired, "sess-dm", GUID)
    with _with_variants():
        assert _find_session_id("photon", PHONE) == "sess-dm"


def test_bare_phone_mirror_lands_in_guid_session(wired):
    """End to end: the delivery-mirror row lands in the GUID session's transcript."""
    _dm_session(wired, "sess-dm", GUID)
    with _with_variants():
        assert mirror_to_session("photon", PHONE, "the reminder text",
                                 source_label="cron", role="user") is True
    rows = transcript_rows(wired, "sess-dm")
    assert any("the reminder text" in str(m.get("content")) for m in rows)


def test_guid_target_resolves_to_bare_phone_session(wired):
    """Both directions: the reverse spelling resolves too."""
    _dm_session(wired, "sess-dm", PHONE)
    with _with_variants():
        assert _find_session_id("photon", GUID) == "sess-dm"


def test_exact_match_wins_over_variant(wired):
    """Raw id first: a session keyed by the bare phone is preferred for a bare-phone target."""
    _dm_session(wired, "sess-bare", PHONE)
    _dm_session(wired, "sess-guid", GUID)
    with _with_variants():
        assert _find_session_id("photon", PHONE) == "sess-bare"


def test_no_declared_variants_drops_the_mirror(wired):
    """Regression guard: without the hook the lookup is unchanged — bare phone finds nothing."""
    _dm_session(wired, "sess-dm", GUID)
    with patch.object(platform_registry, "get", return_value=None):
        assert _find_session_id("photon", PHONE) is None
        assert mirror_to_session("photon", PHONE, "the reminder text") is False


def test_entry_without_hook_behaves_as_before(wired):
    _dm_session(wired, "sess-dm", GUID)
    with patch.object(platform_registry, "get", return_value=SimpleNamespace()):
        assert _find_session_id("photon", PHONE) is None