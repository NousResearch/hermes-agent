"""A send to a WhatsApp phone number mirrors into the contact's LID-keyed DM session.

A WhatsApp DM session row keeps the JID the contact wrote from as its ``chat_id``, and with
LID addressing that is ``<lid>@lid``. An outbound target usually names the phone
(``<phone>@s.whatsapp.net``, ``+<phone>`` or bare digits, as given to ``hermes send``,
``send_message`` or a cron home channel), so
``_find_session_id`` matched nothing, ``mirror_to_session`` returned False and the copy was
dropped: the agent answering that contact later never saw what had been sent to it.

The fix looks up every spelling of the same account, all of them in state.db before the
sessions.json fallback. It crosses the LID/phone namespace only through a ``lid-mapping`` file
the bridge wrote (``whatsapp_principals``), so an unmapped LID whose digits happen to equal the
phone number is a different account and never receives the copy.
"""

import json
from unittest.mock import patch

import pytest

import gateway.mirror as mirror_mod
from gateway.mirror import mirror_to_session
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

PHONE = "15551234567"
LID = "123456789012345"


@pytest.fixture()
def wired(tmp_path, monkeypatch):
    """The active profile's store and bridge session dir in a tmp home; no sessions.json unless a test writes one."""
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    mapping_dir = home / "platforms" / "whatsapp" / "session"
    mapping_dir.mkdir(parents=True)
    with patch.object(mirror_mod, "_SESSIONS_INDEX", tmp_path / "sessions" / "sessions.json"):
        yield storage_handle(home), mapping_dir


def _map(mapping_dir, phone, lid):
    """The bridge's pair: ``lid-mapping-<phone>.json`` names the LID, the ``_reverse`` file the phone."""
    (mapping_dir / f"lid-mapping-{phone}.json").write_text(json.dumps(lid), encoding="utf-8")
    (mapping_dir / f"lid-mapping-{lid}_reverse.json").write_text(json.dumps(phone), encoding="utf-8")


def _dm_session(db, session_id, chat_id):
    """A WhatsApp DM session stored as the gateway stores it: the incoming JID is the chat_id."""
    seed_session(db, session_id, "whatsapp", session_key=f"agent:main:whatsapp:dm:{session_id}",
                 chat_id=chat_id, chat_type="dm")


def test_send_to_phone_number_mirrors_into_the_lid_session(wired):
    db, mapping_dir = wired
    _map(mapping_dir, PHONE, LID)
    _dm_session(db, "sess-contact", f"{LID}@lid")

    assert mirror_to_session("whatsapp", f"{PHONE}@s.whatsapp.net", "hello", source_label="cli") is True

    rows = transcript_rows(db, "sess-contact")
    assert [row["role"] for row in rows] == ["assistant"]
    assert "hello" in rows[0]["content"]


def test_unmapped_lid_with_the_phone_digits_is_another_account(wired):
    db, _mapping_dir = wired
    _dm_session(db, "sess-stranger", f"{PHONE}@lid")

    assert mirror_to_session("whatsapp", f"{PHONE}@s.whatsapp.net", "hello", source_label="cli") is False
    assert transcript_rows(db, "sess-stranger") == []


def test_live_lid_row_beats_a_stale_sessions_json_phone_entry(wired, tmp_path):
    """Every spelling runs against state.db before the pre-migration index: an old phone-JID entry
    left in sessions.json must not outrank the contact's live LID session."""
    db, mapping_dir = wired
    _map(mapping_dir, PHONE, LID)
    _dm_session(db, "sess-live", f"{LID}@lid")
    seed_session(db, "sess-stale", "whatsapp")  # the entry's transcript still exists, so a wrong pick would show
    index = tmp_path / "sessions" / "sessions.json"
    index.parent.mkdir()
    index.write_text(json.dumps({"stale": {
        "session_id": "sess-stale", "updated_at": "2026-01-01T00:00:00",
        "origin": {"platform": "whatsapp", "chat_id": f"{PHONE}@s.whatsapp.net"}}}), encoding="utf-8")

    assert mirror_to_session("whatsapp", f"{PHONE}@s.whatsapp.net", "hello", source_label="cli") is True

    assert ["hello" in row["content"] for row in transcript_rows(db, "sess-live")] == [True]
    assert transcript_rows(db, "sess-stale") == []
