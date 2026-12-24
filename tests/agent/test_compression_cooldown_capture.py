"""Regression for #168523: a legacy SessionDB without the raw cooldown-row
reader must report "no authoritative view", not an authoritative empty row.

``_capture_authoritative_cooldown_under_lease`` returned ``(False, None)``
when the bound store's class lacked ``get_compression_failure_cooldown_row``
(hot-update version skew, or any store predating the reader).  The caller
(``agent/conversation_compression.py``) treats ``False`` as "durable read
failed" and aborts the attempt, so compression silently became a no-op for
the life of the process.  The function's own contract says a missing legacy
API must return ``None`` — unknown state, so the caller falls back to its
normal cooldown handling and still compresses when allowed.
"""

from agent.conversation_compression_store import _capture_authoritative_cooldown_under_lease
from agent.context_compressor import ContextCompressor


class LegacySessionDB:
    """Pre-cooldown store: the raw-row reader does not exist."""


class BrokenSessionDB:
    """The reader attribute exists but is not callable: a durable read failure."""

    get_compression_failure_cooldown_row = "not-callable"


def _bound_compressor(session_db) -> ContextCompressor:
    compressor = ContextCompressor(model="test/model", quiet_mode=True, config_context_length=100_000)
    compressor._session_db = session_db
    compressor._persistence = None
    compressor._session_id = "legacy-session"
    return compressor


def test_legacy_store_without_raw_row_reader_reports_no_authoritative_view():
    authoritative, durable_state = _capture_authoritative_cooldown_under_lease(
        _bound_compressor(LegacySessionDB()), {}
    )
    assert (authoritative, durable_state) == (None, None)


def test_present_but_not_callable_reader_is_a_durable_read_failure():
    authoritative, durable_state = _capture_authoritative_cooldown_under_lease(
        _bound_compressor(BrokenSessionDB()), {}
    )
    assert (authoritative, durable_state) == (False, None)
