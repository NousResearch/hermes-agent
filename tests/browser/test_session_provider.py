"""A session record carries the NAME of the backend that served it, and ``session_provider()`` reads it
back without resolving, creating or dialling anything.

A caller (a plugin serving one provider's sessions from another host, say) needs to know *which
backend* owns a route before it can choose a transport. The record's own ``provider`` is that fact;
URL text is not (a provider's session publishes a real CDP endpoint too).
"""

from __future__ import annotations

import pytest

from browser import session as bs
from browser import session_cdp as bs_cdp


@pytest.fixture(autouse=True)
def _isolated_sessions(monkeypatch):
    """Every test here starts with no live session and no live endpoint publish."""
    monkeypatch.setattr(bs, "_active_sessions", {})
    monkeypatch.setattr(bs_cdp, "set_live_cdp_override", lambda url: None)


class _Provider:
    """A cloud provider that names itself, with a session record of its own."""

    name = "acme"

    def create_session(self, key: str) -> dict:
        return {"session_name": "acme_1", "bb_session_id": key, "cdp_url": f"ws://127.0.0.1:9222/{key}",
                "features": {"acme": True}}


def test_the_provider_name_lands_on_the_record_and_is_readable():
    record = bs._create_cloud_session_or_fallback("k-1", _Provider())

    assert record["provider"] == "acme"
    bs._active_sessions["k-1"] = record
    assert bs.session_provider("k-1") == "acme"
    assert bs.session_provider() == ""  # no session under the default key


def test_a_provider_record_keeps_the_name_it_published():
    """A provider that already marks its own record is not rewritten (``setdefault``)."""
    class _Named(_Provider):
        name = "acme"

        def create_session(self, key: str) -> dict:
            return {**super().create_session(key), "provider": "acme-executor"}

    assert bs._create_cloud_session_or_fallback("k-2", _Named())["provider"] == "acme-executor"


def test_a_provider_that_does_not_name_itself_records_nothing():
    """The record then says nothing — never a made-up name."""
    class _Anonymous:
        def create_session(self, key: str) -> dict:
            return {"session_name": "anon_1", "bb_session_id": key, "cdp_url": f"ws://127.0.0.1:9222/{key}",
                    "features": {}}

    record = bs._create_cloud_session_or_fallback("k-3", _Anonymous())

    assert record["provider"] == ""
    bs._active_sessions["k-3"] = record
    assert bs.session_provider("k-3") == ""


def test_a_local_record_is_local_and_a_hand_made_one_says_nothing():
    bs._active_sessions["k-local"] = {"session_name": "h_1", "cdp_url": "ws://127.0.0.1:1/x",
                                      "features": {"local": True}}
    bs._active_sessions["k-foreign"] = {"session_name": "x_1", "cdp_url": "http://127.0.0.1:9224/s"}

    assert bs.session_provider("k-local") == "local"
    assert bs.session_provider("k-foreign") == ""  # a record with no provider is not assumed local
    assert bs.session_provider("never-resolved") == ""
    assert bs.session_provider(None) == ""


def test_a_cdp_override_session_records_cdp_and_a_local_session_records_local():
    bs._active_sessions["k-cdp"] = bs._session_record("cdp", "ws://127.0.0.1:1/devtools/browser/x",
                                                      {"cdp_override": True}, provider="cdp")
    bs._active_sessions["k-h"] = bs._session_record("h", "ws://127.0.0.1:1/devtools/browser/x",
                                                    {"local": True})

    assert bs.session_provider("k-cdp") == "cdp"
    assert bs.session_provider("k-h") == "local"


def test_reading_the_provider_never_creates_or_resolves_a_session(monkeypatch):
    """A reader: no session is built for a key with none, and no endpoint is dialled."""
    calls = []
    monkeypatch.setattr(bs, "get_session_info", lambda *a, **k: calls.append("created") or {})
    monkeypatch.setattr(bs_cdp, "resolve_cdp_override", lambda url: calls.append("resolved") or url)

    assert bs.session_provider("nothing-here") == ""
    assert calls == []
    assert bs._active_sessions == {}
