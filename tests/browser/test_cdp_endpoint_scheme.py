"""An endpoint THIS host cannot dial as CDP is skipped, not probed.

A browser provider normally publishes a real CDP endpoint. A backend that serves its browser from
somewhere else may publish a value of its own scheme instead (``unix://<path>``, ``pipe://<name>``,
an out-of-host executor's handle, …). No CDP socket hangs off such a value, so a ``/json/version``
discovery request can only fail — today with a WARNING on every call that resolves that session — and
a supervisor attach can only time out. ``is_cdp_endpoint`` is the one rule the resolve/attach paths
ask.
"""

from __future__ import annotations

import pytest

from browser import session as bs
from browser import session_cdp as bs_cdp


# ── is_cdp_endpoint ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", ["custom://acme-1", "unix:///tmp/cdp.sock", "pipe://hermes",
                                   "executor://session-7", "cdp+unix:///run/browser.sock"])
def test_a_backends_own_scheme_is_not_a_cdp_endpoint(value):
    assert bs_cdp.is_cdp_endpoint(value) is False


@pytest.mark.parametrize("value", ["ws://127.0.0.1:9222/devtools/browser/x", "wss://gw.example/cdp/1",
                                   "http://127.0.0.1:9222", "https://gw.example/cdp", "127.0.0.1:9222",
                                   "  WS://127.0.0.1:9222/devtools/browser/x  "])
def test_real_endpoints_stay_cdp(value):
    assert bs_cdp.is_cdp_endpoint(value) is True


@pytest.mark.parametrize("value", ["", "   ", None])
def test_an_empty_value_is_nothing(value):
    assert bs_cdp.is_cdp_endpoint(value) is False


# ── resolve_cdp_override ────────────────────────────────────────────────────────────────────────────


def test_no_discovery_request_is_made_for_a_foreign_scheme(monkeypatch):
    """The value comes back untouched and nothing is dialled (no request, no warning)."""
    attempts: list = []

    def _get(url, **kw):
        attempts.append(url)
        raise AssertionError(f"a discovery request went out for a non-CDP endpoint: {url}")

    monkeypatch.setattr("requests.get", _get)

    assert bs_cdp.resolve_cdp_override("custom://acme-1") == "custom://acme-1"
    assert bs_cdp.resolve_cdp_override("pipe://hermes") == "pipe://hermes"
    assert attempts == []


def test_a_real_endpoint_still_resolves_through_discovery(monkeypatch):
    """The rule is a skip, not a change of behaviour for endpoints that ARE CDP."""
    seen: list = []

    class _Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/browser/abc"}

    def _get(url, **kw):
        seen.append(url)
        return _Response()

    monkeypatch.setattr("requests.get", _get)

    assert bs_cdp.resolve_cdp_override("http://127.0.0.1:9222") == "ws://127.0.0.1:9222/devtools/browser/abc"
    assert seen == ["http://127.0.0.1:9222/json/version"]
    # A full websocket endpoint needs no discovery at all.
    assert bs_cdp.resolve_cdp_override("ws://127.0.0.1:9222/devtools/browser/abc") == \
        "ws://127.0.0.1:9222/devtools/browser/abc"
    assert len(seen) == 1


# ── ensure_cdp_supervisor ───────────────────────────────────────────────────────────────────────────


def _no_attach_registry(started: list):
    class _Registry:
        def get_or_start(self, **kw):
            started.append(kw)

        def get(self, task_id):
            return None

        def stop(self, task_id):
            pass

    return _Registry()


@pytest.mark.parametrize("cdp_url", ["pipe://t", "unix:///tmp/cdp.sock", "custom://acme-1"])
def test_no_supervisor_is_started_for_a_foreign_scheme(monkeypatch, cdp_url):
    started: list = []
    monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY", _no_attach_registry(started))
    monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "")
    monkeypatch.setattr(bs, "_active_sessions", {"t": {"session_name": "x_1", "cdp_url": cdp_url}})

    bs_cdp.ensure_cdp_supervisor("t")

    assert started == []


def test_a_sessions_real_endpoint_still_gets_its_supervisor(monkeypatch):
    started: list = []
    monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY", _no_attach_registry(started))
    monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "")
    monkeypatch.setattr(bs_cdp, "get_dialog_policy_config", lambda: ("dismiss", 1.0))
    monkeypatch.setattr(bs, "_active_sessions",
                        {"t": {"session_name": "x_1", "cdp_url": "ws://127.0.0.1:9222/devtools/browser/x"}})

    bs_cdp.ensure_cdp_supervisor("t")

    assert [(kw["task_id"], kw["cdp_url"]) for kw in started] == \
        [("t", "ws://127.0.0.1:9222/devtools/browser/x")]


def test_the_configured_override_still_wins_over_the_session(monkeypatch):
    started: list = []
    monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY", _no_attach_registry(started))
    monkeypatch.setattr(bs_cdp, "get_cdp_override", lambda: "ws://127.0.0.1:9333/devtools/browser/operator")
    monkeypatch.setattr(bs_cdp, "get_dialog_policy_config", lambda: ("dismiss", 1.0))
    monkeypatch.setattr(bs, "_active_sessions",
                        {"t": {"session_name": "x_1", "cdp_url": "pipe://t"}})

    bs_cdp.ensure_cdp_supervisor("t")

    assert [kw["cdp_url"] for kw in started] == ["ws://127.0.0.1:9333/devtools/browser/operator"]
