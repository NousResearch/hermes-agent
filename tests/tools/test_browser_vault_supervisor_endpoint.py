"""The vault's on-demand supervisor attach only dials an endpoint this host can use as CDP.

``browser_vault`` fill attaches a CDP supervisor to the task's session endpoint when none is running.
A backend that publishes its OWN non-CDP scheme (``pipe://<name>``, an out-of-host executor's handle)
has no CDP socket behind it: the fill is refused the same way as with no endpoint at all, without a
doomed connect attempt.
"""

from __future__ import annotations

import pytest

from browser import session as bs
from browser import session_cdp as bs_cdp
from tools import browser_vault_tool


@pytest.fixture(autouse=True)
def _no_live_supervisor(monkeypatch):
    started: list = []

    class _Registry:
        def get(self, task_id):
            return None

        def get_or_start(self, **kw):
            started.append(kw)
            return object()

    monkeypatch.setattr("browser.supervisor.SUPERVISOR_REGISTRY", _Registry())
    return started


@pytest.mark.parametrize("cdp_url", ["pipe://t", "custom://acme-1", ""])
def test_no_supervisor_is_attached_for_an_endpoint_this_host_cannot_dial(monkeypatch, _no_live_supervisor, cdp_url):
    monkeypatch.setattr(bs, "session_for_task", lambda task_id: {"cdp_url": cdp_url} if cdp_url else {})

    assert browser_vault_tool._ensure_supervisor("t") is None
    assert _no_live_supervisor == []


def test_a_sessions_real_endpoint_is_attached_as_before(monkeypatch, _no_live_supervisor):
    monkeypatch.setattr(bs, "session_for_task", lambda task_id: {"cdp_url": "http://127.0.0.1:9224/t"})
    monkeypatch.setattr(bs_cdp, "resolve_cdp_override", lambda url: "ws://127.0.0.1:9224/t/devtools/browser/z")
    monkeypatch.setattr(bs_cdp, "get_dialog_policy_config", lambda: ("dismiss", 1.0))

    assert browser_vault_tool._ensure_supervisor("t") is not None
    assert [kw["cdp_url"] for kw in _no_live_supervisor] == ["ws://127.0.0.1:9224/t/devtools/browser/z"]
