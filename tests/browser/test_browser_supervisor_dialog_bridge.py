"""The dialog bridge replaces a page's alert/confirm/prompt, so it may only reach pages on the backend
that answers native dialogs itself (#181139). No real Chrome: ``_cdp`` records what would be sent."""

from __future__ import annotations

import asyncio

import pytest

from browser.supervisor import CDPSupervisor


@pytest.mark.parametrize(("cdp_url", "bridged"), [
    ("ws://127.0.0.1:9222/devtools/browser/x", False),
    ("wss://cdp.example/?target=connect.browserbase.com", False),
    ("wss://connect.usw2.browserbase.com?signingKey=x", True),
])
def test_only_browserbase_pages_get_their_dialogs_replaced(monkeypatch, cdp_url, bridged):
    supervisor = CDPSupervisor(task_id="t", cdp_url=cdp_url)
    sent: list[str] = []

    async def record(method, params=None, **_kw):
        sent.append(method)
        return {}

    monkeypatch.setattr(supervisor, "_cdp", record)
    asyncio.run(supervisor._install_dialog_bridge("S"))
    assert ("Page.addScriptToEvaluateOnNewDocument" in sent) is bridged
    assert ("Fetch.enable" in sent) is bridged
