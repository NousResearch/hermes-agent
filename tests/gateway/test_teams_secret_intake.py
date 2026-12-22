"""A Teams turn hands a Portal secret intake to its author through an Adaptive Card and a Teams dialog.

The card's dialog button carries only the dialog id and an opaque correlation id. ``task/fetch`` opens the
intent link (``surface=teams``) as a URL Task Module for the author (``aad_object_id``) only;
``task/submit`` accepts only ``status`` / ``intentId`` / ``storedVersion`` from Portal's page, so no secret
bytes cross Bot Framework. Canary checks: the link's token is in no card payload and no log line.
"""
import asyncio
import json
import logging
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tests.gateway.test_teams import TeamsAdapter, _make_config  # installs the SDK mock when it is absent
from tests.gateway._portal_intake_fake import FakePortal, trust_portal
from tests.waiting import wait_until

import gateway.run  # import-time probes run before the per-test home I/O guard
from gateway import session_portal_secret_intake as intake
from gateway.config import Platform
from plugins.platforms.teams import adapter_secret_intake as teams_intake
from plugins.platforms.teams.adapter_secret_intake import DIALOG_ID

AUTHOR, OTHER, CHAT = "aad-author", "aad-other", "19:conv@thread.v2"
VALUE = "sk-teams-CANARY-5a1e77"


class _Recorded:
    """Record-only stand-in for an Adaptive Card element (keeps every keyword it was built with)."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.body, self.actions = [], []

    def with_version(self, _v):
        return self

    def with_body(self, body):
        self.body = body
        return self

    def with_actions(self, actions):
        self.actions = actions
        return self

    def __repr__(self):
        return f"{type(self).__name__}({self.kwargs!r}, body={self.body!r}, actions={self.actions!r})"


@pytest.fixture(autouse=True)
def _cards(monkeypatch):
    import types
    cards = sys.modules.get("microsoft_teams.cards") or types.ModuleType("microsoft_teams.cards")
    monkeypatch.setitem(sys.modules, "microsoft_teams.cards", cards)
    for name in ("AdaptiveCard", "TextBlock", "SubmitAction", "OpenUrlAction"):
        monkeypatch.setattr(cards, name, type(name, (_Recorded,), {}), raising=False)


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)
    loop.close()


@pytest.fixture
def portal(monkeypatch):
    p = FakePortal()
    trust_portal(monkeypatch, p)
    yield p
    p.close()


def _adapter(**extra):
    adapter = TeamsAdapter(_make_config(client_id="bot-id", client_secret="secret", tenant_id="tenant", **extra))
    adapter._app = object()
    adapter._send_card = AsyncMock(return_value=SimpleNamespace(id="act-1"))
    return adapter


def _turn(loop, adapter):
    ctx = SimpleNamespace(source=SimpleNamespace(platform=Platform("teams"), user_id=AUTHOR), _status_adapter=adapter,
                          _status_chat_id=CHAT, _status_thread_metadata={}, session_key=f"teams:{CHAT}")
    return SimpleNamespace(_ctx=ctx, _approval_owner=None,
                           _schedule=lambda coro, _msg: asyncio.run_coroutine_threadsafe(coro, loop))


def _start(loop, adapter, payload, out, agent=None):
    agent = agent or SimpleNamespace(_interrupt_requested=False)

    def run():
        with intake.portal_secret_intake_scope(_turn(loop, adapter), agent):
            out.update(intake.deliver_portal_secret_intake(payload, env_name="OPENAI_API_KEY", purpose="Model access"))
    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    return worker


def _ctx(user, data, conversation=CHAT):
    nxt = AsyncMock(return_value="next-handler")
    activity = SimpleNamespace(from_=SimpleNamespace(aad_object_id=user, id=f"29:{user}"),
                               conversation=SimpleNamespace(id=conversation), value=SimpleNamespace(data=data))
    return SimpleNamespace(activity=activity, next=nxt)


def _run(loop, coro):
    return asyncio.run_coroutine_threadsafe(coro, loop).result(10)


def _card(adapter):
    wait_until(lambda: adapter._send_card.await_count, what="teams card")
    return adapter._send_card.call_args.args[1]


def test_author_opens_portals_dialog_and_only_metadata_comes_back(loop, portal, caplog):
    caplog.set_level(logging.DEBUG)
    adapter = _adapter()
    intent, payload = portal.mint(surface="teams")
    out = {}
    worker = _start(loop, adapter, payload, out)
    card = _card(adapter)
    (submit,) = card.actions
    data = submit.kwargs["data"]
    assert type(submit).__name__ == "SubmitAction"
    assert data["msteams"] == {"type": "task/fetch"} and data["dialog_id"] == DIALOG_ID
    correlation = data["hermes_secret_intake"]
    assert correlation not in (intent.token, intent.intent_id)
    assert intent.token not in repr(card) and "#intake=" not in repr(card) and "OPENAI_API_KEY" in repr(card)

    refused = _run(loop, adapter._on_secret_intake_open(_ctx(OTHER, data)))
    assert refused["task"]["type"] == "message" and intent.token not in json.dumps(refused)
    opened = _run(loop, adapter._on_secret_intake_open(_ctx(AUTHOR, data)))
    assert opened["task"]["type"] == "continue" and opened["task"]["value"]["url"] == payload["url"]
    assert "?surface=teams" in opened["task"]["value"]["url"]

    portal.store_out_of_band(intent, VALUE)  # Portal's page inside the dialog stored it
    # Someone else's (or another dialog's) submit goes on down the handler chain untouched.
    other = _ctx(OTHER, {"status": "stored"})
    assert _run(loop, adapter._on_secret_intake_submit(other)) == "next-handler"
    # Anything beyond the three metadata keys is refused unread: no secret bytes through Bot Framework.
    smuggled = _run(loop, adapter._on_secret_intake_submit(_ctx(AUTHOR, {"status": "stored", "value": VALUE})))
    assert smuggled["task"]["type"] == "message" and not out
    done = _run(loop, adapter._on_secret_intake_submit(_ctx(AUTHOR, {"status": "stored", "intentId": intent.intent_id})))
    worker.join(10)
    assert done["task"]["type"] == "message"
    assert out["status"] == "stored" and out["stored_version"] == intent.stored_version  # read back from Portal
    assert VALUE not in caplog.text and intent.token not in caplog.text and intent.token not in repr(out)
    # Replay: the dialog is consumed; a second submit is not ours any more.
    assert _run(loop, adapter._on_secret_intake_submit(_ctx(AUTHOR, {"status": "stored"}))) == "next-handler"


def test_submit_before_the_dialog_opened_or_with_a_bad_version_is_not_accepted(loop, portal):
    adapter = _adapter()
    intent, payload = portal.mint(surface="teams")
    out = {}
    worker = _start(loop, adapter, payload, out)
    data = _card(adapter).actions[0].kwargs["data"]
    assert _run(loop, adapter._on_secret_intake_submit(_ctx(AUTHOR, {"status": "stored"}))) == "next-handler"
    _run(loop, adapter._on_secret_intake_open(_ctx(AUTHOR, data)))
    bad = _run(loop, adapter._on_secret_intake_submit(_ctx(AUTHOR, {"status": "stored", "storedVersion": "7"})))
    assert bad["task"]["type"] == "message" and not out
    portal.store_out_of_band(intent, VALUE)
    _run(loop, adapter._on_secret_intake_submit(_ctx(AUTHOR, {"status": "stored", "storedVersion": 99})))
    worker.join(10)
    assert out["stored"] is True and out["stored_version"] == intent.stored_version != 99  # Portal's, not the dialog's


def test_a_forged_stored_claim_is_not_believed_until_portal_confirms_it(loop, portal, monkeypatch):
    monkeypatch.setattr(teams_intake, "_CONFIRM_DELAY_S", 0.01)
    adapter = _adapter()
    intent, payload = portal.mint(surface="teams")
    out = {}
    worker = _start(loop, adapter, payload, out)
    data = _card(adapter).actions[0].kwargs["data"]
    _run(loop, adapter._on_secret_intake_open(_ctx(AUTHOR, data)))
    forged = _run(loop, adapter._on_secret_intake_submit(_ctx(AUTHOR, {"status": "stored", "storedVersion": 42})))
    assert forged["task"]["type"] == "message" and "42" not in json.dumps(forged)
    assert not out and intent.status == "pending"  # the tool never heard "stored"
    assert adapter._secret_intake_dialogs()  # still pending: the real store may yet happen
    portal.store_out_of_band(intent, VALUE)
    worker.join(15)
    assert out["status"] == "stored" and out["stored_version"] == intent.stored_version != 42


def _settled_dialogs_gone(adapter):
    wait_until(lambda: not adapter._secret_intake_dialogs(), what="dialog registry cleared")


def test_stop_drops_the_dialog_so_task_fetch_never_serves_the_link_again(loop, portal):
    adapter = _adapter()
    intent, payload = portal.mint(surface="teams")
    out, agent = {}, SimpleNamespace(_interrupt_requested=False)
    worker = _start(loop, adapter, payload, out, agent=agent)
    data = _card(adapter).actions[0].kwargs["data"]
    agent._interrupt_requested = True  # /stop
    worker.join(10)
    assert out["status"] == "cancelled"
    _settled_dialogs_gone(adapter)
    answer = _run(loop, adapter._on_secret_intake_open(_ctx(AUTHOR, data)))
    assert answer["task"]["type"] == "message" and intent.token not in json.dumps(answer)
    assert "url" not in json.dumps(answer)


def test_a_store_portal_reports_drops_the_dialog_at_once(loop, portal, monkeypatch):
    monkeypatch.setattr(intake, "STATUS_POLL_S", 0.2)
    adapter = _adapter()
    intent, payload = portal.mint(surface="teams")
    out = {}
    worker = _start(loop, adapter, payload, out)
    data = _card(adapter).actions[0].kwargs["data"]
    portal.store_out_of_band(intent, VALUE)  # Portal's page stored it; no task/submit arrived
    worker.join(10)
    assert out["status"] == "stored"
    _settled_dialogs_gone(adapter)
    answer = _run(loop, adapter._on_secret_intake_open(_ctx(AUTHOR, data)))
    assert answer["task"]["type"] == "message" and intent.token not in json.dumps(answer)


def test_open_url_fallback_only_when_configured_and_only_in_a_personal_chat(loop, portal):
    for conversation_type, expect in (("personal", True), ("groupChat", False)):
        adapter = _adapter(secret_intake_open_url_fallback=True)
        adapter._conv_refs[CHAT] = SimpleNamespace(conversation=SimpleNamespace(conversation_type=conversation_type))
        _intent, payload = portal.mint(surface="teams")
        request = intake.IntakeRequest(link=intake.parse_portal_intake_url(payload["url"]), env_name="X")
        _run(loop, adapter.send_portal_secret_intake(CHAT, request, user_id=AUTHOR, finish=lambda o: True, timeout_s=5))
        names = [type(a).__name__ for a in adapter._send_card.call_args.args[1].actions]
        assert ("OpenUrlAction" in names) is expect
    adapter = _adapter()  # not configured: never, even in a personal chat
    adapter._conv_refs[CHAT] = SimpleNamespace(conversation=SimpleNamespace(conversation_type="personal"))
    _run(loop, adapter.send_portal_secret_intake(CHAT, request, user_id=AUTHOR, finish=lambda o: True, timeout_s=5))
    assert [type(a).__name__ for a in adapter._send_card.call_args.args[1].actions] == ["SubmitAction"]


def test_expired_dialog_is_refused(loop, portal):
    adapter = _adapter()
    _intent, payload = portal.mint(surface="teams")
    request = intake.IntakeRequest(link=intake.parse_portal_intake_url(payload["url"]), env_name="X")
    _run(loop, adapter.send_portal_secret_intake(CHAT, request, user_id=AUTHOR, finish=lambda o: True, timeout_s=0))
    data = adapter._send_card.call_args.args[1].actions[0].kwargs["data"]
    answer = _run(loop, adapter._on_secret_intake_open(_ctx(AUTHOR, data)))
    assert answer["task"]["type"] == "message" and "url" not in json.dumps(answer)


def test_handlers_register_on_the_dialog_routes():
    calls = []
    app = SimpleNamespace(on_dialog_open=lambda *a: calls.append(("open", a[0])),
                          on_dialog_submit=lambda *a: calls.append(("submit", len(a))))
    _adapter()._register_secret_intake_handlers(app)
    assert calls == [("open", DIALOG_ID), ("submit", 1)]
    _adapter()._register_secret_intake_handlers(SimpleNamespace())  # an SDK without dialogs: nothing, no error


_REAL_SDK_PROBE = r"""
import json, sys
try:
    from microsoft_teams.api.activities.invoke.task import TaskFetchInvokeActivity, TaskSubmitInvokeActivity
    from microsoft_teams.apps.routing.activity_handlers import ActivityHandlerMixin
    from microsoft_teams.apps.routing.router import ActivityRouter
except ImportError:
    print(json.dumps({"skip": True})); sys.exit(0)
from plugins.platforms.teams.adapter_secret_intake import DIALOG_ID, TeamsSecretIntakeMixin

class Host(ActivityHandlerMixin):
    def __init__(self):
        self._router = ActivityRouter()
    @property
    def router(self):
        return self._router

host = Host()
TeamsSecretIntakeMixin()._register_secret_intake_handlers(host)
base = {"type": "invoke", "id": "1", "channelId": "msteams", "from": {"id": "29:u", "aadObjectId": "a"},
        "recipient": {"id": "28:bot"}, "conversation": {"id": "c"}, "serviceUrl": "https://smba.trafficmanager.net/amer/"}
fetch = TaskFetchInvokeActivity.model_validate({**base, "name": "task/fetch", "value": {"data": {
    "msteams": {"type": "task/fetch"}, "dialog_id": DIALOG_ID, "hermes_secret_intake": "x"}}})
other = TaskFetchInvokeActivity.model_validate({**base, "name": "task/fetch", "value": {"data": {"dialog_id": "theirs"}}})
submit = TaskSubmitInvokeActivity.model_validate({**base, "name": "task/submit", "value": {"data": {"status": "stored"}}})
print(json.dumps({"fetch": len(host.router.select_handlers(fetch)), "other": len(host.router.select_handlers(other)),
                  "submit": len(host.router.select_handlers(submit))}))
"""


def test_real_sdk_routes_the_cards_task_fetch_and_portals_submit_to_our_handlers():
    # A fresh interpreter: this file's process has the conftest SDK mock installed.
    import os
    import subprocess
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run([sys.executable, "-c", _REAL_SDK_PROBE], cwd=root, capture_output=True, text=True, timeout=120, check=False,
                          env={**os.environ, "PYTHONPATH": str(root)})
    assert proc.returncode == 0, proc.stderr[-2000:]
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    if result.get("skip"):
        pytest.skip("microsoft-teams-apps is not installed")
    assert result == {"fetch": 1, "other": 0, "submit": 1}


def test_open_from_different_conversation_is_refused(loop, portal):
    intent, payload = portal.mint(surface="teams")
    adapter, out, agent = _adapter(), {}, SimpleNamespace(_interrupt_requested=False)
    worker = _start(loop, adapter, payload, out, agent)
    try:
        card = _card(adapter)
        data = card.actions[0].kwargs["data"]
        resp = _run(loop, adapter._on_secret_intake_open(_ctx(AUTHOR, data, conversation="19:other-chat@thread")))
        assert resp["task"]["type"] == "message"
        assert intent.token not in json.dumps(resp)
    finally:
        agent._interrupt_requested = True
        worker.join(5)
