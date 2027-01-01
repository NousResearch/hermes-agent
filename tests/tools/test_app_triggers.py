"""Hermes code makes sure that a trigger exists. The gateway saves every write, also the same one twice."""

import threading
from types import SimpleNamespace

import pytest

from gateway.session_context import scoped_session_key
from tools.connectors.app_triggers import TriggerError, ensure_trigger, list_triggers, remove_trigger
from tools.connectors.gateway import bridge, files
from tools.connectors.gateway.client import ConnectorClient

MAIL = "GMAIL_NEW_GMAIL_MESSAGE"
SCHEMA = {"connector": "triggers", "tool": "TRIGGERS_MANAGE", "requiresContext": ["chat"],
          "inputSchema": {"type": "object", "properties": {"action": {"type": "string"}}}}


class Gateway:
    """As the real one: it drops settings that equal the default, lists an account by the name it has for it, gives
    every write a trigger of its own, and deletes for any profile of the agent."""

    def __init__(self):
        self.triggers, self.chats, self.written, self.extra, self.status = [], [], 0, {}, 200
        self.lock = threading.Lock()

    def request(self, method, url, *, headers=None, json=None, timeout=None):
        if url.endswith("/schemas"):
            return self._answer({"schemas": {"TRIGGERS_MANAGE": SCHEMA}, "notFound": []})
        args, self.profile = dict(json["call"]["arguments"]), headers["x-hermes-profile"]
        with self.lock:
            self.chats.append(headers.get("x-hermes-chat-id"))
            data = getattr(self, args.pop("action"))(**args)
        if data is None:
            return self._answer({"code": "NOT_FOUND", "family": "product", "message": "No trigger."}, 404)
        return self._answer({"result": {"data": data}}, self.status)

    @staticmethod
    def _answer(body, status=200):
        return SimpleNamespace(status_code=status, headers={}, json=lambda: body)

    def _view(self, row):
        row = dict(row)
        return {**row, "agent": {"name": "Hermes", "is_you": row.pop("profile") == self.profile}}

    def read(self, id=None):
        if id is not None:
            return next((self._view(row) for row in self.triggers if row["id"] == id), None)
        others = {"id": "atrg_other", "type": MAIL, "app": "gmail", "account": "me@example.com", "settings": {},
                  "status": {"state": "on"}, "agent": {"name": "Laptop", "is_you": False}}
        return {"triggers": [*sorted(map(self._view, self.triggers), key=lambda row: not row["agent"]["is_you"]),
                             *(() if self.extra else (others,))], **self.extra}

    def write(self, type, what, settings, filter, account="work"):
        if account.lower() not in ("work", "me@example.com"):
            return {"saved": False, "error": f'No gmail account named "{account}".', "accounts": ["work"]}
        self.written += 1
        self.triggers.append({
            "id": f"atrg_{self.written}", "profile": self.profile, "version": 1, "type": type, "app": "gmail", "account": "me@example.com",
            "what": what, "settings": {k: v for k, v in settings.items() if (k, v) != ("labelIds", "INBOX")},
            "filter": filter, "status": {"state": "on", "delivery": {"kind": "webhook"}}})
        return self.triggers[-1]

    def delete(self, id):
        if self.read(id) is None:
            return None
        self.triggers = [row for row in self.triggers if row["id"] != id]
        return {"deleted": True, "id": id}


@pytest.fixture
def gateway(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(files, "_FILE_INPUTS", {})
    gateway = Gateway()
    monkeypatch.setattr(bridge, "connectors_available", lambda: True)
    monkeypatch.setattr(bridge, "_default_client_factory", lambda _call=None: ConnectorClient(
        transport=gateway, endpoint_resolver=lambda: "https://gw.test", sleep=lambda _s: None,
        header_provider=lambda _url: {"Authorization": "Bearer t"}))
    return gateway


def test_a_trigger_is_set_up_once_and_belongs_to_no_chat(gateway):
    with scoped_session_key("agent:main:telegram:dm:1"):
        first = ensure_trigger(MAIL, "Sort new mail", account="work", settings={"query": "in:inbox"})
    for account in ("ME@example.com", None):
        assert ensure_trigger(MAIL.lower(), " Sort new mail ", account=account, settings={"query": "in:inbox"}) == first
    assert gateway.written == 1
    # Another name for the account, or a setting that is the default: only the answer to a write shows it.
    for account, settings in (("work", {}), (None, {"labelIds": "INBOX", "userId": None})):
        assert ensure_trigger(MAIL, "Sort new mail", account=account, settings={"query": "in:inbox", **settings}) == first
    together = [threading.Thread(target=ensure_trigger, args=(MAIL, "Another wish")) for _ in range(5)]
    for thread in together:
        thread.start()
    for thread in together:
        thread.join()
    other = ensure_trigger(MAIL, "Sort new mail", filter={"field": "sender", "op": "contains", "value": "acme"})
    assert [trigger.what for trigger in list_triggers()] == ["Sort new mail", "Another wish", "Sort new mail"]
    assert list_triggers()[0] == first and list_triggers()[2] == other and set(gateway.chats) == {"none"}


def test_what_went_wrong_is_an_error_with_a_code(gateway):
    with pytest.raises(TriggerError) as refused:
        ensure_trigger(MAIL, "Sort new mail", account="nobody")
    assert (refused.value.code, refused.value.details["accounts"]) == ("NOT_SAVED", ["work"])
    ensure_trigger(MAIL, "Sort new mail")
    gateway.extra = {"more_triggers": 3}  # what does not fit may hold the one that is asked for
    with pytest.raises(TriggerError) as cut:
        ensure_trigger(MAIL, "Another wish")
    gateway.extra, gateway.status = {}, 502
    with pytest.raises(TriggerError) as unknown:
        list_triggers()
    assert (cut.value.code, unknown.value.code, gateway.written) == ("LIST_CUT", "OUTCOME_UNKNOWN", 1)


def test_a_profile_sees_and_removes_only_its_own(gateway, monkeypatch):
    own = ensure_trigger(MAIL, "Sort new mail")
    monkeypatch.setenv("HERMES_PROFILE", "work")
    other = ensure_trigger(MAIL, "Sort new mail")
    assert other.id != own.id and list_triggers() == (other,)
    with pytest.raises(TriggerError) as refused:
        remove_trigger(own.id)
    remove_trigger(other.id)
    remove_trigger(other.id)
    assert refused.value.code == "OTHER_PROFILE" and list_triggers() == ()
    monkeypatch.setenv("HERMES_PROFILE", "default")
    assert list_triggers() == (own,)
    gateway.status = 502
    with pytest.raises(TriggerError) as unknown:
        remove_trigger(own.id)
    assert unknown.value.code == "OUTCOME_UNKNOWN"
