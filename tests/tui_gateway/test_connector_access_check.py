"""The Connections page's access check and draft starter over the real RPC dispatch
(``connectors.check`` / ``connectors.checks`` / ``connectors.draft``).

- nothing is read without consent, and only a tool that reads ONE item by id can run a check
- a check is a success only when the requested item came back (by the tool's id field, with content)
  as the chosen account; the response never reaches the reply, the stored record or the log
- an unnamed account is read only as the app's one signed-in account, and any named answer is refused
- proof belongs to the account's connection id: a replacement account with the same alias, or another
  unnamed account, never inherits it; concurrent checks never drop each other's rows
- a draft reads the same item as the same account, calls no write tool and is never stored; a failed
  read drafts nothing and never falls back to another account
"""

from __future__ import annotations

import json
import logging
import threading
from types import SimpleNamespace

import pytest

from hermes_constants import get_hermes_home
from tools import calls as tool_calls
from tools.connectors import reads
from tools.connectors.data_use import record_data_use
from tools.connectors.access_check import CHECK_TTL_SECONDS
from tui_gateway import server

SECRET = "quarterly numbers nobody may log"
READ = "GMAIL_FETCH_MESSAGE_BY_MESSAGE_ID"


class _Transport:
    """Collects the frame a long handler writes back instead of returning."""

    def __init__(self):
        self.frames = []
        self.arrived = threading.Event()

    def write(self, obj):
        self.frames.append(obj)
        self.arrived.set()
        return True

    def close(self):
        pass


def _rpc(method, **params):
    transport = _Transport()
    reply = server.dispatch({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}, transport)
    if reply is not None:
        return reply
    assert transport.arrived.wait(5), "no reply"
    return next(frame for frame in transport.frames if frame.get("id") == 1)


def _account(connection_id, alias, status="active"):
    return {"connectionId": connection_id, "connector": "gmail", "status": status, "alias": alias,
            "label": alias or "Gmail", "active": True, "createdAt": "", "updatedAt": ""}


def _message(message_id="m1", **extra):
    """The vendor envelope a single-message fetch answers with."""
    return {"successful": True, "data": {"messageId": message_id, "threadId": "t1", "messageText": SECRET, **extra}}


@pytest.fixture
def gmail(monkeypatch):
    """A signed-in profile with two gmail accounts, work (c-work) and home (c-home)."""
    state = SimpleNamespace(
        dispatched=[],
        reply={"response": _message(), "account": "work"},
        accounts=[_account("c-work", "work"), _account("c-home", "home")],
        drafted=[],
        data_use=[],
    )
    tools = [SimpleNamespace(slug=READ, facet="read"), SimpleNamespace(slug="GMAIL_SEND_EMAIL", facet="write"),
             SimpleNamespace(slug="GMAIL_LIST_MESSAGES", facet="read")]
    client = SimpleNamespace(list_accounts=lambda: state.accounts)
    monkeypatch.setattr("tools.connectors.connectors_available", lambda: True)
    monkeypatch.setattr(reads.gateway_config, "connectors_available", lambda: True)
    monkeypatch.setattr(reads.gateway_config, "guest_identity_pending", lambda: False)
    monkeypatch.setattr(reads.portal_client, "PortalConnectorClient", lambda: client)
    monkeypatch.setattr(reads.tools_cache, "read_tools", lambda slug, client: SimpleNamespace(tools=tools))

    def handle(name, args, **_ids):
        state.dispatched.append((name, args))
        reply = dict(state.reply(args) if callable(state.reply) else state.reply)
        # What connector dispatch does with the gateway's dataUse before the result reaches anyone.
        record_data_use(reply.pop("data_use", ()))
        return json.dumps(reply)

    def call_llm(**kwargs):
        state.drafted.append(kwargs["messages"][-1]["content"])
        state.data_use.append(kwargs.get("data_use"))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Thanks, see you Friday."))])

    monkeypatch.setattr(tool_calls, "handle_function_call", handle)
    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)
    return state


def _check(method="connectors.check", **params):
    return _rpc(method, **{"slug": "gmail", "tool": READ, "connection_id": "c-work", "item": "m1",
                           "consent": True, **params})


def test_check_proves_one_item_as_one_account_and_keeps_only_its_status(gmail, caplog):
    caplog.set_level(logging.DEBUG)
    assert _check(consent=False)["error"]["code"] == 4000
    assert _check(item="")["error"]["code"] == 4000
    assert _check(tool="GMAIL_SEND_EMAIL")["result"]["status"] == "refused"
    # A list tool can answer "nothing" and look like a working read: never a check.
    assert _check(tool="GMAIL_LIST_MESSAGES")["result"]["status"] == "refused"
    assert gmail.dispatched == []

    ok = _check()["result"]
    assert gmail.dispatched == [("connectors__gmail__FETCH_MESSAGE_BY_MESSAGE_ID",
                                 {"message_id": "m1", "connector_alias": "work"})]
    assert ok["status"] == "ok" and ok["account"] == "work" and ok["answered_by"] == "work"
    assert ok["record"]["expires_at"] == ok["record"]["last_success_at"] + CHECK_TTL_SECONDS
    stored = (get_hermes_home() / "connectors" / "access_checks.json").read_text()
    assert SECRET not in json.dumps(ok) + stored + caplog.text and "m1" not in stored

    gmail.reply = {"response": {"messages": []}, "account": "work"}
    assert _check()["result"]["status"] == "empty"
    gmail.reply = {"response": _message()}
    assert _check()["result"]["status"] == "unconfirmed"
    gmail.reply = {"response": _message(), "account": "home"}
    wrong = _check()["result"]
    assert wrong["status"] == "wrong_account" and wrong["answered_by"] == "home"
    # None of those moved the last success.
    assert wrong["record"]["last_success_at"] == ok["record"]["last_success_at"]

    listed = _rpc("connectors.checks", slug="gmail")["result"]
    assert listed["item_tools"] == [{"tool": READ, "argument": "message_id"}]
    assert [(r["connection_id"], r["account"], r["last_status"]) for r in listed["records"]] == [
        ("c-work", "work", "wrong_account")]


def test_proof_belongs_to_the_connection_not_the_alias(gmail):
    assert _check()["result"]["status"] == "ok"
    # The account is removed and a new one takes the same name: the old id reads nothing, the new has no proof.
    gmail.accounts = [_account("c-new", "work"), _account("c-home", "home")]
    assert _check()["result"]["status"] == "not_signed_in"
    records = {r["connection_id"]: r for r in _rpc("connectors.checks", slug="gmail")["result"]["records"]}
    assert "c-new" not in records and records["c-work"]["last_status"] == "not_signed_in"
    # Two unnamed accounts: nothing says which one would answer, so neither is read (and no row is shared).
    gmail.dispatched.clear()
    gmail.accounts = [_account("c-a", None), _account("c-b", None)]
    gmail.reply = {"response": _message()}
    assert _check(connection_id="c-a")["result"]["status"] == "ambiguous_account"
    assert gmail.dispatched == []
    records = {r["connection_id"]: r for r in _rpc("connectors.checks", slug="gmail")["result"]["records"]}
    assert records["c-a"]["last_success_at"] is None and "c-b" not in records


def test_concurrent_checks_keep_every_account_row(gmail):
    gmail.reply = lambda args: {"response": _message(), "account": args["connector_alias"]}
    gmail.accounts = [_account(f"c-{n}", f"a{n}") for n in range(8)]
    threads = [threading.Thread(target=_check, kwargs={"connection_id": f"c-{n}"}) for n in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records = _rpc("connectors.checks", slug="gmail")["result"]["records"]
    assert sorted((r["connection_id"], r["last_status"]) for r in records) == [(f"c-{n}", "ok") for n in range(8)]


def test_draft_reads_as_the_picked_account_sends_nothing_and_never_switches(gmail):
    drafted = _check("connectors.draft", connection_id="c-home")["result"]
    # home was asked for; work answered: no draft, and no retry as anyone else.
    assert drafted["check"]["status"] == "wrong_account" and drafted["draft"] is None
    assert gmail.drafted == [] and [args["connector_alias"] for _, args in gmail.dispatched] == ["home"]

    gmail.reply = {"response": _message(), "account": "home"}
    drafted = _check("connectors.draft", connection_id="c-home")["result"]
    assert drafted["check"]["status"] == "ok" and drafted["check"]["account"] == "home"
    assert drafted["draft"] == "Thanks, see you Friday." and SECRET in gmail.drafted[0]
    assert all(name.endswith("FETCH_MESSAGE_BY_MESSAGE_ID") for name, _ in gmail.dispatched)
    stored = (get_hermes_home() / "connectors" / "access_checks.json").read_text()
    assert "see you Friday" not in stored and SECRET not in stored


def test_an_app_with_no_single_item_tool_is_refused_before_any_call(gmail):
    assert _rpc("connectors.checks", slug="dropbox")["result"] == {"item_tools": [], "records": []}
    refused = _rpc("connectors.check", slug="dropbox", tool="DROPBOX_UPLOAD_FILE", connection_id="c-work",
                   item="x", consent=True)["result"]
    assert refused["status"] == "refused" and refused["record"]["last_success_at"] is None
    assert gmail.dispatched == []


@pytest.mark.parametrize("response", [
    {"successful": True, "data": {}},                                # an empty envelope
    {"successful": True, "data": {"messageId": "m1"}},               # the id alone, no content
    {"successful": False, "data": {"messageId": "m1", "messageText": SECRET}, "error": "not found"},
    {"successful": True, "data": {"message": "Message not found", "messageId": None}},
    {"messages": [{"messageId": "m1", "messageText": SECRET}]},      # a list, not the one item
])
def test_metadata_or_a_list_is_not_the_item(gmail, response):
    gmail.reply = {"response": response, "account": "work"}
    assert _check()["result"]["status"] == "empty"
    drafted = _check("connectors.draft")["result"]
    assert drafted["check"]["status"] == "empty" and drafted["draft"] is None and gmail.drafted == []


@pytest.mark.parametrize(("response", "status"), [
    ({"id": "m1", "error": "not found"}, "empty"),
    ({"thread": {"id": "m1", "name": SECRET}}, "empty"),
    ({"id": "other", "thread": {"id": "m1", "name": SECRET}}, "wrong_item"),
    ({"id": "other", "message": {"id": "m1", "messageText": SECRET}}, "wrong_item"),
    ({"messageId": "other", "id": "m1", "messageText": SECRET}, "wrong_item"),
])
def test_unverified_message_never_counts_or_reaches_the_model(gmail, response, status):
    gmail.reply = {"response": response, "account": "work"}
    checked = _check()["result"]
    assert checked["status"] == status and checked["record"]["last_success_at"] is None
    drafted = _check("connectors.draft")["result"]
    assert drafted["check"]["status"] == status and drafted["draft"] is None and not gmail.drafted


def test_another_item_is_not_the_item(gmail):
    assert _check()["result"]["status"] == "ok"
    for response in ({"id": "other", "messageText": SECRET}, _message("other"),
                     {"successful": True, "data": json.dumps({"messageId": "other", "messageText": SECRET})}):
        gmail.reply = {"response": response, "account": "work"}
        wrong = _check()["result"]
        assert wrong["status"] == "wrong_item" and SECRET not in json.dumps(wrong)
    drafted = _check("connectors.draft")["result"]
    assert drafted["check"]["status"] == "wrong_item" and drafted["draft"] is None and gmail.drafted == []
    # The success before stays the last one; a wrapped, JSON-text answer for the right id is the item.
    gmail.reply = {"response": {"successful": True, "data": json.dumps({"message": {"messageId": "m1", "messageText": "x"}})},
                   "account": "work"}
    assert _check()["result"]["status"] == "ok"


def test_an_unnamed_account_is_read_only_as_the_apps_one_account(gmail):
    # The app's only signed-in account may be unnamed: no selector is sent and an unnamed answer is it.
    gmail.accounts = [_account("c-only", None), _account("c-gone", "work", status="expired")]
    gmail.reply = {"response": _message()}
    assert _check(connection_id="c-only")["result"]["status"] == "ok"
    assert gmail.dispatched == [("connectors__gmail__FETCH_MESSAGE_BY_MESSAGE_ID", {"message_id": "m1"})]
    # An answer under any name is another account's: refused, and no draft is written from it.
    gmail.reply = {"response": _message(), "account": "work"}
    drafted = _check("connectors.draft", connection_id="c-only")["result"]
    assert drafted["check"]["status"] == "wrong_account" and drafted["check"]["answered_by"] == "work"
    assert drafted["draft"] is None and gmail.drafted == []
    # Beside a named account, the unnamed one is refused before anything is sent.
    gmail.dispatched.clear()
    gmail.accounts = [_account("c-only", None), _account("c-work", "work")]
    assert _check(connection_id="c-only")["result"]["status"] == "ambiguous_account"
    assert _check("connectors.draft", connection_id="c-only")["result"]["draft"] is None
    assert gmail.dispatched == [] and gmail.drafted == []


def test_an_account_signing_in_during_an_unnamed_read_voids_it(gmail):
    gmail.accounts = [_account("c-only", None)]

    def answer(args):
        gmail.accounts = [_account("c-only", None), _account("c-new", None)]
        return {"response": _message()}

    gmail.reply = answer
    drafted = _check("connectors.draft", connection_id="c-only")["result"]
    assert drafted["check"]["status"] == "ambiguous_account" and drafted["draft"] is None and gmail.drafted == []


@pytest.mark.parametrize(("app", "tool", "item", "answer", "status"), [
    ("linear", "LINEAR_GET_LINEAR_ISSUE", "ENG-12", {"issue": {"id": "uuid-1", "identifier": "eng-12", "title": "t"}}, "ok"),
    ("linear", "LINEAR_GET_LINEAR_ISSUE", "ENG-12", {"issue": None, "message": "Issue not found"}, "empty"),
    ("linear", "LINEAR_GET_LINEAR_ISSUE", "ENG-12", {"issue": {"id": "uuid-2", "identifier": "ENG-13", "title": "t"}}, "wrong_item"),
    ("notion", "NOTION_RETRIEVE_PAGE", "59833787-2cf9-4fdf-8782-e53db20768a5",
     {"object": "page", "id": "598337872cf94fdf8782e53db20768a5", "properties": {"title": "t"}}, "ok"),
    ("notion", "NOTION_RETRIEVE_PAGE", "59833787-2cf9-4fdf-8782-e53db20768a5",
     {"object": "page", "id": "00000000000000000000000000000000", "properties": {"title": "t"}}, "wrong_item"),
])
def test_each_tool_finds_its_item_by_its_own_id_field(gmail, monkeypatch, app, tool, item, answer, status):
    gmail.accounts = [{**_account("c-x", "work"), "connector": app}]
    gmail.reply = {"response": {"successful": True, "data": answer}, "account": "work"}
    monkeypatch.setattr(reads.tools_cache, "read_tools",
                        lambda slug, client: SimpleNamespace(tools=[SimpleNamespace(slug=tool, facet="read")]))
    assert _rpc("connectors.check", slug=app, tool=tool, connection_id="c-x", item=item,
                consent=True)["result"]["status"] == status


def test_a_draft_keeps_the_connectors_data_use_limits(gmail):
    gmail.reply = {"response": _message(), "account": "home", "data_use": ["zero_retention", "no_training"]}
    drafted = _check("connectors.draft", connection_id="c-home")["result"]
    assert drafted["draft"] and gmail.data_use == [frozenset({"zero_retention", "no_training"})]
