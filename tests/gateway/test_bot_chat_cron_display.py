"""#173689: a cron report in Bot Chat reaches clients without its model-facing wrapper."""

import hashlib
import json
import sqlite3
import threading
import uuid

import pytest

from cron.scheduler_delivery import bot_chat_message
from gateway.platforms.api_server import APIServerAdapter
from hermes_cli.web_routers.sessions import _project_for_display
from session_rules.display_kinds import notice_presentation

BODY = "First line\n\nSecond line"
ROW = {"role": "user", "content": bot_chat_message({"name": 'Daily "news"'}, BODY),
       "display_kind": "internal_notification", "display_metadata": notice_presentation()}


def test_cron_report_is_shown_without_its_wrapper_on_every_read_path():
    from tui_gateway.server import _history_to_messages

    api = APIServerAdapter._message_response(ROW)
    assert (api["role"], api["content"]) == ("assistant", BODY)
    [rest] = _project_for_display([ROW])
    [resumed] = _history_to_messages([ROW])
    assert (rest["display_content"], resumed["text"]) == (BODY, BODY)
    assert rest["content"] == ROW["content"]  # inspection and export keep the stored row
    for shown in (rest, resumed):
        assert shown["role"] == "user"  # addressing is unchanged; the declaration makes it a notice
        assert shown["display_metadata"] == {"presentation": "notice", "display_text": 'Cronjob "Daily "news"" output'}


def test_a_person_quoting_the_wrapper_keeps_their_message():
    for quoted in ({"role": "user", "content": ROW["content"]},
                   {**ROW, "display_metadata": {"presentation": "user"}}):
        api = APIServerAdapter._message_response(quoted)
        assert (api["role"], api["content"]) == ("user", ROW["content"])
        [rest] = _project_for_display([quoted])
        assert "display_content" not in rest


def test_an_old_report_is_a_notice_only_with_proof_the_scheduler_delivered_it(monkeypatch):
    """v1.0.7 stored a delivered report and the same text sent by a person through the API in one shape."""
    import bots.live_delivery as live
    import cron.scheduler_delivery as delivery
    from cron.executions import create_execution
    from hermes_constants import get_hermes_home
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope
    from tui_gateway.server import _history_to_messages

    home, chat, job = get_hermes_home().resolve(), "local-chat", {"id": "job1", "name": 'Daily "news"'}
    job["execution_id"] = create_execution("job1", source="test")["id"]
    sent = {}
    monkeypatch.setattr(live, "find_canonical_live_owner", lambda _home: {"session_id": chat})
    monkeypatch.setattr(live, "deliver_to_live_owner", lambda _home, _owner, message, *, delivery_id, **_: (
        sent.update(message=message, request_id=f"bot:{delivery_id}")
        or {"message": message, "status": "settled", "delivery_id": delivery_id}))
    assert delivery._deliver_to_bot_chat(job, BODY, "") is None

    def stored(request_id, *route):
        route = json.dumps([*(route or ("local", None, None, chat, None)), request_id])
        return {"role": "user", "content": sent["message"], "display_kind": "internal_notification",
                "display_metadata": {"gateway_input_owner": str(uuid.uuid5(uuid.NAMESPACE_URL, route))}}

    def shown(row):
        [rest], [resumed] = _project_for_display([row], home=home), _history_to_messages([row], profile_home=home)
        assert rest.get("display_content", rest["content"]) == resumed["text"]
        assert rest["display_metadata"].get("presentation") == resumed["display_metadata"].get("presentation")
        return resumed["text"], resumed["display_metadata"].get("presentation")

    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession(chat, "local"))
        epoch = store.runtime.begin_epoch(instance_id="test")
        delivered, typed, pasted_to_peer = (stored(r) for r in (sent["request_id"], "api-admission", "bot:" + "a" * 64))
        unadmitted = stored(sent["request_id"], "local", None, None, "another-chat", None)
        assert shown(unadmitted) == (sent["message"], None)  # the run alone is not proof: nothing was admitted
        for request_id in (sent["request_id"], "api-admission", "bot:" + "a" * 64):
            store.admissions.admit(epoch=epoch, principal_id="automation:x", session_id=chat,
                                   request_id=request_id, payload={"text": sent["message"]})
    assert shown(delivered) == (BODY, "notice")
    for person in (typed, pasted_to_peer):  # the same words, whole, still the person's message
        assert shown(person) == (sent["message"], None)


def _old_report(home, run_id, *route):
    """``(request id, row)`` of a report v1.0.7 delivered for *run_id* over *route*."""
    identity = json.dumps([str(home), "job1", run_id, str(home)], separators=(",", ":"))
    request_id = "bot:" + hashlib.sha256(identity.encode()).hexdigest()
    return request_id, {**ROW, "display_metadata": {
        "gateway_input_owner": str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps([*route, request_id])))}}


def _store_opens(monkeypatch):
    """The threads that opened a store to read proof."""
    import persistence_assembly
    opens, real = [], persistence_assembly.open_persistence_reader

    def counted(*args, **kwargs):
        opens.append(threading.get_ident())
        return real(*args, **kwargs)
    monkeypatch.setattr(persistence_assembly, "open_persistence_reader", counted)
    return opens


@pytest.mark.asyncio
async def test_resume_reads_all_proofs_of_a_page_once_and_off_the_loop(tmp_path, monkeypatch):
    from cron.executions import create_execution
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tests.gateway.test_canonical_resume_display_projection import _native

    store, native = await _native(tmp_path, monkeypatch)
    home, epoch = tmp_path.resolve(), native.authority.epoch
    seed_session(store, "chat", "tui", model="fake-model")
    for _ in range(20):
        run_id = create_execution("job1", source="test")["id"]
        request_id, row = _old_report(home, run_id, "local", None, None, "chat", None)
        store.admissions.admit(epoch=epoch, principal_id="automation:x", session_id="chat",
                               request_id=request_id, payload={"text": row["content"]})
        claim = store.admissions.claim(epoch=epoch, session_id="chat")
        store.admissions.settle(epoch=epoch, admission_id=claim.admission_id, generation=claim.generation, outcome="completed")
        seed_messages(store, "chat", row)
    store.sessions.end("chat", "tui_shutdown")
    opens = _store_opens(monkeypatch)
    reply = await native.dispatch({"id": 1, "method": "session.resume", "params": {
        "session_id": "chat", "display_projection": True, "source": "desktop"}})
    assert "result" in reply, reply
    reply = reply["result"]
    for shown, text in ((reply["display_messages"], "text"), (reply["messages"], "display_content")):
        assert [(m[text], m["display_metadata"]["presentation"]) for m in shown] == [(BODY, "notice")] * 20
    assert len(opens) == 1
    assert threading.get_ident() not in opens


def test_a_busy_ledger_leaves_the_message_the_persons_and_is_asked_again(monkeypatch):
    from cron.executions import create_execution
    from hermes_constants import get_hermes_home
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    home = get_hermes_home().resolve()
    request_id, row = _old_report(home, create_execution("job1", source="test")["id"], "local", None, None, "chat", None)
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("chat", "local"))
        store.admissions.admit(epoch=store.runtime.begin_epoch(instance_id="test"), principal_id="automation:x",
                               session_id="chat", request_id=request_id, payload={"text": row["content"]})
    real = sqlite3.connect

    def busy(target, *args, **kwargs):
        if "executions.db" in str(target):
            raise sqlite3.OperationalError("database is locked")
        return real(target, *args, **kwargs)
    with monkeypatch.context() as patched:
        patched.setattr(sqlite3, "connect", busy)
        [shown] = _project_for_display([row], home=home)
    assert "display_content" not in shown and "presentation" not in shown["display_metadata"]
    [shown] = _project_for_display([row], home=home)
    assert (shown["display_content"], shown["display_metadata"]["presentation"]) == (BODY, "notice")


def test_a_report_into_a_chat_handed_to_a_messaging_app_is_recognised_by_its_saved_route():
    from cron.executions import create_execution
    from gateway.config import Platform
    from gateway.session import SessionSource
    from hermes_constants import get_hermes_home
    from persistence.conversation.sessions import NewSession
    from persistence_assembly import open_persistence, profile_scope

    home = get_hermes_home().resolve()
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="1000", thread_id="7", user_id="1000")
    request_id, row = _old_report(home, create_execution("job1", source="test")["id"], "telegram", None, None, "1000", "7")
    with open_persistence(profile_scope(home=home)) as store:
        store.sessions.create(NewSession("chat", "local"))
        store.admissions.admit(
            epoch=store.runtime.begin_epoch(instance_id="test"), principal_id="automation:x", session_id="chat",
            request_id=request_id, payload={"text": row["content"], "native_text_v1": {"source": source.to_dict()}})
    [shown] = _project_for_display([row], home=home)
    assert (shown["display_content"], shown["display_metadata"]["presentation"]) == (BODY, "notice")
