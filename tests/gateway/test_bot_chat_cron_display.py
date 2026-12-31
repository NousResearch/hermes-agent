"""#173689: a cron report in Bot Chat reaches clients without its model-facing wrapper."""

import json
import uuid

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

    def stored(request_id):
        route = json.dumps(["local", None, None, chat, None, request_id])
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
        assert shown(delivered) == (sent["message"], None)  # the run alone is not proof: nothing was admitted
        for request_id in (sent["request_id"], "api-admission", "bot:" + "a" * 64):
            store.admissions.admit(epoch=epoch, principal_id="automation:x", session_id=chat,
                                   request_id=request_id, payload={"text": sent["message"]})
    assert shown(delivered) == (BODY, "notice")
    for person in (typed, pasted_to_peer):  # the same words, whole, still the person's message
        assert shown(person) == (sent["message"], None)
