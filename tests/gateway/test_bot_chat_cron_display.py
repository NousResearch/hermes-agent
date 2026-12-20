"""Bot Chat briefs are assistant messages at the client boundary."""
import pytest

from cron.scheduler_delivery import bot_chat_message


@pytest.fixture
def brief_rows():
    wrapped = bot_chat_message({"name": 'Daily "news"'}, "First line\n\nSecond line")
    return [
        {"role": "user", "content": wrapped, "display_kind": "internal_notification"},
        {"role": "assistant", "content": "[SILENT]"},
        {"role": "user", "content": wrapped},
        {"role": "user", "content": '[Cronjob "other"]\n\nKeep this',
         "display_kind": "internal_notification"},
    ]


def test_dashboard_rest_projects_brief_and_hides_silence(brief_rows):
    from hermes_cli.web_routers.sessions import _project_for_display

    brief, silent, human, unrelated = _project_for_display(brief_rows)
    assert (brief["role"], brief["content"]) == ("assistant", "First line\n\nSecond line")
    assert silent["display_kind"] == "hidden"
    assert silent["content"] == ""
    assert human == brief_rows[2]
    assert unrelated == brief_rows[3]
    assert brief_rows[0]["role"] == "user"
    assert brief_rows[0]["content"] == human["content"]
    assert brief_rows[1]["content"] == "[SILENT]"


def test_api_server_rest_projects_brief_and_hides_silence(brief_rows):
    from gateway.platforms.api_server import APIServerAdapter

    brief, silent, human, unrelated = map(APIServerAdapter._message_response, brief_rows, [None, *brief_rows[:-1]])
    assert (brief["role"], brief["content"]) == ("assistant", "First line\n\nSecond line")
    assert silent["display_kind"] == "hidden"
    assert silent["content"] == ""
    assert human == brief_rows[2]
    assert unrelated == brief_rows[3]


def test_resume_projects_brief_and_omits_silence(brief_rows):
    from tui_gateway.server import _history_to_messages

    rows = [{**brief_rows[0], "message_id": "bot:brief"}, *brief_rows[1:]]
    brief, human, unrelated = _history_to_messages(rows)
    assert brief == {
        "role": "assistant", "text": "First line\n\nSecond line",
        "display_kind": "cron_brief", "platform_message_id": "bot:brief",
    }
    assert human == {"role": "user", "text": brief_rows[2]["content"]}
    assert unrelated["role"] == "user"
    assert unrelated["text"] == brief_rows[3]["content"]


def test_live_claim_projects_automation_brief_only(brief_rows):
    from types import SimpleNamespace

    from gateway.session_authority import SessionAuthority
    from gateway.session_contract import SessionRef
    from gateway.session_events import SessionEvents

    frames = []
    stream = SessionEvents()
    stream.observers.add(lambda frame: frames.append(frame["params"]))
    live = SimpleNamespace(event_stream=stream)
    authority = SimpleNamespace(epoch=1, executing={}, _publish_pending=lambda _ref: None)
    ref = SessionRef("default", "bot-chat")
    wrapped = brief_rows[0]["content"]
    for generation, descriptor in enumerate(({}, {"local_automation_v1": {"identity": "bot:brief"}}), 1):
        SessionAuthority._stamp_claim(authority, ref, live, {
            "generation": generation, "admission_id": f"admission-{generation}",
            "payload": {"text": wrapped, **descriptor},
        })

    human, brief = frames
    assert human["type"] == brief["type"] == "message.start"
    assert human["payload"].keys() == {"turn_id"}
    assert brief["payload"] == {
        "turn_id": brief["payload"]["turn_id"],
        "role": "assistant", "text": "First line\n\nSecond line", "brief_id": "bot:brief",
    }


def test_canonical_resume_projects_default_messages(brief_rows):
    import asyncio

    from gateway.session_controls import _resume_transcript

    rows = [{**brief_rows[0], "message_id": "bot:brief"}, *brief_rows[1:]]
    result = asyncio.run(_resume_transcript(None, None, None, rows, False))
    brief, silent, human, unrelated = result["messages"]
    assert (brief["role"], brief["content"]) == ("assistant", "First line\n\nSecond line")
    assert brief["platform_message_id"] == "bot:brief"
    assert silent["display_kind"] == "hidden"
    assert silent["content"] == ""
    assert human == brief_rows[2]
    assert unrelated == brief_rows[3]
    assert result["message_count"] == 4
    assert brief_rows[0]["role"] == "user"


def _brief_then(reply):
    wrapped = bot_chat_message({"name": "news"}, "Body")
    return [
        {"role": "user", "content": wrapped, "display_kind": "internal_notification", "message_id": "bot:k"},
        {"role": "assistant", "content": reply},
    ]


def _projections(rows):
    """Every changed client projection of ``rows``: row-shaped ones keep positions, compact resume omits."""
    import asyncio

    from gateway.platforms.api_server import APIServerAdapter
    from gateway.session_controls import _resume_transcript
    from hermes_cli.web_routers.sessions import _project_for_display
    from tui_gateway.server import _history_to_messages

    return {
        "dashboard": _project_for_display(rows),
        "api": [APIServerAdapter._message_response(row, previous) for previous, row in zip([None, *rows], rows)],
        "canonical_resume": asyncio.run(_resume_transcript(None, None, None, rows, False))["messages"],
    }, _history_to_messages(rows)


@pytest.mark.parametrize("reply", ["NO_REPLY", "[SILENT]", " no_reply. "])
def test_silence_marker_after_brief_is_hidden(reply):
    row_shaped, compact = _projections(_brief_then(reply))
    for name, (brief, silent) in row_shaped.items():
        assert brief["display_kind"] == "cron_brief", name
        assert (silent["display_kind"], silent["content"]) == ("hidden", ""), name
    assert [m["display_kind"] for m in compact] == ["cron_brief"]


def test_standalone_silence_not_after_brief_is_unchanged():
    rows = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "[SILENT]"}]
    row_shaped, compact = _projections(rows)
    for name, (_, silent) in row_shaped.items():
        assert silent["content"] == "[SILENT]", name
        assert silent.get("display_kind") != "hidden", name
    assert row_shaped["canonical_resume"] == rows
    assert compact[1]["text"] == "[SILENT]"


def test_silence_with_tool_calls_after_brief_is_kept():
    rows = _brief_then("[SILENT]")
    rows[1]["tool_calls"] = [{"id": "c", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
    assert _projections(rows)[0]["canonical_resume"][1]["content"] == "[SILENT]"
