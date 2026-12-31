"""#173689: a cron report in Bot Chat reaches clients without its model-facing wrapper."""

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
