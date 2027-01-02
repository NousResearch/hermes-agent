import json
import re
import textwrap

import pytest

from bots import roster_probe as bot_mode_probe
from tools.message_agent_tool import message_agent_tool_schema
from tools.process_manage_tool import PROCESS_SCHEMA


@pytest.fixture(autouse=True)
def _fresh_cache():
    bot_mode_probe._reset_cache_for_tests()
    yield
    bot_mode_probe._reset_cache_for_tests()


def _make_bot_profile(root, name, *, managed=True):
    d = root / "profiles" / name
    d.mkdir(parents=True, exist_ok=True)
    if managed:
        (d / "profile.yaml").write_text(
            textwrap.dedent("""\
                ui_meta:
                  hermes-bots:
                    shape: cloud
                    color: '#8b5cf6'
                """),
            encoding="utf-8",
        )
    return d


def _assert_no_legacy_alias(text: str, offered_name: str, legacy_alias: str):
    assert re.search(rf"{offered_name}\(\s*action\s*=\s*['\"]wait['\"]", text)
    assert f"{legacy_alias}(" not in text


def test_bot_chat_protocol_uses_registered_process_schema_name(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    _make_bot_profile(home, "researcher", managed=True)
    section = str(bot_mode_probe.get_bot_mode_protocol_section(home))
    assert section.startswith("## Messaging other agents")
    _assert_no_legacy_alias(section, PROCESS_SCHEMA["name"], "process")


def test_message_agent_schema_uses_registered_process_schema_name():
    description = str(message_agent_tool_schema()["function"]["description"])
    _assert_no_legacy_alias(description, PROCESS_SCHEMA["name"], "process")


def test_delivery_ack_uses_registered_process_schema_name(monkeypatch, tmp_path):
    from bots import dm_delivery as bot_mode_dm

    def fake_terminal_tool(*args, **kwargs):
        return json.dumps({"session_id": "proc_test123", "notify_on_complete": False})

    monkeypatch.setattr("tools.terminal_tool.terminal_tool", fake_terminal_tool)
    ack = json.loads(bot_mode_dm._spawn_delivery(
        command="echo test", label="@researcher", dm_file=str(tmp_path / "dm.txt"),
        delivery_id="deliv-test", task_id=None, agent=None, wake="notify",
    ))
    assert ack["status"] == "queued"
    assert ack["reply_delivery"] == "poll"
    assert "proc_test123" in str(ack["detail"])
    _assert_no_legacy_alias(str(ack["detail"]), PROCESS_SCHEMA["name"], "process")


def test_cron_missing_job_hint_uses_offered_tool_name():
    from tools.cronjob_tools import cronjob
    result = cronjob(action="remove", job_id="nonexistent-job-12345")
    parsed = json.loads(result)
    assert parsed["success"] is False
    error = parsed["error"]
    assert "not found" in error.lower()
    assert "cronjob_manage(action='list')" in error
    assert "cronjob(action" not in error


def test_tip_missing_selector_hint_uses_offered_tool_name():
    from tools.tip_tool import tip_tool
    result = tip_tool(text="Hello", selector="")
    parsed = json.loads(result)
    assert "error" in parsed
    error = parsed["error"]
    assert "selector" in error.lower()
    assert "gui_tour(action='targets')" in error
    assert not re.search(r"\btour\(action", error)
