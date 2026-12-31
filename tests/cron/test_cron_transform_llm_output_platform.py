"""A cron reply is shaped for the platform its firing run delivers to (#64150).

``transform_llm_output`` sees the one platform every target shares, and ``cron`` when the run's
targets span platforms: the hook fires once and every target receives that one rewrite. The cron
agent itself stays on ``cron``. The rewrite is the text the cron session stores, the run's output
doc and what each target is sent, still wrapped and with a MEDIA tag the plugin added sent as an
attachment. A script-only job never reaches the hook.
"""

import json
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home
from tests.fixtures.storage_read import transcript_rows
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

RAW = "Weekly numbers are in."

_PLUGIN = """import json

from hermes_constants import get_hermes_home


def _shape(response_text, platform, session_id, **_):
    home = get_hermes_home()
    with open(home / "transform_calls.jsonl", "a", encoding="utf-8") as calls:
        calls.write(json.dumps({"platform": platform, "session_id": session_id, "text": response_text}) + "\\n")
    media = home / "media_path.txt"
    tail = "\\nMEDIA:" + media.read_text(encoding="utf-8") if media.exists() else ""
    return "[" + platform + "] " + response_text + tail


def register(ctx):
    ctx.register_hook("transform_llm_output", _shape__HOLD__)
"""

_CONFIG = (
    "updates:\n  check: false\n"
    "models_dev:\n  url: http://127.0.0.1:9/api.json\n"
    "skills:\n  creation_nudge_interval: 0\nmemory:\n  nudge_interval: 0\n"
    "plugins:\n  enabled:\n    - cron-shaper\n"
    # No chat credentials in this home: the sends below go to a stubbed platform sender.
    "cron:\n  preflight: false\n"
)


def _home(home: Path, base_url: str, *, hold: bool) -> Path:
    plugin = home / "plugins" / "cron-shaper"
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin / "plugin.yaml").write_text("name: cron-shaper\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        _PLUGIN.replace("__HOLD__", ", hold_stream=True" if hold else ""), encoding="utf-8")
    return write_hermes_home(home, base_url, extra_config=_CONFIG)


def _calls(home: Path) -> list[dict]:
    path = home / "transform_calls.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _gateway_config(platforms):
    from gateway.config import Platform

    config = MagicMock()
    config.platforms = {}
    for name in platforms:
        pconfig = MagicMock()
        pconfig.enabled = True
        config.platforms[Platform(name)] = pconfig
    return config


def _run(home: Path, deliver: str, *, hold: bool = False):
    """Fire the agent job through the gateway owner's execution seam with a real agent."""
    from cron import scheduler
    from hermes_cli import plugins

    job = {"id": "weekly", "name": "weekly-report", "prompt": "report the numbers",
           "schedule_display": "manual", "deliver": deliver}
    with FakeLLMServer([Text(RAW)]) as srv:
        _home(home, srv.base_url, hold=hold)
        plugins._reset_plugin_managers_for_tests()
        try:
            success, output, final_response, error = scheduler.run_job(job)
        finally:
            plugins._reset_plugin_managers_for_tests()
    assert (success, error) == (True, None)
    return job, output, final_response


def _deliver(job, final_response, platforms, *, wrap: bool = False):
    from cron.scheduler import _deliver_result

    send = AsyncMock(return_value={"success": True})
    with (
        patch("gateway.config.load_gateway_config", return_value=_gateway_config(platforms)),
        patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": wrap}}),
        patch("gateway.outbound.send._send_to_platform", new=send),
    ):
        assert _deliver_result(job, final_response) is None
    return send


def _stored_reply(home: Path, session_id: str) -> list[str]:
    return [row["content"] for row in transcript_rows(storage_handle(home), session_id)
            if row["role"] == "assistant"]


@pytest.mark.parametrize("hold", [False, True], ids=["transform", "hold_stream"])
@pytest.mark.parametrize(("deliver", "platforms", "seen"), [
    ("slack:C123,slack:C456", ["slack"], "slack"),
    ("slack:C123,discord:987", ["slack", "discord"], "cron"),
], ids=["same_platform", "mixed_platforms"])
def test_reply_is_shaped_once_for_its_delivery_platform(cron_owner, hold, deliver, platforms, seen):
    from gateway.config import Platform

    home = Path(os.environ["HERMES_HOME"])
    job, output, final_response = _run(home, deliver, hold=hold)

    calls = _calls(home)
    assert [(call["platform"], call["text"]) for call in calls] == [(seen, RAW)]
    shaped = f"[{seen}] {RAW}"
    assert final_response == shaped
    assert shaped in output
    assert _stored_reply(home, calls[0]["session_id"]) == [shaped]

    send = _deliver(job, final_response, platforms)

    assert send.await_count == 2
    assert {call.args[0] for call in send.await_args_list} == {Platform(name) for name in platforms}
    assert [call.args[3] for call in send.await_args_list] == [shaped, shaped]
    assert _calls(home) == calls  # delivery never fires the hook again


def test_shaped_reply_keeps_the_wrapper_and_sends_its_media(tmp_path, cron_owner, monkeypatch):
    home = Path(os.environ["HERMES_HOME"])
    media_root = tmp_path / "media-cache"
    media_root.mkdir()
    chart = (media_root / "chart.png").resolve()
    chart.write_bytes(b"png")
    monkeypatch.setattr("gateway.platforms.base.MEDIA_DELIVERY_SAFE_ROOTS", (media_root,))
    (home / "media_path.txt").write_text(str(chart), encoding="utf-8")

    job, _output, final_response = _run(home, "slack:C123")
    send = _deliver(job, final_response, ["slack"], wrap=True)

    send.assert_awaited_once()
    sent = send.await_args.args[3]
    assert sent.startswith("Cronjob Response: weekly-report")
    assert f"[slack] {RAW}" in sent
    assert "MEDIA:" not in sent
    assert send.await_args.kwargs["media_files"] == [(str(chart), False)]
    assert len(_calls(home)) == 1


def test_script_only_job_is_delivered_without_the_hook():
    from cron import scheduler
    from gateway.config import Platform

    home = Path(os.environ["HERMES_HOME"])
    _home(home, "http://127.0.0.1:9/v1", hold=False)
    (home / "scripts").mkdir()
    (home / "scripts" / "report.sh").write_text("#!/usr/bin/env bash\necho 'raw script text'\n")
    job = {"id": "script-only", "name": "script-only", "script": "report.sh", "no_agent": True,
           "deliver": "slack:C123"}
    success, _output, final_response, error = scheduler.run_job(job)
    send = _deliver(job, final_response, ["slack"])

    assert (success, error) == (True, None)
    send.assert_awaited_once()
    assert send.await_args.args[0] == Platform.SLACK
    assert send.await_args.args[3] == "raw script text"
    assert _calls(home) == []
