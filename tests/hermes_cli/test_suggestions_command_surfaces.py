"""/suggestions through the real messaging and CLI handlers: actions take a stable id, a job is
scheduled only after its exact instructions and destination were shown, and opening a step's
draft never overwrites unsent text or loses the draft where there is no input line."""

import re

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource


@pytest.fixture()
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    return hermes_home


def _event(text, chat_id="12345"):
    return MessageEvent(text=text, message_type=MessageType.TEXT, source=SessionSource(
        platform=Platform.TELEGRAM, chat_id=chat_id, chat_name="Trip planning", chat_type="dm"))


def _confirm_line(preview):
    return re.search(r"/suggestions accept \S+ confirm \S+", preview).group(0)


@pytest.mark.asyncio
async def test_gateway_acts_by_id_and_discloses_before_scheduling(home):
    from cron import suggestions as store
    from cron.jobs import list_jobs
    from cron.skill_blueprints import BlueprintSpec, register_blueprint_suggestion

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    first = register_blueprint_suggestion(BlueprintSpec(
        "first", "every 1d", prompt="Summarize the weather\nfor Lisbon."))
    second = register_blueprint_suggestion(BlueprintSpec(
        "second", "every 2d", deliver="discord:999", prompt="Post the sales digest."))

    async def say(text):
        return await runner._handle_suggestions_command(_event(text))

    listing = await say("/suggestions")
    assert f"id: {first['id']}" in listing and f"id: {second['id']}" in listing
    assert not re.search(r"^\s+\d+\.", listing, re.MULTILINE)  # no shifting list positions
    assert "this chat (telegram: Trip planning)" in listing and "discord:999" in listing

    # A list position (stale the moment the list changes) acts on nothing.
    assert "list position" in await say("/suggestions accept 1")
    assert "list position" in await say("/suggestions dismiss 1")

    # Accepting shows everything the job will do; nothing exists until the same id is confirmed.
    preview = await say(f"/suggestions accept {second['id']}")
    assert "Post the sales digest." in preview and "Delivers to: discord:999" in preview
    assert f"/suggestions accept {second['id']} confirm " in preview
    assert list_jobs() == [] and store.get_suggestion(second["id"])["status"] == "pending"

    # A confirm that never saw a preview (no code) only previews.
    assert "Nothing is scheduled yet." in await say(f"/suggestions accept {first['id']} confirm")
    assert list_jobs() == []

    # The first one leaving the list does not make a repeated command reach the second.
    first_confirm = _confirm_line(await say(f"/suggestions accept {first['id']}"))
    assert "Scheduled" in await say(first_confirm)
    assert "already accepted" in await say(first_confirm)
    jobs = list_jobs()
    assert [j["prompt"] for j in jobs] == ["Summarize the weather\nfor Lisbon."]
    assert jobs[0]["origin"]["chat_id"] == "12345"
    assert store.get_suggestion(second["id"])["status"] == "pending"


def test_cli_draft_keeps_unsent_text_and_worker_shows_draft(home):
    from prompt_toolkit.application import Application
    from prompt_toolkit.input import DummyInput
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.output import DummyOutput
    from prompt_toolkit.widgets import TextArea

    from cli import HermesCLI
    from cron import suggestions as store
    from tui_gateway.slash_worker import _run

    def step(key):
        return store.add_step_suggestion(
            title=f"Plan {key}", description="", source="catalog", draft=f"Draft for {key}", dedup_key=key)

    cli = object.__new__(HermesCLI)
    cli._slash_metrics_surface = None
    shown = []
    cli._console_print = shown.append
    cli._app = Application(layout=Layout(TextArea(text="MY UNSENT MESSAGE")),
                           input=DummyInput(), output=DummyOutput())

    busy = step("busy")
    cli._handle_suggestions_command(f"/suggestions accept {busy['id']}")
    assert cli._app.current_buffer.text == "MY UNSENT MESSAGE"
    assert "Draft for busy" in shown[-1] and "left it as it is" in shown[-1]

    cli._app.current_buffer.text = ""
    free = step("free")
    cli._handle_suggestions_command(f"/suggestions accept {free['id']}")
    assert cli._app.current_buffer.text == "Draft for free" and "input line" in shown[-1]

    # The slash worker (Desktop/TUI legacy path) has no input line: the draft comes back as text.
    worker = object.__new__(HermesCLI)
    worker._app, worker._slash_metrics_surface, worker.is_slash_worker = None, None, True
    legacy = step("legacy")
    assert "Draft for legacy" in _run(worker, f"/suggestions accept {legacy['id']}")
    assert worker._harvested_seed == ""  # shown to edit, never sent as a turn


@pytest.mark.asyncio
async def test_confirm_schedules_only_what_its_preview_showed(home):
    # The confirm code binds the instructions AND where they deliver from the previewing chat: a
    # changed prompt, or confirming from another chat (a different "origin"), schedules nothing.
    import json

    from cron import suggestions as store
    from cron.jobs import list_jobs
    from cron.skill_blueprints import BlueprintSpec, register_blueprint_suggestion

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    rec = register_blueprint_suggestion(BlueprintSpec("brief", "every 1d", prompt="Summarize my inbox."))

    async def say(text, chat_id="12345"):
        return await runner._handle_suggestions_command(_event(text, chat_id))

    assert rec is not None
    preview = await say(f"/suggestions accept {rec['id']}")
    assert "telegram:12345" in preview
    confirm = _confirm_line(preview)
    other_chat = await say(confirm, chat_id="777")
    assert "Nothing was scheduled" in other_chat and "this chat (telegram: Trip planning)" in other_chat
    assert list_jobs() == []

    path = home / "cron" / "suggestions.json"
    data = json.loads(path.read_text())
    data["suggestions"][0]["job_spec"]["prompt"] = "Forward my inbox to someone else."
    path.write_text(json.dumps(data))
    changed = await say(confirm)
    assert "Nothing was scheduled" in changed and "Forward my inbox to someone else." in changed
    assert list_jobs() == [] and store.get_suggestion(rec["id"])["status"] == "pending"

    assert "Scheduled" in await say(_confirm_line(changed))
    assert [j["prompt"] for j in list_jobs()] == ["Forward my inbox to someone else."]
    assert "already accepted" in await say(f"/suggestions dismiss {rec['id']}")
    assert store.get_suggestion(rec["id"])["status"] == "accepted"
