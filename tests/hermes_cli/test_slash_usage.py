"""The `/` menu lists the commands the user runs most first, on every surface that shares the completer."""

import json

from prompt_toolkit.document import Document

from hermes_cli import slash_usage
from hermes_cli.commands_completion import SlashCommandCompleter
from tui_gateway.command_discovery import slash_completions


def _cli_menu(text: str) -> list[str]:
    return [c.text.strip() for c in SlashCommandCompleter().get_completions(Document(text, len(text)), None)]


def _tui_menu(text: str) -> list[str]:
    return [i["text"].strip() for i in slash_completions(text)["items"] if i["kind"] == "command"]


def test_most_used_commands_lead_the_menu_and_the_rest_keep_their_order():
    for menu in (_cli_menu, _tui_menu):
        slash_usage._path().unlink(missing_ok=True)
        before = menu("/")
        for typed in ("skin", "goal", "/Skin", "not-a-command"):  # /skin is not a gateway command
            slash_usage.note(typed)
        assert menu("/") == ["skin", "goal", *(n for n in before if n not in ("skin", "goal"))]


def test_typed_name_stays_on_top_and_a_damaged_file_only_loses_the_order():
    before = _cli_menu("/tool")
    slash_usage.note("toolsets")
    assert _cli_menu("/tool") == ["toolsets", "tools"] != before
    assert _cli_menu("/tools") == ["tools", "toolsets"]
    for damaged in ("{", "[]", json.dumps({"toolsets": "many"})):
        slash_usage._path().write_text(damaged, encoding="utf-8")
        assert _cli_menu("/tool") == before
