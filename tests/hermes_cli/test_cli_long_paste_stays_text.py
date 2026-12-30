"""A long paste stays ordinary text in the classic CLI's input; only one past the limits becomes a file."""
from types import SimpleNamespace

import pytest
from prompt_toolkit.buffer import Buffer

import cli


@pytest.mark.parametrize("config", [{}, None], ids=["key-missing", "defaults"])
@pytest.mark.parametrize("text, is_text", [
    ("\n".join(["a short line"] * 49), True), ("x" * 9_900, True),
    ("\n".join(["a short line"] * 60), False), ("x" * 10_100, False),
    ("\n".join(["!pip install x"] + ["a short line"] * 12), False),  # as text, Enter would run these two
    ("\n".join(["/new"] + ["a short line"] * 27), False),
], ids=["49-lines", "9900-chars", "60-lines", "10100-chars", "shell-cell", "slash-transcript"])
def test_a_paste_under_the_limits_is_inserted_as_text(tmp_path, monkeypatch, config, text, is_text):
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    monkeypatch.setattr(cli, "_hermes_home", tmp_path)
    shell = object.__new__(cli.HermesCLI)
    shell.config = DEFAULT_CONFIG if config is None else config
    shell._tui_paste_counter = 0
    buf = Buffer()
    shell._tui_handle_paste(SimpleNamespace(data=text, current_buffer=buf, app=SimpleNamespace(invalidate=lambda: None)))
    assert (buf.text == text) is is_text
    assert shell._expand_paste_references(buf.text) == text  # what is sent is always the whole paste
