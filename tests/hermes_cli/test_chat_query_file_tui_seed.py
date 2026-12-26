"""Query-file input must be resolved before the TUI replaces the process (#158875)."""

import pytest

from hermes_cli import main
from hermes_cli._parser import build_top_level_parser


@pytest.fixture
def tui_launch(monkeypatch):
    calls = []

    def launch(*args, **kwargs):
        calls.append(kwargs)
        raise SystemExit(0)

    monkeypatch.setattr(main, "_launch_tui", launch)
    monkeypatch.setattr(main, "_start_chat_background_prefetch", lambda: None)
    monkeypatch.setattr(main, "_has_any_provider_configured", lambda: False)
    monkeypatch.setattr(main, "_pin_kanban_board_env", lambda: None)
    return calls


@pytest.mark.parametrize("source", ["inline", "file"])
def test_query_file_and_inline_query_seed_the_same_tui(source, tmp_path, tui_launch):
    text = "Reply with exactly: SEEDED"
    seed = tmp_path / "seed.md"
    seed.write_text(text, encoding="utf-8")
    parser, _, _ = build_top_level_parser()
    flag = ["-q", text] if source == "inline" else ["--query-file", str(seed)]
    args = parser.parse_args(["chat", "--tui", *flag])

    with pytest.raises(SystemExit) as stopped:
        main.cmd_chat(args)

    assert stopped.value.code == 0
    assert len(tui_launch) == 1
    assert tui_launch[0]["query"] == text


@pytest.mark.parametrize("shape", ["missing", "empty"])
def test_invalid_query_file_exits_before_tui_handoff(shape, tmp_path, tui_launch):
    seed = tmp_path / "seed.md"
    if shape == "empty":
        seed.write_text("   \n", encoding="utf-8")
    parser, _, _ = build_top_level_parser()
    args = parser.parse_args(["chat", "--tui", "--query-file", str(seed)])

    with pytest.raises(SystemExit) as stopped:
        main.cmd_chat(args)

    assert stopped.value.code == 2
    assert tui_launch == []
