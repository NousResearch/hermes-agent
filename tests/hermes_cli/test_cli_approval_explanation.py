"""The "what it does" line in the classic CLI: above the command, only in rows nothing else needs."""

import pytest

from hermes_cli.cli_approval_panel import approval_panel_layout

LINE = "What it does: Permanently deletes files or folders. Nothing goes to the trash, so it cannot be undone."
SCRIPT = "python3 - <<'EOF'\n" + "\n".join(f"step({i})" for i in range(40)) + "\nEOF"


def _lay(command, rows, explanation=None, **state):
    return approval_panel_layout({
        "command": command, "description": "recursive delete\nAsked because approvals are set to Manual.",
        "choices": ["once", "session", "always", "deny", "view"], "selected": 0,
        **({"explanation": explanation} if explanation else {}), **state}, rows)


def _drawn(layout) -> int:
    rows = (layout.lead_rows, layout.body_rows, layout.choice_rows, layout.description_rows)
    return (3 if layout.compact else 5) + sum(map(len, rows))


@pytest.mark.parametrize("command", ["rm -rf build", SCRIPT], ids=["short", "long script"])
@pytest.mark.parametrize("show_full", [False, True])
def test_the_line_takes_only_spare_rows(command, show_full):
    drawn = set()
    for rows in range(5, 70):
        plain, layout = (_lay(command, rows, line, show_full=show_full) for line in (None, LINE))
        assert (layout.body_rows, layout.choice_rows, layout.body_cut) == (
            plain.body_rows, plain.choice_rows, plain.body_cut), rows
        assert _drawn(layout) <= max(rows, _drawn(plain)), rows
        assert "".join(layout.lead_rows) in ("", LINE)  # whole or not at all
        drawn.add(bool(layout.lead_rows))
    assert drawn == {False, True}


def test_the_panel_and_the_plain_prompt_draw_the_line_above_the_command(monkeypatch, capsys):
    from approval.prompt import prompt_dangerous_approval
    from cli import HermesCLI

    cli = object.__new__(HermesCLI)
    cli._approval_state = {"command": "rm -rf build", "description": "recursive delete", "explanation": LINE,
                           "choices": ["once", "deny"], "selected": 0, "shown_at": 1.0}
    monkeypatch.setattr("hermes_cli.cli_tui_mixin._approval_panel_rows", lambda: 40)
    panel = "".join(text for _style, text in cli._get_approval_display_fragments())
    assert 0 < panel.index("Permanently deletes") < panel.index("rm -rf build") < panel.index("recursive delete")

    monkeypatch.setattr("approval.prompt._read_choice", lambda *_a: "d")
    assert prompt_dangerous_approval("rm -rf build", "recursive delete", explain=lambda: LINE) == "deny"
    printed = capsys.readouterr().out
    assert printed.index(LINE) < printed.index("rm -rf build")
