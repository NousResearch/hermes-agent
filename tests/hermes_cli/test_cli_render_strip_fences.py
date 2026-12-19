"""``display.final_response_markdown: strip`` (the default) never rewrites the inside of a fenced block."""

from hermes_cli.cli_render import _strip_markdown_syntax, strip_markdown_line

REPLY = "## Proposal\n\nSave **exactly** this:\n\n```diff\n # Rules\n+- run `scripts/run_tests.sh`, **never** bare _pytest_\n```\n\nDone *now*."
DIFF = [" # Rules", "+- run `scripts/run_tests.sh`, **never** bare _pytest_"]


def test_only_a_matching_closer_ends_a_literal_example():
    for opener in ("````", "~~~"):
        lines = [opener + "md", "```", "**literal**", opener + "text", "`code`", opener * 2, "**plain**"]
        expected = ["md", *lines[1:5], "", "plain"]
        assert _strip_markdown_syntax("\n".join(lines)).split("\n") == expected
        state = None
        for line, want in zip(lines, expected):
            shown, state = strip_markdown_line(line, state)
            assert shown == want
        assert not state


def test_fenced_lines_stay_verbatim_whole_and_streamed():
    shown = _strip_markdown_syntax(REPLY).split("\n")
    assert shown[0] == "Proposal" and "Save exactly this:" in shown and shown[-1] == "Done now."
    assert DIFF == shown[shown.index(DIFF[0]):shown.index(DIFF[0]) + 2]

    streamed, in_fence = [], None
    for line in REPLY.split("\n"):
        out, in_fence = strip_markdown_line(line, in_fence)
        streamed.append(out)
    assert not in_fence and DIFF[0] in streamed and DIFF[1] in streamed
    assert "Proposal" in streamed and "Done now." in streamed
