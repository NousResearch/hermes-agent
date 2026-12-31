"""Fenced-code parser used by ``/copy code``: CommonMark opener rules."""

from __future__ import annotations

from hermes_cli.code_fences import parse_code_fences


def test_backtick_fence_info_string_may_not_contain_a_backtick():
    """CommonMark: a backtick fence's info string may not contain a backtick, so a line starting
    with an inline code span (```code```) is paragraph text, never an opener that swallows the
    rest of the reply. Tilde info strings may contain backticks."""
    source = (
        "```pip install x``` is a command.\n"
        "```python `weird`\n"
        "not_a_block\n"
        "```bash\n"
        "make\n"
        "```\n"
        "~~~lang`tag\n"
        "kept\n"
        "~~~"
    )
    fences = parse_code_fences(source)

    assert [(f["fence_char"], f["language"], f["raw_content"]) for f in fences] == [
        ("`", "bash", "make"),
        ("~", "lang`tag", "kept"),
    ]


def test_closing_runs_of_a_plain_fence_still_parse():
    fences = parse_code_fences("before\n```js\nconst a = 1\n```\nafter")

    assert [(f["language"], f["raw_content"], f["closed"]) for f in fences] == [
        ("js", "const a = 1", True),
    ]
