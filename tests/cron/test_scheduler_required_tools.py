"""Only direct, unconditional tool requirements in stored cron instructions block a run."""

import pytest

from cron.scheduler_preflight import _required_tools


@pytest.mark.parametrize("prompt", [
    "Use `terminal` if available, otherwise use `read_file`.",
    "Must use `terminal` if available, otherwise use `read_file`.",
    "Must use `terminal` or `read_file`.",
    "Otherwise, must call `read_file`.",
    "If possible, must call `terminal`.",
    "Do not call `send_message`.",
    "Never use `terminal` and avoid `read_file`.",
    "Must use `JSON` for the response.",
    "Run `git` and save `report`.",
])
def test_optional_or_negative_references(prompt):
    assert not _required_tools(prompt)


@pytest.mark.parametrize("prompt", [
    "Must use `read_file` but do not call `terminal` or `send_message`.",
    "Must use `read_file` but do not call `terminal`.",
    "Never use `terminal`, and you must call `read_file`.",
    "Must use `read_file` to inspect `terminal` logs.",
])
def test_only_the_direct_object_is_required(prompt):
    assert _required_tools(prompt) == {"read_file"}


def test_japanese_explicit_tool_requirement():
    assert _required_tools("必ず `x_search` ツールで検索する。通常Web検索は禁止。") == {"x_search"}


def test_explicit_unknown_tools_do_not_need_registry_membership():
    assert _required_tools("Must use tool `missing_plugin`. Must use `mcp__reports__fetch`.") == {
        "missing_plugin", "mcp__reports__fetch"}
