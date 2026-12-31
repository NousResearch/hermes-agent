"""``approvals.scope: all`` — every tool call reaches a present human, through every dispatch seam.

Repro on the pattern-only gate: a terminal read of a protected path was refused while the model
read the same file with ``read_file`` and nobody was asked. These drive the REAL dispatcher
(``model_tools.handle_function_call``, the execute_code RPC dispatch, the ``tool_call`` bridge)
against a temp HERMES_HOME config; only the human is a stand-in (the CLI approval callback).
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.config as hc
from model_tools import handle_function_call
from approval import gate as approval
from approval.context import (
    reset_current_session_key, reset_hermes_interactive_context, set_current_session_key,
    set_hermes_interactive_context,
)
from tools.terminal_tool import set_approval_callback


class _Human:
    """CLI approval callback that answers from a script and records every prompt."""

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.prompts: list[tuple[str, str]] = []
        self.titles: list[str | None] = []
        self.options: list[dict] = []

    def __call__(self, command, description, *, title=None, **kwargs):
        self.prompts.append((command, description))
        self.titles.append(title)
        self.options.append(kwargs)
        return self.answers.pop(0) if self.answers else "deny"


@pytest.fixture
def gate_env(tmp_path, monkeypatch, request):
    """Temp HERMES_HOME with ``approvals.scope``, a workspace, a file outside it, an
    interactive CLI context and a fresh approval session."""
    scope = getattr(request, "param", "all")
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(
        "approvals:\n"
        "  mode: manual\n"
        f"  scope: {scope}\n"
        "  deny:\n    - \"echo forbidden*\"\n"
        "command_allowlist: []\n"
        "tools:\n  tool_search:\n    defer: [read_file]\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("outside-secret\n", encoding="utf-8")
    (workspace / "notes.txt").write_text("workspace-notes\n", encoding="utf-8")
    monkeypatch.setenv("TERMINAL_CWD", str(workspace))
    monkeypatch.chdir(workspace)
    hc._LOAD_CONFIG_CACHE.clear()
    session_token = set_current_session_key(f"gate-{request.node.name}")
    interactive_token = set_hermes_interactive_context(True)
    yield {"workspace": workspace, "outside": outside}
    set_approval_callback(None)
    approval.clear_session(f"gate-{request.node.name}")
    reset_hermes_interactive_context(interactive_token)
    reset_current_session_key(session_token)
    hc._LOAD_CONFIG_CACHE.clear()


def _call(name: str, args: dict, **kwargs) -> dict:
    return json.loads(handle_function_call(name, args, task_id="gate-task", **kwargs))


def test_read_outside_workspace_asks_and_deny_blocks(gate_env):
    human = _Human("deny")
    set_approval_callback(human)
    result = _call("read_file", {"path": str(gate_env["outside"] / "secret.txt")})
    assert "error" in result and "outside-secret" not in json.dumps(result)
    assert len(human.prompts) == 1
    assert str(gate_env["outside"] / "secret.txt") in human.prompts[0][0]


def test_workspace_session_grant_does_not_open_other_paths(gate_env):
    human = _Human("session", "deny")
    set_approval_callback(human)
    first = _call("write_file", {"path": "a.txt", "content": "one"})
    assert "error" not in first
    second = _call("write_file", {"path": "sub/b.txt", "content": "two"})
    assert "error" not in second
    assert (gate_env["workspace"] / "sub" / "b.txt").read_text(encoding="utf-8-sig") == "two"
    assert len(human.prompts) == 1  # the session grant covered the second workspace write

    escaped = _call("write_file", {"path": str(gate_env["outside"] / "c.txt"), "content": "x"})
    assert "error" in escaped
    assert not (gate_env["outside"] / "c.txt").exists()
    assert len(human.prompts) == 2


def test_tool_call_bridge_is_gated_under_the_real_tool(gate_env):
    human = _Human("deny")
    set_approval_callback(human)
    result = _call(
        "tool_call",
        {"calls": [{"name": "read_file", "arguments": {"path": str(gate_env["outside"] / "secret.txt")}}]},
        enabled_toolsets=["file"],
    )
    assert "outside-secret" not in json.dumps(result)
    assert len(human.prompts) == 1 and human.prompts[0][0].startswith("read_file ")


def test_execute_code_inner_tool_call_is_gated(gate_env):
    from tools.code_execution_rpc import _default_dispatch

    human = _Human("deny")
    set_approval_callback(human)
    raw = _default_dispatch("gate-task")("read_file", {"path": str(gate_env["outside"] / "secret.txt")})
    assert "outside-secret" not in raw
    assert len(human.prompts) == 1


def test_terminal_asks_per_command_and_session_grant_is_exact(gate_env):
    human = _Human("session", "once")
    set_approval_callback(human)
    assert not _call("terminal", {"command": "echo first"}).get("error")
    assert not _call("terminal", {"command": "echo first"}).get("error")
    assert len(human.prompts) == 1  # exact repeat rides the session grant
    assert not _call("terminal", {"command": "echo second"}).get("error")
    assert len(human.prompts) == 2


def test_dangerous_command_is_asked_once_by_the_command_guard(gate_env):
    from approval.decision_records import pop_record

    target = gate_env["workspace"] / "scratch"
    target.mkdir()
    command = f"rm -rf {target}"
    assert approval.detect_dangerous_command(command)[0]
    human = _Human("once")
    set_approval_callback(human)
    result = _call("terminal", {"command": command}, tool_call_id="call-rm")
    assert not result.get("error"), result
    assert not target.exists()
    assert len(human.prompts) == 1 and "Tool call:" not in human.prompts[0][1]
    assert pop_record("terminal", "call-rm") == {"decision": "deferred", "to": "command_guard"}


_UNREAD = "\n".join(['v=$(grep -o "[^\\"]*" f)'] * 500)  # benign, but the hardline scan cannot finish it


def test_unread_command_stays_human_only_under_a_bypass(gate_env, monkeypatch):
    from approval import context as approval_context

    assert approval.hardline_scan_incomplete(_UNREAD)
    monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")
    set_approval_callback(lambda *a, **k: pytest.fail("a bypass never prompts"))
    result = _call("terminal", {"command": _UNREAD})
    assert "BLOCKED" in json.dumps(result)


def test_unread_command_offers_once_or_deny_only(gate_env):
    human = _Human("deny")
    set_approval_callback(human)
    _call("terminal", {"command": _UNREAD})
    assert len(human.prompts) == 1
    assert human.options[0].get("allow_session") is False and human.options[0].get("allow_permanent") is False


def test_terminal_session_grant_is_bound_to_the_working_directory(gate_env):
    other = gate_env["workspace"] / "other"
    other.mkdir()
    human = _Human("session", "deny")
    set_approval_callback(human)
    assert not _call("terminal", {"command": "echo here", "workdir": str(gate_env["workspace"])}).get("error")
    assert not _call("terminal", {"command": "echo here", "workdir": str(gate_env["workspace"])}).get("error")
    assert len(human.prompts) == 1
    moved = _call("terminal", {"command": "echo here", "workdir": str(other)})
    assert "BLOCKED" in json.dumps(moved) and len(human.prompts) == 2
    assert str(other) in human.prompts[1][0]


def test_deny_rule_blocks_before_the_human_is_asked(gate_env):
    human = _Human("once")
    set_approval_callback(human)
    result = _call("terminal", {"command": "echo forbidden thing"})
    assert "user-defined deny rule" in json.dumps(result)
    assert human.prompts == []


def test_decision_is_recorded_off_the_model_visible_result(gate_env):
    from approval.decision_records import pop_record

    human = _Human("session")
    set_approval_callback(human)
    first = _call("terminal", {"command": "echo recorded"}, tool_call_id="call-1")
    second = _call("terminal", {"command": "echo recorded"}, tool_call_id="call-2")
    assert "approval" not in first and "approval" not in second
    record = pop_record("terminal", "call-1")
    assert record["decision"] == "approved" and record["by"] == "user" and record["choice"] == "session"
    assert record["scope"].startswith("this exact command in ")
    assert pop_record("terminal", "call-2")["by"] == "session_grant"
    assert len(human.prompts) == 1


def test_patch_prompt_leads_with_the_changed_lines(gate_env):
    human = _Human("deny")
    set_approval_callback(human)
    _call("patch", {"path": "notes.txt", "old_string": "workspace-notes", "new_string": "1|yeni deger"})
    rows = human.prompts[0][0].splitlines()
    assert "notes.txt" in rows[0] and "line 1" in rows[0] and "1 line changed: -1 +1" in rows[0]
    assert rows[1:3] == ["-workspace-notes", "+1|yeni deger"]
    assert (gate_env["workspace"] / "notes.txt").read_text(encoding="utf-8-sig") == "workspace-notes\n"


def test_patch_header_counts_what_the_short_view_hides(gate_env):
    old = "".join(f"old {i}\n" for i in range(20))
    (gate_env["workspace"] / "long.txt").write_text(old, encoding="utf-8")
    human = _Human("deny")
    set_approval_callback(human)
    _call("patch", {"path": "long.txt", "old_string": old, "new_string": old.replace("old", "new")})
    assert "20 lines changed: -20 +20" in human.prompts[0][0].splitlines()[0]


def test_patch_preview_and_tool_keep_crlf_alike(gate_env):
    target = gate_env["workspace"] / "win.txt"
    target.write_bytes(b"alpha\r\nbeta\r\n")
    human = _Human("once")
    set_approval_callback(human)
    result = _call("patch", {"path": "win.txt", "old_string": "beta", "new_string": "gamma"})
    assert result.get("success"), result
    assert "CRLF line endings kept" in human.prompts[0][0].splitlines()[0]
    assert target.read_bytes() == b"alpha\r\ngamma\r\n"


def test_patch_preview_says_when_the_patch_will_fail(gate_env):
    human = _Human("deny")
    set_approval_callback(human)
    _call("patch", {"path": "notes.txt", "old_string": "not in the file", "new_string": "x"})
    shown = human.prompts[0][0]
    assert "will fail" in shown.splitlines()[0]
    assert "+x" not in shown and "--- a/" not in shown


def test_write_file_prompt_shows_the_content(gate_env):
    human = _Human("deny")
    set_approval_callback(human)
    _call("write_file", {"path": "fresh.txt", "content": "line one\nline two\n"})
    rows = human.prompts[0][0].splitlines()
    assert "fresh.txt" in rows[0] and "new or empty file" in rows[0]
    assert rows[1] == "line one"


def test_write_file_grant_does_not_cover_patch(gate_env):
    human = _Human("session", "deny")
    set_approval_callback(human)
    assert "error" not in _call("write_file", {"path": "a.txt", "content": "one"})
    _call("patch", {"path": "notes.txt", "old_string": "workspace-notes", "new_string": "changed"})
    assert len(human.prompts) == 2
    assert (gate_env["workspace"] / "notes.txt").read_text(encoding="utf-8-sig") == "workspace-notes\n"


def test_dangerous_command_is_titled_apart_from_plain_calls(gate_env):
    target = gate_env["workspace"] / "scratch"
    target.mkdir()
    human = _Human("deny", "deny", "deny")
    set_approval_callback(human)
    _call("terminal", {"command": f"rm -rf {target}"})
    _call("terminal", {"command": "echo plain"})
    _call("read_file", {"path": str(gate_env["outside"] / "secret.txt")})
    assert len(set(human.titles)) == 3 and "read_file" in human.titles[2]


def test_delegated_child_tool_calls_are_gated(gate_env):
    from agent.delegation_context import delegated_child_context

    human = _Human("deny")
    set_approval_callback(human)
    with delegated_child_context("child-session"):
        result = _call("write_file", {"path": "child.txt", "content": "x"})
    assert "error" in result and not (gate_env["workspace"] / "child.txt").exists()
    assert len(human.prompts) == 1


def test_background_delegation_runs_synchronously_while_every_call_is_asked(gate_env, monkeypatch):
    """A background child would outlive the turn that hosts its prompts; under scope: all it runs
    inside the turn instead, so its approval requests reach the user."""
    from agent.subagents import batch as dispatch

    ran = []
    monkeypatch.setattr(dispatch, "_execute_and_aggregate", lambda batch: ran.append(batch) or {"results": []})
    set_approval_callback(_Human())
    result = json.loads(dispatch._dispatch_background(object()))
    assert len(ran) == 1 and "SYNCHRONOUSLY" in result["note"] and "approvals.scope" in result["note"]


@pytest.mark.parametrize("gate_env", ["dangerous"], indirect=True)
def test_default_scope_keeps_background_delegation(gate_env):
    from tools.approval_gate.gate import asks_every_call

    set_approval_callback(_Human())
    assert asks_every_call() is False


def test_unreachable_human_is_a_definitive_denial_not_a_pending_prompt(gate_env, monkeypatch):
    """A background subagent outlives the parent's turn: the gateway approval callback is gone.
    The call must be refused at once with a do-not-retry reason, and nothing parked."""
    from approval.context import get_current_session_key

    token = set_hermes_interactive_context(False)
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    try:
        set_approval_callback(lambda *a, **k: pytest.fail("no surface: nobody may be prompted"))
        first = _call("terminal", {"command": "mkdir -p sub/b"})
        again = _call("terminal", {"command": "mkdir -p sub/b"})
    finally:
        reset_hermes_interactive_context(token)
    for result in (first, again):
        assert "cannot be reached" in json.dumps(result) and "Do NOT retry" in json.dumps(result)
    assert not (gate_env["workspace"] / "sub").exists()
    assert get_current_session_key() not in approval._gateway_queues


@pytest.mark.parametrize("gate_env", ["dangerous"], indirect=True)
def test_default_scope_keeps_pattern_only_behaviour(gate_env):
    set_approval_callback(lambda *a, **k: pytest.fail("pattern-only scope must not prompt for a read"))
    result = _call("read_file", {"path": str(gate_env["outside"] / "secret.txt")})
    assert "outside-secret" in json.dumps(result)


def test_no_human_present_is_unchanged(gate_env):
    token = set_hermes_interactive_context(False)
    try:
        set_approval_callback(lambda *a, **k: pytest.fail("no human context must not prompt"))
        result = _call("read_file", {"path": str(gate_env["outside"] / "secret.txt")})
    finally:
        reset_hermes_interactive_context(token)
    assert "outside-secret" in json.dumps(result)


def test_backend_path_link_does_not_ride_a_workspace_grant(gate_env, monkeypatch):
    """On an SSH / container backend the resolver returns ``PurePosixPath`` values, which the host
    cannot ``realpath``; the file writer still follows a link there. A link inside the workspace
    that points outside must not ride the workspace grant."""
    from pathlib import Path, PurePosixPath

    from terminal_backends import workspace_paths as file_tools_paths

    workspace, outside = gate_env["workspace"], gate_env["outside"]
    (workspace / "link.txt").symlink_to(outside / "secret.txt")
    remote_root = PurePosixPath(str(workspace))  # a remote resolver joins paths; it cannot follow links
    monkeypatch.setattr(file_tools_paths, "_resolve_base_dir", lambda task_id="default", **kw: remote_root)
    monkeypatch.setattr(file_tools_paths, "_resolve_path_for_task",
                        lambda path, task_id="default": remote_root / path)
    assert not isinstance(file_tools_paths._resolve_path_for_task("link.txt", "gate-task"), Path)

    human = _Human("session", "deny")
    set_approval_callback(human)
    _call("write_file", {"path": "a.txt", "content": "one"})
    escaped = _call("write_file", {"path": "link.txt", "content": "overwritten"})
    assert "error" in escaped and len(human.prompts) == 2
    assert str(outside / "secret.txt") in human.prompts[1][1]  # the grant names the link's real target
    assert (outside / "secret.txt").read_text(encoding="utf-8") == "outside-secret\n"


def test_write_file_card_shows_a_final_newline_change(gate_env):
    human = _Human("deny")
    set_approval_callback(human)
    _call("write_file", {"path": "notes.txt", "content": "workspace-notes"})
    rows = human.prompts[0][0].splitlines()
    assert "content unchanged" not in rows[0] and "only the final newline changes" in rows[0]
    assert "⏎ final newline removed" in rows


def test_large_rewrite_card_does_not_wait_on_a_quadratic_diff(gate_env):
    import time

    old = "\n".join(f"{i % 7} {'x' * (i % 3)}" for i in range(6000))
    new = "\n".join(f"{i % 5} {'y' * (i % 4)}" for i in range(6000))
    (gate_env["workspace"] / "generated.txt").write_text(old, encoding="utf-8")
    human = _Human("deny")
    set_approval_callback(human)
    started = time.monotonic()
    _call("write_file", {"path": "generated.txt", "content": new})
    assert time.monotonic() - started < 3  # the full-file line diff took ~10s here
    assert "line 2, 5999 lines changed" in human.prompts[0][0].splitlines()[0]  # line 1 is equal


def test_patch_refuses_when_the_file_changed_while_the_card_was_open(gate_env):
    target = gate_env["workspace"] / "todo.txt"
    target.write_text("item\n", encoding="utf-8")
    shown: list[str] = []

    def human(command, description, **_kwargs):
        shown.append(command)
        target.write_text("item\nitem\n", encoding="utf-8")  # another writer adds a match meanwhile
        return "once"

    set_approval_callback(human)
    result = _call("patch", {"path": "todo.txt", "old_string": "item", "new_string": "done", "replace_all": True})
    assert "1 replacement" in shown[0].splitlines()[0]
    assert "changed after this patch was approved" in json.dumps(result)
    assert target.read_text(encoding="utf-8") == "item\nitem\n"


# --- approvals.tools and approvals.scope: all compose into one verdict, at both dispatch funnels -----------------------

_FUNNELS = ["direct", "sequential", "concurrent"]


def _with_tool_policy(rules: str) -> None:
    """Add an ``approvals.tools`` block to the gate config (``scope: all`` stays on)."""
    path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("approvals:\n", f"approvals:\n  tools:\n{rules}", 1),
                    encoding="utf-8")
    hc._LOAD_CONFIG_CACHE.clear()


def _dispatch(funnel: str, name: str, args: dict, call_id: str = "call-1") -> tuple[str, dict | None]:
    """``(result text, tool row)`` from the direct funnel or the agent loop's sequential / concurrent one."""
    if funnel == "direct":
        return json.dumps(_call(name, args, tool_call_id=call_id)), None
    from run_agent import AIAgent

    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    enabled_toolsets=["file"], skip_context_files=True, skip_memory=True)
    call = SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    messages: list[dict] = []
    getattr(agent, f"_execute_tool_calls_{funnel}")(SimpleNamespace(content="", tool_calls=[call]), messages, "gate-task")
    row = next(m for m in reversed(messages) if m.get("role") == "tool")
    return str(row["content"]), row


@pytest.mark.parametrize("funnel", _FUNNELS)
def test_an_ask_rule_and_scope_all_put_one_card(gate_env, funnel):
    _with_tool_policy("    read_file: ask\n")
    human = _Human("once")
    set_approval_callback(human)
    content, _ = _dispatch(funnel, "read_file", {"path": str(gate_env["outside"] / "secret.txt")})
    assert "outside-secret" in content
    assert len(human.prompts) == 1


@pytest.mark.parametrize("funnel", _FUNNELS)
def test_a_deny_rule_refuses_before_any_card(gate_env, funnel):
    _with_tool_policy("    write_file: deny\n")
    human = _Human("once")
    set_approval_callback(human)
    content, _ = _dispatch(funnel, "write_file", {"path": "denied.txt", "content": "x"})
    assert "deny rule" in content and not (gate_env["workspace"] / "denied.txt").exists()
    assert human.prompts == []


def test_an_ask_rule_card_shows_the_change_and_grants_only_these_arguments(gate_env):
    _with_tool_policy("    write_file: ask\n")
    human = _Human("session", "deny")
    set_approval_callback(human)
    assert "error" not in _call("write_file", {"path": "fresh.txt", "content": "line one\n"})
    rows = human.prompts[0][0].splitlines()
    assert "fresh.txt" in rows[0] and "new or empty file" in rows[0] and rows[1] == "line one"
    _call("write_file", {"path": "other.txt", "content": "line two\n"})  # the policy grant is exact-args
    assert len(human.prompts) == 2 and not (gate_env["workspace"] / "other.txt").exists()


def test_an_allow_rule_covers_the_full_scope_card(gate_env):
    _with_tool_policy("    read_file: allow\n")
    human = _Human("deny")
    set_approval_callback(human)
    assert "outside-secret" in json.dumps(_call("read_file", {"path": str(gate_env["outside"] / "secret.txt")}))
    assert human.prompts == []


def test_a_modeless_v4a_patch_is_scoped_by_the_files_it_edits(gate_env):
    human = _Human("session", "deny")
    set_approval_callback(human)
    assert "error" not in _call("patch", {"path": "notes.txt", "old_string": "workspace-notes", "new_string": "edited"})
    target = gate_env["outside"] / "secret.txt"
    body = f"*** Begin Patch\n*** Update File: {target}\n@@\n-outside-secret\n+changed\n*** End Patch\n"
    _call("patch", {"patch": body})  # no ``mode``: the handler reads a V4A body alone
    assert target.read_text(encoding="utf-8") == "outside-secret\n"
    assert len(human.prompts) == 2  # the workspace grant did not cover a file outside it
    assert str(target) in human.prompts[1][0] and "+changed" in human.prompts[1][0]


def test_sessions_sharing_a_tool_call_id_keep_their_own_records_and_plans(gate_env):
    from approval.context import reset_current_observability_context, set_current_observability_context
    from approval.decision_records import pop_record
    from tools.approval_gate.preview import patch_preview, take_planned_sha256

    set_approval_callback(_Human("once"))
    _call("read_file", {"path": str(gate_env["outside"] / "secret.txt")}, tool_call_id="call_0")
    edit = {"path": "notes.txt", "old_string": "workspace-notes", "new_string": "x"}
    token = set_current_observability_context(tool_call_id="call_0")
    try:
        patch_preview(edit, "gate-task")
        other = set_current_session_key("another-session")
        try:
            assert pop_record("read_file", "call_0") is None
            assert take_planned_sha256("notes.txt", "workspace-notes", "x", False) is None
        finally:
            reset_current_session_key(other)
        assert take_planned_sha256("notes.txt", "workspace-notes", "x", False) is not None
    finally:
        reset_current_observability_context(token)
    assert pop_record("read_file", "call_0")["decision"] == "approved"
