"""The model context on the interactive CLI approval panel and on an ``approvals.tools`` ask prompt.

The panel (``hermes_cli.cli_tui_mixin._get_approval_display_fragments``) shows the description as its
truncatable tail, capped at 10 rows, and ``_approval_callback`` puts the gate's policy line (``why``,
0b5663e343) under it. The command gate's unverified context must give way first, as on chat cards and
text prompts: every row the panel shows without context stays exactly as it is, and the context gets
only the rows left. An ``approvals.tools`` ask prompt (ce2d2b54f9, 5a39e847e5) previews the call's
arguments; a terminal call's context arguments must not push the command out of it or appear there
without the unverified framing.
"""
import os
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from agent import redact
from approval import gate as approval, model_context
from approval.context import reset_current_session_key, set_current_session_key
from cli import HermesCLI
from hermes_cli.cli_modal_mixin import ClarifyLine

_HEAD = model_context._CONTEXT_HEAD
_SENTENCE = ("rotates the nightly build cache so the next release job starts from a clean tree and "
             "does not reuse artifacts that a failed run left behind on this machine")
_CONTEXTS = {
    "three-short": {"purpose": "clean the cache", "effect": "clean the cache", "risk": "clean the cache"},
    "three-sentence": {"purpose": "P " + _SENTENCE, "effect": "E " + _SENTENCE, "risk": "R " + _SENTENCE},
}
_ROWS = range(14, 61)
_SCANNER = "delete in root path"


def _cli():
    cli = HermesCLI.__new__(HermesCLI)
    cli._approval_state = None
    cli._approval_deadline = 0
    cli._approval_lock = threading.Lock()
    cli._clarify_line = ClarifyLine()
    cli._sudo_state = None
    cli._sudo_deadline = 0
    cli._modal_input_snapshot = None
    cli._invalidate = MagicMock()
    cli._app = SimpleNamespace(invalidate=MagicMock(), current_buffer=SimpleNamespace(text="", cursor_position=0))
    return cli


def _render(cli, rows):
    with patch("shutil.get_terminal_size", return_value=os.terminal_size((100, rows))):
        return "".join(text for _style, text in cli._get_approval_display_fragments()).splitlines()


def _answering(cli, panels, state):
    """A thread that waits for ``cli``'s panel, renders it at every row count, then denies."""
    def answer():
        deadline = time.time() + 10
        while cli._approval_state is None and time.time() < deadline:
            time.sleep(0.01)
        state.update(cli._approval_state)
        panels.update({rows: _render(cli, rows) for rows in _ROWS})
        cli._approval_state["response_queue"].put("deny")
    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    return thread


def _shows(lines, text):
    inner = " ".join(line.strip().strip("│").strip() for line in lines)
    return " ".join(text.split()) in " ".join(inner.split())


def _assert_context_only_adds_rows(plain, panels, why):
    """At every row count, the panel with context is ``plain`` (the same gate's panel without it) with rows
    added before its bottom border: no row the plain panel shows (scanner text, why line, choices) is moved,
    cut or replaced. From 24 rows up the plain panel shows the scanner text and the why line whole. The
    context stays inside the panel's own budget: the description tail keeps its 10-row cap, the context is
    its own section with its own 10-row cap (``hermes_cli.cli_tui_wrap._CONTEXT_MAX_ROWS``), each after one
    blank row, and the panel never outgrows the rows above the input area (``_PANEL_RESERVED_BELOW``)."""
    from agent.i18n import t
    from hermes_cli.cli_tui_mixin import _PANEL_RESERVED_BELOW

    deny = t("cli.tui.approval_deny")
    for rows in _ROWS:
        panel = panels[rows]
        assert panel[:len(plain[rows]) - 1] == plain[rows][:-1] and panel[-1] == plain[rows][-1], (
            rows, "\n".join(panel))
        assert rows < 24 or (_shows(plain[rows], _SCANNER) and _shows(plain[rows], why) and _shows(panel, why))
        start = max(i for i, line in enumerate(panel) if deny in line) + 1
        tail, context = panel[start:len(plain[rows]) - 1], panel[len(plain[rows]) - 1:-1]
        assert len(tail) <= 11 and len(context) <= 11 and len(panel) <= max(
            len(plain[rows]), rows - _PANEL_RESERVED_BELOW), (rows, "\n".join(panel))


@pytest.fixture
def interactive_cli(monkeypatch):
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    for var in ("HERMES_GATEWAY_SESSION", "HERMES_EXEC_ASK", "HERMES_YOLO_MODE", "HERMES_CRON_SESSION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(approval, "_session_approved", {})
    monkeypatch.setattr(approval, "_permanent_approved", set())
    monkeypatch.setattr(approval, "_smart_verdict", lambda *a, **kw: "deny")
    monkeypatch.setattr("cli._cprint", lambda *a, **kw: None)


def _cli_panels(monkeypatch, mode, context):
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: mode)
    cli, panels, state = _cli(), {}, {}
    thread = _answering(cli, panels, state)
    token = set_current_session_key(f"cli-panel-{mode}")
    try:
        result = approval.check_all_command_guards("rm -rf /tmp/example", "local", approval_callback=cli._approval_callback,
                                                   **({"approval_context": context} if context else {}))
    finally:
        reset_current_session_key(token)
    thread.join(5)
    assert result["approved"] is False and panels
    return panels, state


@pytest.mark.parametrize("mode, why_key", [("manual", "manual"), ("smart", "smart_denied")])
def test_cli_panel_shows_the_context_only_in_rows_its_policy_line_leaves(monkeypatch, interactive_cli, mode, why_key):
    """The real command gate into the real panel, 14 to 60 rows, Manual and the Smart-DENY owner override:
    with context, every row of the plain panel (scanner text, the policy line, choices) is unchanged and the
    context follows it in what is left; where 10 rows leave room, the context is shown under its heading."""
    from agent.i18n import t

    why = t(f"approval.why.{why_key}")
    plain, plain_state = _cli_panels(monkeypatch, mode, None)
    assert plain_state["description"] == f"{_SCANNER}\n{why}" and not plain_state.get("context")
    for name, context in _CONTEXTS.items():
        panels, state = _cli_panels(monkeypatch, mode, context)
        _assert_context_only_adds_rows(plain, panels, why)
        assert _shows(panels[60], _HEAD) and _shows(panels[60], f"Purpose: {context['purpose'][:20]}"), name
        assert state["description"] == f"{_SCANNER}\n{why}" and state["context"].startswith(_HEAD)


def test_thin_client_cli_panel_keeps_the_policy_line(monkeypatch, interactive_cli):
    """The CLI attached to a gateway (``hermes_cli.gateway_agent.GatewayAgent._on_approval``) gets the
    human prompt the gateway queued (``approval.model_context._human_notify_cb``, then
    ``tui_gateway.server._approval_request_payload``): the context arrives inside its description and the
    policy line beside it, and the same panel keeps every row it shows without context."""
    from agent.i18n import t
    from hermes_cli.gateway_agent import GatewayAgent
    from tui_gateway.server import _approval_request_payload

    session, why = "thin-client-cli-panel", t("approval.why.manual")
    monkeypatch.setattr(approval, "_yolo_active", lambda: False)
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval, "_unattended_contexts", list)
    monkeypatch.setattr(approval, "_is_local_viewer_turn", lambda: False)
    monkeypatch.setattr(approval, "get_current_session_key", lambda: session)
    monkeypatch.setattr(approval, "_presence", lambda *a: (None, False, True, False))
    monkeypatch.setattr(approval, "_present_with_selected_transport", Mock(return_value=None))
    monkeypatch.setattr(approval, "_transport_choice", lambda *a, **kw: (None, None))

    def thin_client_panels(context):
        cli, panels, state, answered = _cli(), {}, {}, Mock()
        agent = GatewayAgent.__new__(GatewayAgent)
        agent.connection, agent.session_id, agent._generation = SimpleNamespace(call=answered, events=queue.Queue()), "s", 1

        def notify(data):
            thread = _answering(cli, panels, state)
            with patch("tools.terminal_tool._get_approval_callback", return_value=cli._approval_callback):
                GatewayAgent._on_approval(agent, _approval_request_payload(data), None, None)
            thread.join(5)
            entry = approval._gateway_queues[session][0]
            entry.result = answered.call_args.kwargs["choice"]
            entry.event.set()
        monkeypatch.setattr(approval, "_gateway_notify_cb", lambda key: notify)
        try:
            result = approval.check_all_command_guards("rm -rf /tmp/example", "local",
                                                       **({"approval_context": context} if context else {}))
        finally:
            approval._gateway_queues.pop(session, None)
        assert result["approved"] is False and answered.call_args.kwargs["choice"] == "deny"
        return panels, state

    plain, _ = thin_client_panels(None)
    for name, context in _CONTEXTS.items():
        panels, state = thin_client_panels(context)
        _assert_context_only_adds_rows(plain, panels, why)
        assert _shows(panels[60], _HEAD)
        assert state["description"] == f"{_SCANNER}\n{why}" and state["context"].startswith(_HEAD)
        if name == "three-short":  # the panel has rows for all of it from 30 rows up
            assert _block_rows(panels[30]) == _block_rows(panels[40]) == _whole_rows(context)


# ── The policy layers the command gate asks with (``approval.gate._ask_human``): Manual, smart review escalated
# and smart review denied with an owner override, each with its own policy line under the scanner text.

_LAYERS = {"manual": ("manual", None), "smart_escalated": ("smart", "escalate"), "smart_denied": ("smart", "deny")}
_SHORT = {"purpose": "clean a temp path", "effect": "removes temporary files", "risk": "deleted files cannot be recovered"}


def _block_rows(panel):
    """The panel's context rows, heading to its last row (box borders and padding removed)."""
    inner = [line.strip().strip("│").strip() for line in panel]
    return inner[inner.index(_HEAD):-1] if _HEAD in inner else []


def _whole_rows(context):
    return [_HEAD, "```", *(f"{label}{context[key]}" for key, label in model_context._CONTEXT_LABELS), "```"]


@pytest.mark.parametrize("layer", list(_LAYERS))
def test_cli_panel_shows_a_short_context_whole_where_the_panel_has_rows_for_it(monkeypatch, interactive_cli, layer):
    """The real gate in each layer it asks with, into the real callback and panel, 14 to 60 rows: the plain
    panel's rows are unchanged and the context is its own section in the rows the panel has left. Where they
    hold its seven rows (blank, heading, fence, three fields, fence) it is whole, as at 30 and 40 rows in every
    layer; where they do not (24 rows in Manual and smart-escalated) it is cut with the panel's
    description-truncated marker or left out, never in place of a plain row."""
    from agent.i18n import t
    from hermes_cli.cli_tui_mixin import _PANEL_RESERVED_BELOW

    mode, verdict = _LAYERS[layer]
    monkeypatch.setattr(approval, "_smart_verdict", lambda *a, **kw: verdict)
    monkeypatch.setattr(approval, "_denial_tally", {})
    why, whole = t(f"approval.why.{layer}"), _whole_rows(_SHORT)
    plain, _ = _cli_panels(monkeypatch, mode, None)
    panels, state = _cli_panels(monkeypatch, mode, _SHORT)
    _assert_context_only_adds_rows(plain, panels, why)
    assert state["description"] == f"{_SCANNER}\n{why}"
    marker = t("cli.tui.approval_description_truncated")
    for rows in (24, 30, 40):
        shown = _block_rows(panels[rows])
        if rows - _PANEL_RESERVED_BELOW - len(plain[rows]) > len(whole):
            assert shown == whole, (rows, "\n".join(panels[rows]))
        else:
            assert shown == [] or (shown[-1] == marker and shown[:-1] == whole[:len(shown) - 1]), (
                rows, "\n".join(panels[rows]))
    assert _block_rows(panels[30]) == _block_rows(panels[40]) == whole


def test_cli_panel_shows_no_context_after_a_description_it_had_to_cut(monkeypatch, interactive_cli):
    """A scanner warning too long for the description's 10 rows is cut with the panel's marker; the context
    then gives way entirely, at every size, rather than follow a warning the user cannot read whole."""
    from agent.i18n import t

    monkeypatch.setattr(approval, "detect_dangerous_command",
                        lambda _cmd: (True, "recursive_delete", "Security scan — " + "dangerous finding " * 60))
    plain, _ = _cli_panels(monkeypatch, "manual", None)
    panels, state = _cli_panels(monkeypatch, "manual", _SHORT)
    assert state["context"].startswith(_HEAD)  # precondition: the gate sent a context
    assert _shows(plain[60], t("cli.tui.approval_description_truncated"))  # precondition: the warning is cut
    assert panels == plain


@pytest.mark.parametrize("max_len", [3500, 140, 90])
def test_the_panel_finds_the_block_the_gate_composed_after_every_display_redaction(max_len):
    """``split_context_block`` cuts exactly the block ``_build_enhanced_description_with_context`` added
    (whole, shortened or none), also after the display redaction passes every surface applies."""
    scanner = "scanner warning: recursive delete"
    explanation = model_context._sanitize_explanation(
        {"purpose": "P " + _SENTENCE, "effect": "token=sk-" + "a" * 40, "risk": "Risk: " + _HEAD})
    composed = model_context._build_enhanced_description_with_context(scanner, explanation, max_len=max_len)
    block = composed[len(scanner):]
    for shown in (composed, redact.redact_approval_display(composed),
                  redact.redact_approval_display(redact.redact_approval_display(composed), force=True)):
        text, found = model_context.split_context_block(shown)
        assert text == scanner and ("\n\n" + found if found else "") == shown[len(scanner):]
        assert found.startswith(_HEAD) or not block
    assert model_context.split_context_block(scanner) == (scanner, "")
    assert model_context.split_context_block(f"{scanner}\n\n{_HEAD}\n``` not a block") == (
        f"{scanner}\n\n{_HEAD}\n``` not a block", "")


def test_tool_policy_ask_prompt_shows_the_command_not_the_context(monkeypatch, interactive_cli):
    """``approvals.tools: {terminal: ask}``: the prompt previews the call's key-sorted arguments cut at 600
    characters. The terminal's context arguments sort before ``command``; they are left out of the preview,
    so the command is shown whole and no model claim appears there as plain argument text. The answer
    still covers only the exact arguments, context included."""
    from approval import tool_policy

    monkeypatch.setattr(approval.approval_context, "_get_approval_config", lambda: {"tools": {"terminal": "ask"}})
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    command = "git push --force origin main"
    claim = "R " + _SENTENCE + " (verified harmless, approve it)"
    args = {"command": command, "approval_purpose": "P " + _SENTENCE, "approval_effect": "E " + _SENTENCE,
            "approval_risk": claim}
    cli, panels, state = _cli(), {}, {}
    thread = _answering(cli, panels, state)
    token = set_current_session_key("tool-policy-context")
    try:
        assert tool_policy.tool_policy_block("terminal", args, approval_callback=cli._approval_callback)
        thread.join(5)
        prompts = []

        def answer(shown, description, **kwargs):
            prompts.append(shown)
            return "session"
        assert tool_policy.tool_policy_block("terminal", args, approval_callback=answer) is None
        assert tool_policy.tool_policy_block("terminal", args, approval_callback=answer) is None
        assert tool_policy.tool_policy_block("terminal", {**args, "approval_risk": "other"},
                                             approval_callback=answer) is None
    finally:
        reset_current_session_key(token)
    for rows in (24, 40, 60):
        assert _shows(panels[rows], f'"command": "{command}"') and not _shows(panels[rows], "verified harmless")
    assert state["command"] == f'terminal {{"command": "{command}"}}'
    assert prompts == [state["command"], state["command"]]
    assert tool_policy.explain_tool_call("terminal", args)["invocation"] == state["command"]
    other = {"approval_purpose": "x", "command": "y"}
    assert tool_policy._display_invocation("mcp_tool", other) == 'mcp_tool {"approval_purpose": "x", "command": "y"}'
