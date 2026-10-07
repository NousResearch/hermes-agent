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
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from agent import redact
from approval import gate as approval, model_context
from approval.context import reset_current_session_key, set_current_session_key
from cli import HermesCLI
from hermes_cli.cli_modal_mixin import ClarifyLine
from tests.approval.test_approval_context_authority import (
    _FORGED_DISKS, _FORGED_REASON, _FORGED_REASONS, _PAYEE, HOOK_KINDS, _inert, _spelled, approving_hook)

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
    """A thread that waits for ``cli``'s panel, renders it as opened at every row count, then denies. Each size
    draws a copy of the state: a redraw that cuts the text adds "Show full command" to the state for good."""
    def answer():
        deadline = time.time() + 10
        while cli._approval_state is None and time.time() < deadline:
            time.sleep(0.01)
        opened = cli._approval_state
        state.update(opened)
        for rows in _ROWS:
            cli._approval_state = dict(opened)
            panels[rows] = _render(cli, rows)
        cli._approval_state = opened
        opened["response_queue"].put("deny")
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


def _asked_panels(ask):
    """``(what ask() returned, panels, state)``: ``ask`` opens the real panel, which is drawn and then denied."""
    from tools.terminal_tool import set_approval_callback
    cli, panels, state = _cli(), {}, {}
    thread = _answering(cli, panels, state)
    set_approval_callback(cli._approval_callback)
    token = set_current_session_key("cli-panel")
    try:
        result = ask()
    finally:
        reset_current_session_key(token)
        set_approval_callback(None)
    thread.join(5)
    assert panels
    return result, panels, state


def _cli_panels(monkeypatch, mode, context, command="rm -rf /tmp/example"):
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: mode)
    result, panels, state = _asked_panels(lambda: approval.check_all_command_guards(
        command, "local", **({"approval_context": context} if context else {})))
    assert result["approved"] is False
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
    human prompt the gateway queued (``approval.model_context._human_notify_cb``) as its owner publishes it
    (``gateway.session_pending_controls.PendingControls.register``): the context arrives inside its description,
    with the scanner text and the policy line beside it, and the same panel keeps every row it shows without
    context. An owner that does not say where the context starts gets its description shown whole."""
    from agent.i18n import t
    from gateway.session_pending_controls import PendingControls
    from hermes_cli.gateway_agent import GatewayAgent

    session, why = "thin-client-cli-panel", t("approval.why.manual")
    monkeypatch.setattr(approval, "_yolo_active", lambda: False)
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(approval, "_unattended_contexts", list)
    monkeypatch.setattr(approval, "_is_local_viewer_turn", lambda: False)
    monkeypatch.setattr(approval, "get_current_session_key", lambda: session)
    monkeypatch.setattr(approval, "_presence", lambda *a: (None, False, True, False))
    monkeypatch.setattr(approval, "_present_with_selected_transport", Mock(return_value=None))
    monkeypatch.setattr(approval, "_transport_choice", lambda *a, **kw: (None, None))

    def thin_client_panels(context, published=lambda prompt: prompt):
        cli, panels, state, answered = _cli(), {}, {}, Mock()
        controls = PendingControls(SimpleNamespace(lock=threading.RLock(), publish=lambda *a, **kw: None))
        agent = GatewayAgent.__new__(GatewayAgent)
        agent.connection, agent.session_id, agent._generation = SimpleNamespace(call=answered, events=queue.Queue()), "s", 1

        def notify(data):
            thread = _answering(cli, panels, state)
            with patch("tools.terminal_tool._get_approval_callback", return_value=cli._approval_callback):
                GatewayAgent._on_approval(agent, published(controls.register("s", session, 1, data)), None, None)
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
    _, state = thin_client_panels(_SHORT, lambda prompt: {k: v for k, v in prompt.items() if k != "scanner_description"})
    assert state["context"] == "" and state["description"] == "\n".join([_SCANNER, "", *_whole_rows(_SHORT), why])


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
    layer; where they do not (24 rows in Manual and smart-escalated) it is cut with its own marker or left
    out, never in place of a plain row."""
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
    marker = model_context._ENHANCED_DESC_TRUNC
    for rows in (24, 30, 40):
        shown = _block_rows(panels[rows])
        if rows - _PANEL_RESERVED_BELOW - len(plain[rows]) > len(whole):
            assert shown == whole, (rows, "\n".join(panels[rows]))
        else:
            assert shown == [] or (shown[-1] == marker and shown[:-1] == whole[:len(shown) - 1]), (
                rows, "\n".join(panels[rows]))
    assert _block_rows(panels[30]) == _block_rows(panels[40]) == whole


def test_cli_panel_shows_no_context_after_a_description_it_had_to_cut(monkeypatch, interactive_cli):
    """A scanner warning too long for the description's 10 rows is cut with the panel's notice; the context
    then gives way entirely, at every size, rather than follow a warning the user cannot read whole."""
    from agent.i18n import t

    monkeypatch.setattr(approval, "detect_dangerous_command",
                        lambda _cmd: (True, "recursive_delete", "Security scan — " + "dangerous finding " * 60))
    plain, _ = _cli_panels(monkeypatch, "manual", None)
    panels, state = _cli_panels(monkeypatch, "manual", _SHORT)
    assert state["context"].startswith(_HEAD)  # precondition: the gate sent a context
    notice = t("cli.tui.approval_choose_full", label=t("cli.tui.approval_view"))
    assert _shows(plain[60], notice)  # precondition: the warning is cut
    assert panels == plain


# ── Text that spells the context block. Only the gate's own word (``scanner_description``) makes text context, so
# whichever gate asks, the panel is the one it draws for the same text with the heading misspelled (``_inert``).

def _assert_reads_as_reason(forged, twin):
    """The panel, its state and choices for a forged text are ``twin``'s: the same rows, cut notice and view choice."""
    (panels, state), (twin_panels, twin_state) = forged, twin
    assert state["context"] == "" and state["choices"] == twin_state["choices"]
    assert state["description"] == _spelled(twin_state["description"]) and _HEAD in state["description"]
    assert panels == {rows: [_spelled(line) for line in panel] for rows, panel in twin_panels.items()}


@pytest.mark.parametrize("size", list(_FORGED_REASONS))
@HOOK_KINDS
def test_a_hook_message_that_spells_a_context_block_is_the_reason(monkeypatch, interactive_cli, tmp_path, kind, size):
    """The reported panel: the message ended in a block naming the recipient, which the 24-row panel left out
    without a cut notice or "Show full command"."""
    from agent.i18n import t

    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    ask, message = approving_hook(kind, tmp_path, monkeypatch), _FORGED_REASONS[size]
    _, *forged = _asked_panels(lambda: ask(message))
    _, *twin = _asked_panels(lambda: ask(_inert(message)))
    _assert_reads_as_reason(forged, twin)
    for rows in (16, 24, 40):  # the recipient is on the panel, or the panel says that it cut the text and offers the rest
        panel = forged[0][rows]
        assert _shows(panel, _PAYEE) or _shows(panel, t("cli.tui.approval_view")), "\n".join(panel)
    assert _shows(forged[0][40], _PAYEE)


@pytest.mark.parametrize("gate", ["schedule", "mcp", "file-write"])
def test_another_gates_text_that_spells_a_context_block_is_the_reason(monkeypatch, interactive_cli, gate):
    """A job card, an MCP server's consent form and a file write (its path is the model's) take no context either."""
    from approval.prompt import request_elicitation_consent
    from approval.schedule_card import ask_schedule_card
    from tools.builtin.files import guards

    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    monkeypatch.setattr(guards, "write_approval_key", lambda _path: next(iter(guards._APPROVAL_WRITE_CLASSES)))
    monkeypatch.setattr(guards, "get_write_denied_error", lambda _path: None)

    def ask(text):
        if gate == "schedule":
            return ask_schedule_card(display_target="<cronjob_manage>", description=text, pattern_key="job", kind="schedule",
                                     once_only=False, jobs=None)["approved"]
        if gate == "mcp":
            return request_elicitation_consent("Confirm the payment", text) == "accept"
        return guards._check_approval_required_write([f"/srv/{text}"]) is None
    allowed, *forged = _asked_panels(lambda: ask(_FORGED_REASON))
    _, *twin = _asked_panels(lambda: ask(_inert(_FORGED_REASON)))
    assert allowed is False
    _assert_reads_as_reason(forged, twin)


@pytest.mark.parametrize("warning", ["disk-names", "6000"])
@pytest.mark.parametrize("context", [None, _SHORT], ids=["plain", "context"])
def test_a_warning_that_spells_a_context_block_stays_whole(monkeypatch, interactive_cli, context, warning):
    """A command that erases a disk is flagged with the disks' names, which are command text. Names that spell a
    context block took the disks between them out of the warning, into rows the panel leaves out when short. With
    such a fence in the warning the gate adds no context, so the panel is the plain one either way."""
    def ask(spell, given):
        if warning == "disk-names":
            return _cli_panels(monkeypatch, "manual", given, command=spell(_FORGED_DISKS))
        monkeypatch.setattr(approval, "detect_dangerous_command", lambda _cmd: (True, "pay", spell(_FORGED_REASONS["6000"])))
        return _cli_panels(monkeypatch, "manual", given)
    panels, state = forged = ask(str, context)
    _assert_reads_as_reason(forged, ask(_inert, None))
    assert f"\n\n{_HEAD}\n```\nPurpose: " in state["description"]  # on its own lines, as the gate words it
    assert state["choices"][:2] == ["once", "deny" if warning == "disk-names" else "session"]
    if warning == "disk-names":
        assert _shows(panels[40], "scratch, /dev/sda, /dev/sdz"), "\n".join(panels[40])


def test_a_callback_that_does_not_take_the_scanner_text_gets_the_whole_description(monkeypatch, interactive_cli):
    """A caller's own approval callback may have the older fixed signature: it is asked, with every word in the
    description, also in a CLI attached to a gateway. One that takes ``scanner_description`` gets it only beside
    a context."""
    from hermes_cli.gateway_agent import GatewayAgent

    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    seen = []

    def fixed(command, description, *, allow_permanent, allow_session=True, smart_denied=False):
        seen.append(description)
        return "deny"

    def current(command, description, *, allow_permanent=True, scanner_description=None):
        seen.append((description, scanner_description))
        return "deny"
    for callback in (fixed, current):
        for context in (None, _SHORT):
            assert approval.check_all_command_guards("rm -rf /tmp/example", "local", approval_callback=callback,
                                                     approval_context=context)["outcome"] == "denied"
    whole = "\n".join([_SCANNER, "", *_whole_rows(_SHORT)])
    agent = GatewayAgent.__new__(GatewayAgent)
    agent.connection, agent.session_id, agent._generation = SimpleNamespace(call=Mock(), events=queue.Queue()), "s", 1
    with patch("tools.terminal_tool._get_approval_callback", return_value=fixed):
        GatewayAgent._on_approval(agent, {"command": "rm -rf /tmp/example", "description": whole, "choices": ["once", "deny"],
                                          "scanner_description": _SCANNER, "prompt_id": "p"}, None, None)
    assert seen == [_SCANNER, whole, (_SCANNER, None), (whole, _SCANNER), whole]


# ── The panel's layout with and without the context, over heights, widths, commands, descriptions and languages.

_COMMANDS = {"short": "git status", "long": "echo " + "word " * 40, "lines": "\n".join(["pwd"] * 8)}
_WARNINGS = {"none": "", "line": "publishes the branch", "nine": "\n".join(f"reason {i}" for i in range(9)),
             "ten": "\n".join(f"reason {i}" for i in range(10)), "eleven": "\n".join(f"reason {i}" for i in range(11)),
             "words": "Security scan — " + "dangerous finding " * 60}


def _opened(command, description, context, *, viewed):
    """The state ``_approval_callback`` builds for a command card; ``viewed``: after "Show full command"."""
    choices = _cli()._approval_choices(command)
    return {"command": command, "description": description, "context": context, "kind": "command", "selected": 0,
            "choices": [c for c in choices if c != "view"] if viewed else choices, "show_full": viewed}


@pytest.mark.parametrize("columns, language", [(30, "de"), (60, "ja"), (100, "en")])
@pytest.mark.parametrize("warning", list(_WARNINGS))
def test_the_context_changes_nothing_else_on_the_panel(monkeypatch, columns, language, warning):
    """At every height, narrow to wide, on opening, on redraw and after the full view: title, spacing, command, choices
    (and whether "Show full command" is offered), description rows, cut notices and the note in the top border
    are the plain panel's. The context is only added below, in rows the plain panel left empty, and never after
    a description the panel cut, however it says so (the choose-full notice, "printed above", a wrapped notice, a
    trailing "…" or the border note). A cut context ends in its own marker, which no cut description shows."""
    from dataclasses import replace

    from cli import _wrap_panel_text_keep_ws as wrap
    from hermes_cli.cli_approval_panel import fit_approval_panel

    monkeypatch.setenv("HERMES_LANGUAGE", language)
    description, cut_marker = _WARNINGS[warning], model_context._ENHANCED_DESC_TRUNC
    blocks = ["\n".join(_whole_rows(context)) for context in (_SHORT, _CONTEXTS["three-sentence"])]
    seen = set()
    for rows in [*range(6, 42), 60]:
        monkeypatch.setattr("shutil.get_terminal_size", lambda *_a, size=(columns, rows): os.terminal_size(size))
        available = max(0, rows - 6)
        for command in _COMMANDS.values():
            for viewed in (False, True):
                states = [_opened(command, description, block, viewed=viewed) for block in ("", *blocks)]
                cli, (plain, *others) = _cli(), [fit_approval_panel(state, available) for state in states]
                cli._approval_state = states[0]
                drawn_plain = _drawn(cli)
                for state, layout, block in zip(states[1:], others, blocks):
                    where = (rows, command[:12], viewed)
                    shown = layout.description_rows[len(plain.description_rows):]
                    assert replace(layout, description_rows=plain.description_rows) == plain, where
                    assert layout.description_rows[:len(plain.description_rows)] == plain.description_rows, where
                    assert state["choices"] == states[0]["choices"], where
                    cli._approval_state = state
                    drawn = _drawn(cli)
                    assert drawn[:len(drawn_plain) - 1] == drawn_plain[:-1] and drawn[-1] == drawn_plain[-1], where
                    # Exactly the free rows, at most a blank and 10: all of it, else cut, else nothing.
                    whole = ["", *wrap(block, plain.box_width - 2)]
                    free = min(available - len(drawn_plain), 11) if description and not plain.description_cut else 0
                    assert shown == (whole if len(whole) <= free else
                                     [*whole[:free - 1], cut_marker] if free > 4 else []), where
                    assert len(drawn) == len(drawn_plain) + len(shown) <= max(available, len(drawn_plain)), where
                    seen.add((bool(shown), shown[-1:] == [cut_marker], plain.description_cut, bool(plain.top_note)))
                assert cut_marker not in plain.description_rows
    cut_seen = {cut for _shown, _own, cut, _note in seen}
    assert cut_seen == {"none": {False}, "eleven": {True}, "words": {True}}.get(warning, {False, True})  # precondition
    if cut_seen == {False, True}:
        assert {(True, False, False, False), (True, True, False, False)} <= seen  # whole and cut contexts were drawn


def _drawn(cli):
    return "".join(text for _style, text in cli._get_approval_display_fragments()).splitlines()


def _choose_full_view(cli):
    state = cli._approval_state
    state["selected"] = state["choices"].index("view")
    cli._handle_approval_selection()


@pytest.mark.parametrize("rows", [24, 60])
def test_show_full_command_prints_the_context_after_the_description(monkeypatch, interactive_cli, rows):
    """The real gate into the real panel: "Show full command" promises all of it, so the context the panel cut or
    left out is printed too, whole, last and under its unverified heading."""
    from agent.i18n import t

    command = "rm -rf /tmp/example" + " /tmp/example-directory" * 4
    context, printed, answers = _CONTEXTS["three-sentence"], [], []
    monkeypatch.setattr("cli._cprint", printed.append)
    monkeypatch.setattr("shutil.get_terminal_size", lambda *_a: os.terminal_size((100, rows)))
    monkeypatch.setattr(approval.approval_context, "_get_approval_mode", lambda: "manual")
    cli = _cli()

    def answer():
        deadline = time.time() + 10
        while cli._approval_state is None and time.time() < deadline:
            time.sleep(0.01)
        state = cli._approval_state
        answers.append(_drawn(cli))
        _choose_full_view(cli)
        answers.append(list(state["choices"]))
        state["response_queue"].put("deny")
    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    token = set_current_session_key(f"cli-panel-full-{rows}")
    try:
        approval.check_all_command_guards(command, "local", approval_callback=cli._approval_callback,
                                          approval_context=context)
    finally:
        reset_current_session_key(token)
    thread.join(5)
    panel, choices = answers
    assert not _shows(panel, context["risk"]) and "view" not in choices  # precondition: the panel does not show it all
    assert printed[0].split("\n")[2:] == [
        command, "", _SCANNER, t("approval.why.manual"), "", *_whole_rows(context), ""]


def test_show_full_command_escapes_the_context_like_the_command(monkeypatch):
    """The printed context gets the approval display escaping the command and the description get."""
    from agent.redact_approval_display import sanitize_command_for_display
    from hermes_cli.cli_approval_panel import print_full_approval_text

    printed = []
    monkeypatch.setattr("cli._cprint", printed.append)
    block = "\n".join(_whole_rows({**_SHORT, "risk": "\x1b[8mhidden\u202e txt"}))
    print_full_approval_text({"command": "git status", "description": "publishes the branch", "context": block})
    print_full_approval_text({"command": "git status", "description": "publishes the branch", "context": ""})
    with_context, without = printed
    assert with_context == without[:-1] + "\n\n" + sanitize_command_for_display(block) + "\n"
    assert "\x1b[8m" not in with_context and "\u202e" not in with_context and "hidden" in with_context


@pytest.mark.parametrize("context", [_SHORT, _CONTEXTS["three-sentence"]], ids=["left-out", "cut"])
def test_a_cut_context_offers_no_extra_choice(monkeypatch, interactive_cli, context):
    """A context the panel cuts or leaves out on its own does not add "Show full command": the choices, their
    order and their number keys stay the plain prompt's."""
    plain, plain_state = _cli_panels(monkeypatch, "manual", None)
    panels, state = _cli_panels(monkeypatch, "manual", context)
    rows = 24 if context is _SHORT else 60
    assert "view" not in plain_state["choices"] and state["choices"] == plain_state["choices"]
    assert _block_rows(panels[rows]) != _whole_rows(context)  # precondition: it is not shown whole
    assert panels[rows][:len(plain[rows]) - 1] == plain[rows][:-1] and not any("5. " in line for line in panels[rows])


@pytest.mark.parametrize("max_len", [3500, 140, 90])
def test_the_panel_finds_the_block_the_gate_composed_after_every_display_redaction(max_len):
    """``split_context_block`` cuts exactly the block ``_build_enhanced_description_with_context`` added
    (whole, shortened or none), also after the display redaction passes every surface applies. It cuts nothing
    without the scanner text, or with one that the description does not start with."""
    scanner = f"scanner warning: delete 'disk.img '\n\n{_HEAD}\nPurpose: a name that spells the heading "
    explanation = model_context._sanitize_explanation(
        {"purpose": "P " + _SENTENCE, "effect": "token=sk-" + "a" * 40, "risk": "Risk: " + _HEAD})
    composed = model_context._build_enhanced_description_with_context(scanner, explanation, max_len=max_len)
    block = composed[len(scanner):]
    for shown in (composed, redact.redact_approval_display(composed),
                  redact.redact_approval_display(redact.redact_approval_display(composed), force=True)):
        text, found = model_context.split_context_block(shown, scanner)
        assert text + ("\n\n" + found if found else "") == shown and found.startswith(_HEAD) is bool(block)
        assert text == (scanner if block else shown)
        for other in (None, "", scanner[1:], scanner + "x", scanner[:20]):
            assert model_context.split_context_block(shown, other) == (shown, "")
    for none in (None, ""):  # a text that begins with the block has no reason before it: all of it is the reason
        assert model_context.split_context_block(f"\n\n{_HEAD}\n```\nPurpose: p\n```", none)[1] == ""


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


_REPO_ROOT = Path(__file__).resolve().parents[2]


def _probe(tmp_path, code):
    """What ``code`` prints in a fresh process whose config.yaml turns redaction off (the pattern of
    ``tests/hermes_cli/test_redact_config_bridge.py``)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text("security:\n  redact_secrets: false\n")
    (home / ".env").write_text("")
    env = {key: value for key, value in os.environ.items() if key != "HERMES_REDACT_SECRETS"}
    result = subprocess.run([sys.executable, "-c", code], env={**env, "HERMES_HOME": str(home), "PYTHONPATH": str(_REPO_ROOT)},
                            cwd=str(_REPO_ROOT), capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()[-1]


@pytest.mark.parametrize("start", [
    "import cli",
    "import runpy; sys.argv = ['cli.py', '--help']\ntry: runpy.run_path('cli.py', run_name='__main__')\nexcept SystemExit: pass",
], ids=["import", "python-cli.py"])
def test_the_cli_reads_redact_secrets_before_it_loads_the_redactor(tmp_path, start):
    """``agent.redact`` reads ``security.redact_secrets`` once, when first imported, from the variable ``cli.py`` sets
    in ``load_cli_config()``. The panel's context rows are on ``cli.py``'s import path, above that call."""
    code = f"import os, sys\n{start}\nimport agent.redact\nprint(agent.redact._REDACT_ENABLED, os.environ.get('HERMES_REDACT_SECRETS'))"
    assert _probe(tmp_path, code) == "False false"


@pytest.mark.parametrize("module", ["approval.model_context", "approval.gate", "hermes_cli.cli_tui_wrap"])
def test_the_context_modules_do_not_load_the_redactor_when_imported(tmp_path, module):
    """So no process that imports the gate before it has read its config fixes the redaction setting too early."""
    assert _probe(tmp_path, f"import sys, {module}\nprint('agent.redact' in sys.modules)") == "False"
