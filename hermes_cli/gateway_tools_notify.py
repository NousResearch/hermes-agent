"""Background-process notification turns the gateway admits for this CLI's session (W11).

On main the classic CLI drained ``terminal_backends.process_registry`` itself, queued a
``ProcessNotificationBatch`` into ``_pending_input`` and ran the ``[IMPORTANT: Background process
...]`` turn. Over the session authority the process runs in the gateway: the gateway drains the
completion, admits the notification turn (``authority.admit_automation``) and runs it. The CLI
neither drains the registry nor claims delivery (IPS-086) — it only watches its session's stream.

The claim's ``message.start`` carries the admission's async-result card (``display_kind`` /
``display_text`` / model ``text``; ``gateway.session_automation.admission_display``). The idle tick
turns it into main's ``TimelineNotification``, so main's input path paints the same ``◈ Background
Process Finished: ...`` header, and ``GatewayAgent.run_conversation`` pumps that already-admitted
turn (no ``prompt.submit``) through the same callbacks as a typed turn.

A turn another surface sent into the same session (Desktop, the TUI, another terminal) is not this
viewer's to run, but its frames reach this stream too: ``viewer_turn_event`` turns them into
``ViewerTurnEvent``s that ``paint_viewer_turn`` shows under a ``── continued on Desktop ──`` line,
wherever this viewer reads the stream (the idle tick, a turn's leftover drain, a pump waiting behind
that turn). Display only: the model's history is the gateway's and already has the turn.
"""
from __future__ import annotations

import queue
import time
from dataclasses import dataclass, field
from typing import Literal


def gateway_store(cli):
    """The CLI's gateway session store, or None (a test double / an unavailable store)."""
    from hermes_cli.gateway_session_store import GatewaySessionStore
    store = getattr(cli, "_session_db", None)
    return store if isinstance(store, GatewaySessionStore) else None


def _card(params):
    payload = params.get("payload")
    if not isinstance(payload, dict):
        return None
    kind, display, text = payload.get("display_kind"), payload.get("display_text"), payload.get("text")
    if not kind or not isinstance(display, str) or not display.strip() or not isinstance(text, str) or not text:
        return None
    return payload


def queue_admitted_turn(cli, store) -> None:
    """Idle tick: find a gateway-admitted notification turn's ``message.start`` for this session and
    queue main's ``TimelineNotification`` for it. Frames before it are the between-turn leftovers
    ``run_conversation`` would discard anyway; frames after it stay queued for the pump."""
    from agent.completion_notices.rendering import TimelineNotification
    from hermes_cli.gateway_remote_turns import reattach_idle, recover_history
    connection, session_id = store.connection, getattr(cli, "session_id", None)
    state = connection.state(session_id)
    if _adoption_waiting(cli, state):
        return  # an adopted /queue turn is waiting for the input loop: its frames stay queued for its pump
    state.admitted_turn = None  # a header queued earlier whose turn never ran is stale now
    events = connection.events
    while True:
        try:
            frame = events.get_nowait()
        except queue.Empty:
            if (connection.closed or state.gaps != state.attached_gaps) and not reattach_idle(store, state):
                return
            recover_history(store, state)
            recover_queued(cli, store)
            return
        if isinstance(frame, Exception):
            from hermes_cli.gateway_connection import lost_before
            if lost_before(frame, getattr(connection, "epoch", None)):
                continue  # a connection a reconnect already replaced
            if not reattach_idle(store, state):
                events.put(frame)
                return
            continue
        params = frame.get("params") if isinstance(frame, dict) else None
        if not isinstance(params, dict) or params.get("session_id") != session_id:
            continue
        if params.get("type") in ("review.summary", "plugin.card"):
            # The background review (/refine, the post-turn review) reports after its turn settled; a
            # plugin's card is a note between turns. Both print as main's status line.
            from hermes_cli.gateway_agent import review_summary_line
            line = review_summary_line(params.get("payload"))
            if line:
                cli._agent_status_print(line)
            continue
        event = viewer_turn_event(state, params)
        if event is not None:
            paint_viewer_turn(cli, event)
            continue
        if params.get("type") != "message.start" or not params.get("admission_id"):
            continue
        if params["admission_id"] in state.painted_admissions:
            continue
        remember_remote_input(state, params)
        queued_text = state.queued_inputs.get(params["admission_id"])
        if queued_text is not None:
            # A ``/queue`` prompt this viewer admitted (#134889 N5): the owner runs it now, and main's
            # input path paints and pumps it as a typed turn. Literal: it is a prompt, never a command.
            # Adopted by admission id (the item carries it), never by text: the input path may rewrite
            # the text, and a second ``prompt.submit`` would run the prompt twice.
            from cli import _SeededQueryMessage
            _adopt(cli, state, {"admission_id": params["admission_id"],
                                "execution_generation": params.get("execution_generation")}, queued_text)
            return
        card = _card(params)
        if card is None:
            continue
        state.admitted_turn = {"admission_id": params["admission_id"], "text": card["text"],
                               "execution_generation": params.get("execution_generation")}
        _put_first(cli._pending_input, TimelineNotification(
            card["text"], card["display_text"], card["display_kind"],
            card.get("notification_category") or "result"))
        return


def _adopt(cli, state, adopted, text):
    from cli import _SeededQueryMessage
    state.missed.discard(adopted["admission_id"])
    state.adopted[adopted["admission_id"]] = adopted
    _put_first(cli._pending_input, _SeededQueryMessage(text, admission_id=adopted["admission_id"]))


def _adoption_waiting(cli, state) -> bool:
    """An adopted item is still in ``_pending_input`` (one ``/queue clear`` dropped is forgotten)."""
    if not state.adopted:
        return False
    pending = getattr(cli, "_pending_input", None)
    if pending is None:
        return False
    with pending.mutex:
        waiting = {getattr(item, "admission_id", None) for item in pending.queue}
    waiting.add(state.armed_admission)  # taken by the input loop, its run_conversation not started yet
    for admission in [a for a in state.adopted if a not in waiting]:
        state.adopted.pop(admission, None)
    return bool(state.adopted)


_NEVER_RAN = {"cancelled", "rejected"}


def recover_queued(cli, store) -> None:
    """Idle tick, after the stream had no ``message.start`` for them: this viewer's ``/queue``
    admissions the owner started or settled without this viewer painting the turn (a local turn's
    drain or pump dropped the start, or it ran across a reconnect, which replays no frames). Read on
    a new published pending list or a dropped start only, never every tick.

    Still running: adopted and pumped live, its reply completed from the receipt (``recovered``).
    Settled: adopted with its saved result, painted without a pump. One that never ran (cancelled,
    rejected) is forgotten: the only point where ``queued_inputs`` drops a row unpainted.
    """
    from hermes_cli.gateway_client import GatewayClientError
    state = store.connection.state(getattr(cli, "session_id", None))
    if not state.queued_inputs or (state.recovered_seq == state.pending_seq and not state.missed):
        return
    state.recovered_seq = state.pending_seq
    listed = {row.get("admission_id"): row.get("status") for row in state.pending or () if isinstance(row, dict)}
    for admission, text in list(state.queued_inputs.items()):
        if admission in state.adopted or (admission not in state.missed and listed.get(admission) == "queued"):
            continue
        try:
            receipt = store.call("prompt.receipt", session_id=cli.session_id, admission_id=admission,
                                 include_result=True) or {}
        except GatewayClientError:
            state.recovered_seq = -1  # unread: try again on the next tick
            continue
        status = receipt.get("status")
        if status == "queued":
            state.missed.discard(admission)
            continue
        if status == "terminal" and receipt.get("outcome") in _NEVER_RAN:
            state.queued_inputs.pop(admission, None)
            state.missed.discard(admission)
            continue
        if status not in ("started", "terminal"):
            # unknown: the owner resolves it (``/discard`` or recovery settles it terminal, and the next
            # read forgets or paints it). Until then it stays here and is re-read once per new pending
            # list, never every tick; the row is rare and the read is one receipt.
            continue
        adopted = {"admission_id": admission, "execution_generation": receipt.get("execution_generation"),
                   "recovered": True}
        if status == "terminal":
            adopted["receipt"] = receipt
        _adopt(cli, state, adopted, text)
        return  # one turn at a time: the next one is recovered after this one ran


def missed_start(state, params) -> None:
    """A frame dropped outside its turn: a ``/queue`` admission's ``message.start`` is remembered so
    the idle tick paints that turn from its receipt instead of losing it."""
    remember_remote_input(state, params)
    if params.get("type") == "message.start" and params.get("admission_id") in state.queued_inputs:
        state.missed.add(params["admission_id"])


def remember_remote_input(state, params) -> None:
    from hermes_cli.gateway_remote_turns import remember_input
    admission = params.get("admission_id")
    if params.get("type") != "message.start" or not admission or admission in state.painted_admissions:
        return
    payload = params.get("payload") or {}
    public_input = payload.get("input")
    remember_input(state, admission, public_input)


def _put_first(pending, item):
    """Ahead of anything already queued: the gateway is running this turn NOW (typed inputs the
    post-turn path re-queued are admitted behind it), and a typed turn run first would drop it."""
    with pending.mutex:
        pending.queue.appendleft(item)
        pending.unfinished_tasks += 1
        pending.not_empty.notify()


def arm_adopted(cli, item) -> None:
    """The input loop took ``item``: when it is an adopted ``/queue`` admission, the next
    ``run_conversation`` pumps exactly that admission (``take_admitted_turn``)."""
    admission = getattr(item, "admission_id", None)
    store = gateway_store(cli) if admission else None
    if store is not None:
        store.connection.state(getattr(cli, "session_id", None)).armed_admission = admission


def take_admitted_turn(agent, text):
    """The admitted turn ``run_conversation(text)`` replays instead of submitting; None (and the
    stale notification adoption dropped) for any other turn. A ``/queue`` admission is matched by the
    id ``arm_adopted`` recorded, a notification turn by its model text."""
    state = agent._state()
    armed, state.armed_admission = getattr(state, "armed_admission", None), None
    adopted = state.adopted.pop(armed, None) if armed else None
    if adopted is not None:
        return adopted
    adopted = getattr(state, "admitted_turn", None)
    state.admitted_turn = None
    if not adopted or adopted.get("text") != text:
        return None
    return adopted


@dataclass(frozen=True)
class ViewerTurnEvent:
    """What this viewer shows of a turn another surface sent: its start (the sent text, empty for a hidden
    one, and the sender's client label), one finished tool call, or a reply segment (interim commentary
    or the final reply). ``relabel``: this terminal printed its own prompt since the turn's start was
    shown, so the line naming the sender is repeated first."""

    kind: Literal["start", "tool", "reply"]
    client: dict | None = None
    text: str = ""
    tool: dict = field(default_factory=dict)
    relabel: bool = False


@dataclass
class _ViewerTurn:
    client: dict | None
    labeled_behind_own: bool  # the sender's line was shown after this terminal's own prompt line
    tool_starts: dict = field(default_factory=dict)
    shown: set = field(default_factory=set)  # reply segments already painted (an interim the final repeats)
    last_tool: str | None = None  # ``tool_progress: new`` shows a run of the same tool once

    def relabel(self, behind_own):
        relabel = behind_own and not self.labeled_behind_own
        self.labeled_behind_own = self.labeled_behind_own or behind_own
        return relabel


def viewer_turn_event(state, params, *, behind_own=False):
    """The ``ViewerTurnEvent`` a frame makes of another surface's turn, else None. A turn is another
    surface's when the owner listed its row (``SessionState.admission_rows``) as neither this viewer's
    submission nor an automation; only a turn whose start this viewer saw is shown, so a turn already
    running at attach is never half-painted. ``behind_own``: the frame is read inside this terminal's own
    turn, after its prompt line was printed."""
    admission, kind = params.get("admission_id"), params.get("type")
    payload = params.get("payload") if isinstance(params.get("payload"), dict) else {}
    if not admission:
        return None
    if kind == "message.start":
        row = state.admission_rows.get(admission)
        if (row is None or row.get("automation") or row.get("input_id") in state.own_inputs
                or admission in state.queued_inputs or admission in state.adopted or _card(params) is not None):
            return None
        state.viewer_turns[admission] = _ViewerTurn(row.get("client"), behind_own)
        text = "" if row.get("display_kind") == "hidden" else str(row.get("text") or "")
        return ViewerTurnEvent("start", row.get("client"), text)
    turn = state.viewer_turns.get(admission)
    if turn is None:
        return None
    if kind == "tool.start":
        turn.tool_starts[payload.get("tool_id")] = time.monotonic()
    elif kind == "tool.complete":
        started = turn.tool_starts.pop(payload.get("tool_id"), None)
        duration = payload.get("duration_s")
        if duration is None:
            duration = time.monotonic() - started if started is not None else 0.0
        repeat, turn.last_tool = payload.get("name") == turn.last_tool, payload.get("name")
        return ViewerTurnEvent("tool", turn.client, tool={**payload, "duration_s": duration, "repeat": repeat},
                               relabel=turn.relabel(behind_own))
    elif kind in ("message.interim", "message.complete"):
        if kind == "message.complete":
            state.viewer_turns.pop(admission, None)
        # The final can repeat the interim it sealed, or arrive empty after it (Codex's app-server).
        text = str(payload.get("text") or "")
        if not text.strip() or text.strip() in turn.shown:
            return None
        turn.shown.add(text.strip())
        return ViewerTurnEvent("reply", turn.client, text, relabel=turn.relabel(behind_own))
    return None


# A client label's kind as the line names it (product names, untranslated); another kind shows the name.
_SURFACE_NAMES = {"desktop": "Desktop", "tui": "TUI", "webapp": "Webapp", "mobile": "Mobile"}


def viewer_turn_label(client) -> str:
    from agent.i18n import t
    client = client if isinstance(client, dict) else {}
    surface = _SURFACE_NAMES.get(client.get("kind")) or client.get("name")
    return t("cli.viewer_turn.continued_on", surface=surface) if surface else t("cli.viewer_turn.continued_elsewhere")


def _paint_label(cli, client):
    from cli import _DIM, _RST
    cli._agent_status_print(f"\n{_DIM}{viewer_turn_label(client)}{_RST}")


def _paint_start(cli, event):
    _paint_label(cli, event.client)
    if event.text:
        cli._print_user_message_preview(event.text)


def _paint_tool(cli, event):
    """The finished call's scrollback row, where this terminal's own tool rows would show (its
    ``tool_progress`` mode; the focus view hides them)."""
    from hermes_cli.cli_modern_layout import completed_tool_line
    mode, tool = getattr(cli, "tool_progress_mode", "all"), event.tool
    if mode not in {"new", "all", "verbose"} or getattr(cli, "_focus_view_enabled", False) or (
            mode == "new" and tool.get("repeat")):
        return
    args = tool.get("args") if isinstance(tool.get("args"), dict) else {}
    cli._agent_status_print(completed_tool_line(cli, tool.get("name") or "tool", args, tool["duration_s"],
                                                tool.get("result"), bool(tool.get("is_error"))))


def _paint_reply(cli, event):
    from hermes_cli.cli_chat_turn_mixin import print_reply_box
    print_reply_box(cli, event.text)


_PAINTERS = {"start": _paint_start, "tool": _paint_tool, "reply": _paint_reply}


def paint_viewer_turn(cli, event) -> None:
    """Show one ``ViewerTurnEvent`` in the CLI's scrollback, in the CLI's own turn shapes."""
    if event.relabel:
        _paint_label(cli, event.client)
    _PAINTERS[event.kind](cli, event)
