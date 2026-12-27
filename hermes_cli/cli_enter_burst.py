"""Enter arriving inside a fast input burst: pasted newline or scripted submit.

Paste without bracketed paste (tmux ``paste-buffer`` without ``-p``) and IME/voice dictation
deliver every newline as its own Enter key right behind the text, so an Enter within
``RAPID_INPUT_ENTER_WINDOW_S`` of the last buffer change is a line break, not a submit (#10994).
Which buffer changes count is the whole design: only BURST CONTENT -- a bulk change of more than
``HUMAN_KEY_MAX_CHARS`` characters (a relay chunk, an IME/voice burst), or a flood of keystroke-
sized changes sustained under ``HUMAN_KEY_GAP_S`` apart for longer than any coalesced keystroke
run can be -- keeps a burst alive. Judging each change against only its own gap misclassifies
ConPTY-coalesced typing: a read delivers its characters back-to-back (gap ~0), so every character
after the first in a word looked like relay content, which cancelled the held Enter and left the
provisional newline permanently: a fast typist's Enter after a coalesced word became a stray
newline instead of a submit. The run counter separates the two: humans leave at least
``HUMAN_KEY_GAP_S`` between arrival bursts, a relay/scripted flood never does.
The original heuristic credited every change outright, so a fast human typist's own keystrokes
became the "paste" and their Enter was swallowed as a permanent newline: the claim that humans
never reach this path held only while Enter came at human spacing from the last character, which
ConPTY coalescing (and plain keystroke tempo) breaks.

A script typing ``text`` + Enter in ONE write
(``tmux send-keys 'text' Enter``, a PTY write of ``text\\r``) looks identical up to that Enter,
except nothing follows it and no other Enter came before it. So an Enter with more CONTENT keys of
the same read still queued stays a newline -- terminal responses queued there (CPR replies the
renderer itself provoked, leaked mouse reports) are never content -- and so does the last Enter of
a burst that already held one (the tail of a multi-line paste: input never went quiet for
``BURST_END_QUIET_S`` since that earlier Enter, however long the paste ran). The lone Enter that
ends a burst inserts a provisional newline and submits once input has stayed quiet for
``BURST_END_QUIET_S``; burst content in that window keeps the newline, while keystrokes typed
ahead after it become the next draft -- the follow-up arrival has the last word, the same ruling as
the mirrored Ink parser in ``ui-tui``. A single-character trickle spaced like typing is
indistinguishable from a human and is decided for the human.
"""

from __future__ import annotations

from time import monotonic

from prompt_toolkit.document import Document
from prompt_toolkit.keys import Keys

RAPID_INPUT_ENTER_WINDOW_S = 0.05
# Long enough for the next read of a paste split across reads (slow SSH links), short enough
# that a scripted submit still feels immediate.
BURST_END_QUIET_S = 0.25
# Relay/PTY delivery packs content faster and larger than any typist: these carry that line.
HUMAN_KEY_GAP_S = 0.012
HUMAN_KEY_MAX_CHARS = 3
# Longest run of back-to-back keystroke-sized changes a coalesced human read can produce
# (ConPTY/xterm.js batch <12ms keystrokes, so a whole word lands at relay speed). A sustained
# flood longer than any such run is relay/scripted delivery, not typing.
RELAY_RUN_CHARS = 16
# Keys the terminal injects; they are never paste content.
_NON_CONTENT_KEYS = frozenset({Keys.CPRResponse, Keys.Ignore})


def _is_burst_content(cli, chars_added: int, now: float) -> bool:
    """Whether a buffer change is relay/scripted content rather than a human keystroke.

    A gap measured only against the PREVIOUS change cannot work: ConPTY coalescing delivers a
    read's characters microseconds apart, so every character after the first in a typed word
    would look like a relay chunk. The run counter restores the missing signal -- humans leave
    at least ``HUMAN_KEY_GAP_S`` between arrival bursts, a relay/scripted flood never does, so
    only a back-to-back run longer than any coalesced keystroke burst is content.
    """
    if chars_added <= 0 or chars_added > HUMAN_KEY_MAX_CHARS:
        return True  # multi-char blob: relay chunk, IME/voice dictation, or scripted write
    if now - getattr(cli, "_tui_last_change_at", float("-inf")) >= HUMAN_KEY_GAP_S:
        cli._tui_relay_run = 0  # arrival burst boundary: everything so far came at human spacing
    run = cli._tui_relay_run = getattr(cli, "_tui_relay_run", 0) + 1
    return run > RELAY_RUN_CHARS


def note_text_change(cli, chars_added: int = 0, *, leaked: bool = False) -> float:
    """Record a buffer change; only burst content keeps a paste burst alive.

    A keystroke -- a few characters at human spacing -- is neither paste continuation nor a reason
    to cancel a held Enter: the held Enter settles into a submit and the typed-ahead characters
    become the next draft. A harness edit (leak strip) and a leaked terminal response are neither
    keystrokes nor content; they touch no burst state at all.
    """
    now = monotonic()
    if leaked or chars_added <= 0:
        return now
    burst = _is_burst_content(cli, chars_added, now)  # reads the PREVIOUS change's stamp
    cli._tui_last_text_change = now
    cli._tui_last_change_at = now
    if not burst:
        return now
    held = getattr(cli, "_tui_held_enter", None) is not None
    if held or now - getattr(cli, "_tui_paste_burst_at", float("-inf")) < BURST_END_QUIET_S:
        cli._tui_paste_burst_at = now
        cli._tui_held_enter = None
    return now


def handle_burst_enter(cli, event, buf) -> bool:
    """Handle an Enter that arrived mid-burst; False when it is an ordinary (human) Enter.

    ``cli._tui_submit_buffer(event, buf)`` is called later when this Enter turns out to end the
    burst.
    """
    now = monotonic()
    if now - getattr(cli, "_tui_last_text_change", 0.0) >= RAPID_INPUT_ENTER_WINDOW_S:
        return False
    pasted_newline_before = now - getattr(cli, "_tui_paste_burst_at", float("-inf")) < BURST_END_QUIET_S
    cli._tui_paste_burst_at = now
    before = buf.document  # the newline lands at the cursor, not necessarily at the end
    buf.insert_text("\n")
    app = event.app
    key_processor = getattr(app, "key_processor", None)
    loop = getattr(app, "loop", None)
    if key_processor is None or loop is None:
        return True
    queued_content = any(
        getattr(key_press, "key", None) not in _NON_CONTENT_KEYS
        for key_press in key_processor.input_queue
    )
    if queued_content or pasted_newline_before:
        return True  # inside (or the tail of) a multi-line paste
    with_newline = buf.document
    before_text = before.text
    held = cli._tui_held_enter = object()

    def _settle() -> None:
        if cli._tui_held_enter is held:
            cli._tui_held_enter = None
        else:
            return  # burst content arrived (or the buffer was replaced): the newline stays
        if not app.is_running:
            return
        current = buf.text
        if not current.startswith(with_newline.text):
            return  # edited beyond typing ahead (or the buffer was replaced): the newline stays
        # The Enter was provisional all along: submit the draft before it; anything typed ahead
        # after it was already the next message and survives as the new draft.
        suffix = current[len(with_newline.text):]
        buf.document = Document(before_text, len(before_text))
        cli._tui_submit_buffer(event, buf)
        if suffix and not buf.text:
            buf.insert_text(suffix)
            buf.cursor_position = len(suffix)
        app.invalidate()

    # Decide only after one more selector pass has run its reader callbacks: a loop stalled past
    # the window can reach this timer with the next chunk still unread (a signal handler that
    # interrupts the selector past its deadline returns no events). asyncio runs a call_soon
    # queued now ahead of the next pass's readers; the second hop runs after them.
    loop.call_later(BURST_END_QUIET_S, loop.call_soon, loop.call_soon, _settle)
    return True
