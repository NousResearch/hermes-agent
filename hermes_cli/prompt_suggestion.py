"""Next-prompt suggestions in the classic CLI composer.

The gateway publishes ``prompt.suggestion`` ``{text, turn_id}`` after a turn of this session, while it is
still idle on it (``gateway/session_prompt_suggestion.py``). The rule below is the Python twin of
``apps/shared/src/prompt-suggestion.ts`` (the TypeScript composers' rule, not importable from here): keep
the two in step. ``SessionState.apply_event`` feeds it every ``message.start``, ``message.complete`` and
``prompt.suggestion`` frame on the connection's loop thread, in wire order, so the track is right no
matter which consumer (a turn's pump, its stale drain, the idle tick) later reads the frame off the queue.

The composer paints the text as its dim placeholder; Tab or Right accepts it into an editable draft;
the first Esc hides it until the next turn's. Nothing is ever sent for the user.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, replace
from typing import Literal

FRAMES = frozenset({"message.start", "message.complete", "prompt.suggestion"})
KEY_HINT = "Tab"


@dataclass(frozen=True)
class PromptSuggestionTrack:
    dismissed: bool = False  # Esc hid this turn's suggestion; the next turn's shows again
    turn_id: str | None = None  # the newest ``message.start`` turn id seen (None before any, or when it had none)
    turn_done: bool = False  # that turn's ``message.complete`` arrived
    text: str | None = None  # the suggestion for ``turn_id``, once it arrived


EMPTY_PROMPT_SUGGESTION = PromptSuggestionTrack()


def track_prompt_suggestion(track: PromptSuggestionTrack, kind, payload) -> PromptSuggestionTrack:
    """The track after one frame of the session's stream (frames of other types leave it unchanged)."""
    payload = payload if isinstance(payload, dict) else {}
    if kind == "message.start":
        turn_id = payload.get("turn_id")
        return replace(EMPTY_PROMPT_SUGGESTION, turn_id=turn_id if isinstance(turn_id, str) and turn_id else None)
    if kind == "message.complete":
        return track if track.turn_done else replace(track, turn_done=True)
    if kind == "prompt.suggestion":
        text = payload.get("text")
        if (not isinstance(text, str) or not text.strip() or track.turn_id is None
                or payload.get("turn_id") != track.turn_id or not track.turn_done):
            return track
        return replace(track, dismissed=False, text=text.strip())
    return track


def dismiss_prompt_suggestion(track: PromptSuggestionTrack) -> PromptSuggestionTrack:
    return track if track.text is None or track.dismissed else replace(track, dismissed=True)


def prompt_suggestion_suffix(suggestion: str, draft: str) -> str | None:
    """The remaining suffix of ``suggestion`` after ``draft`` (case-insensitive prefix match), or None."""
    if not draft:
        return suggestion
    if "\n" in draft or "\r" in draft or len(draft) >= len(suggestion):
        return None
    if suggestion[:len(draft)].casefold() == draft.casefold():
        return suggestion[len(draft):]
    return None


def offered_prompt_suggestion(track: PromptSuggestionTrack, *, has_draft: bool = False, busy: bool = False,
                              blocked: bool = False, draft: str | None = None) -> str | None:
    if track.text is None or track.dismissed or not track.turn_done or busy or blocked:
        return None
    if draft is not None:
        return None if has_draft else prompt_suggestion_suffix(track.text, draft)
    return None if has_draft else track.text


# The loop thread advances a session's track while the UI thread dismisses it: one lock keeps either
# write from overwriting the other's newer track.
_LOCK = threading.Lock()


def advance(state, kind, payload) -> bool:
    """Feed one frame to ``state.prompt_suggestion``; True when the track changed."""
    with _LOCK:
        before = state.prompt_suggestion
        state.prompt_suggestion = track_prompt_suggestion(before, kind, payload)
        return state.prompt_suggestion != before


def reset(state) -> bool:
    """Clear ``state.prompt_suggestion`` when snapshot recovery replaces the event stream."""
    with _LOCK:
        before = state.prompt_suggestion
        state.prompt_suggestion = EMPTY_PROMPT_SUGGESTION
        return before != EMPTY_PROMPT_SUGGESTION


# -- the classic CLI composer -------------------------------------------------------------------------

def _session_state(cli):
    from hermes_cli.gateway_tools_notify import gateway_store
    store, session_id = gateway_store(cli), getattr(cli, "session_id", None)
    if store is None or not session_id:
        return None
    return store.connection.states.get(session_id)  # read only: never create a state from a paint


def _busy(cli) -> bool:
    return bool(getattr(cli, "_agent_running", False) or getattr(cli, "_command_running", False))


def _blocked(cli) -> bool:
    """A prompt, picker or other mode owns the composer, or its placeholder already says something else."""
    if any(getattr(cli, name, None) for name in (
            "_clarify_state", "_approval_state", "_slash_confirm_state", "_sudo_state", "_secret_state",
            "_connection_state", "_model_picker_state", "_command_palette_state", "_backtrack_state",
            "_voice_recording", "_voice_processing", "_voice_mode")):
        return True
    if getattr(cli, "_backtrack_edit", None) is not None:
        return True
    stash = getattr(cli, "_prompt_stash", None)
    try:
        return bool(stash is not None and (stash.panel_open or stash.placeholder_hint()))
    except Exception:  # health: allow BLE001 -- a broken stash never hides the composer's own text
        return False


def painted_suggestion(cli, buffer=None) -> str | None:
    """The suggestion the empty composer shows now, or None. Tab and Right accept only this text."""
    state = _session_state(cli)
    if state is None or state.prompt_suggestion.text is None or state.prompt_suggestion.dismissed:
        return None
    if buffer is None:
        area = getattr(cli, "_input_area", None)
        buffer = getattr(area, "buffer", None)
    text = getattr(buffer, "text", "")
    has_draft = bool(text or getattr(cli, "_attached_images", None))
    return offered_prompt_suggestion(state.prompt_suggestion, has_draft=has_draft, busy=_busy(cli),
                                     blocked=_blocked(cli))


def placeholder(cli, columns: int | None = None) -> str:
    """The composer's placeholder for a painted suggestion, with its key hint; else ''. The empty
    composer is one row tall, so a text wider than ``columns`` is cut with an ellipsis."""
    text = painted_suggestion(cli)
    if not text:
        return ""
    from hermes_cli.cli_render import _cells, _clip_cells
    line, tail = " ".join(text.split()), f"  {KEY_HINT}"
    if columns is not None and _cells(line + tail) > columns:
        line = _clip_cells(line, max(columns - _cells(tail), 2))
        if line.endswith("…"):
            line = line[:-1].rstrip() + "…"
    return line + tail


def inline_suffix(cli, buffer=None, text: str | None = None) -> str | None:
    """Remaining suffix for a non-empty matching draft (match-as-you-type), or None."""
    state = _session_state(cli)
    if state is None or state.prompt_suggestion.text is None or state.prompt_suggestion.dismissed:
        return None
    if text is None:
        if buffer is None:
            area = getattr(cli, "_input_area", None)
            buffer = getattr(area, "buffer", None)
        text = getattr(buffer, "text", "")
    if not text:
        return None
    return offered_prompt_suggestion(
        state.prompt_suggestion,
        draft=text,
        has_draft=bool(getattr(cli, "_attached_images", None)),
        busy=_busy(cli),
        blocked=_blocked(cli),
    )


def inline_suffix_at_end(cli, buffer=None) -> str | None:
    """Live inline suffix when the caret sits at the end of a non-empty matching draft, else None."""
    if buffer is None:
        area = getattr(cli, "_input_area", None)
        buffer = getattr(area, "buffer", None)
    if buffer is None:
        return None
    text = getattr(buffer, "text", "")
    if not text or getattr(buffer, "cursor_position", -1) != len(text):
        return None
    return inline_suffix(cli, buffer, text)


def can_accept(cli, buffer=None) -> bool:
    """True when Tab / Right can accept either an empty-composer ghost or an inline suffix."""
    return painted_suggestion(cli, buffer) is not None or inline_suffix_at_end(cli, buffer) is not None


class _InlineSuggestion:
    """Marker mixin so cached prompt_toolkit suggestions from next-prompt never bypass live checks."""


def is_inline_cached(suggestion) -> bool:
    """True when ``suggestion`` is a cached next-prompt inline suggestion on a prompt_toolkit buffer."""
    return isinstance(suggestion, _InlineSuggestion)


def auto_suggest(cli, fallback=None):
    """prompt_toolkit AutoSuggest offering match-as-you-type suffix before falling back to history."""
    from prompt_toolkit.auto_suggest import AutoSuggest, Suggestion

    class _TaggedSuggestion(_InlineSuggestion, Suggestion):
        pass

    class _PromptSuggestionAutoSuggest(AutoSuggest):
        def get_suggestion(self, buffer, document):
            text = document.text
            if text and document.cursor_position == len(text):
                suffix = inline_suffix(cli, buffer, text)
                if suffix:
                    return _TaggedSuggestion(suffix)
            return fallback.get_suggestion(buffer, document) if fallback is not None else None

    return _PromptSuggestionAutoSuggest()


def _send_feedback(cli, action: Literal["accept", "dismiss"], text: str | None, turn_id: str | None) -> None:
    """Report accept/dismiss to the owning session off the key-handler thread."""
    if not text:
        return
    agent = getattr(cli, "agent", None)
    if agent is None:
        return
    conn = getattr(agent, "connection", None)
    session_id = getattr(agent, "session_id", None)
    if conn is not None and callable(getattr(conn, "call", None)) and session_id:
        def _rpc() -> None:
            try:
                conn.call(
                    "prompt_suggestion.feedback",
                    session_id=session_id,
                    action=action,
                    text=text,
                    turn_id=turn_id,
                )
            except Exception:  # health: allow BLE001 -- best-effort composer feedback
                logging.getLogger(__name__).debug("prompt suggestion feedback RPC failed", exc_info=True)

        threading.Thread(  # health: allow HX012 -- keep gateway RPC off the CLI key handler
            target=_rpc, name="prompt-suggestion-feedback", daemon=True
        ).start()
        return
    # Local in-process agent without a gateway connection.
    def _local() -> None:
        from agent.prompt_suggestion import note_feedback

        note_feedback(agent, action=action, text=text, turn_id=turn_id)

    threading.Thread(  # health: allow HX012 -- keep habit disk I/O off the CLI key handler
        target=_local, name="prompt-suggestion-feedback", daemon=True
    ).start()


def accept(cli, buffer) -> bool:
    """Tab / Right: accept an empty-composer ghost or a live inline suffix at end of draft."""
    if buffer.complete_state is not None:
        return False
    text = painted_suggestion(cli, buffer)
    if text is None:
        text = inline_suffix_at_end(cli, buffer)
    if text is None:
        return False
    state = _session_state(cli)
    with _LOCK:
        offered_text = state.prompt_suggestion.text if state is not None else None
        turn_id = state.prompt_suggestion.turn_id if state is not None else None
    buffer.insert_text(text)
    _send_feedback(cli, "accept", offered_text, turn_id)
    return True


def dismiss(cli) -> bool:
    """Esc: hide the painted suggestion until the next turn brings one. True when one was hidden."""
    state = _session_state(cli)
    if state is None or (painted_suggestion(cli) is None and inline_suffix(cli) is None):
        return False
    with _LOCK:
        dismissed_text = state.prompt_suggestion.text
        turn_id = state.prompt_suggestion.turn_id
        state.prompt_suggestion = dismiss_prompt_suggestion(state.prompt_suggestion)
    area = getattr(cli, "_input_area", None)
    buf = getattr(area, "buffer", None)
    if buf is not None and getattr(buf, "suggestion", None) is not None:
        buf.suggestion = None
    _send_feedback(cli, "dismiss", dismissed_text, turn_id)
    return True
