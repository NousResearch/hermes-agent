"""Per-turn setup for ``run_conversation`` (the turn prologue).

``build_turn_context`` runs the once-per-turn setup (stdio guard, sanitization, prompt
restore-or-build, session row, idle/preflight compaction via ``turn_context_compaction``,
pre_llm_call hook, prefetch, persistence), mutating ``agent`` as the loop expects, and
returns a ``TurnContext`` with only the locals the loop reads back.
``build_api_messages`` builds the wire copy for one API call."""

from __future__ import annotations

import logging
import sys
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agent.compaction.conversation_compression import recover_rotated_compression_session
from agent.iteration_budget import IterationBudget
from agent.request_tool_rows import tool_call_projection
from agent import memory_context
# compose_user_api_content: a pinned catalog plugin also imports it from here (scripts/ci/catalog_core_imports).
from agent.memory_context import TurnRecall, compose_user_api_content, sanitize_context
from agent.turn_api_content_backfill import backfill_committed_api_content as _backfill_committed_api_content
from agent.turn_api_content_backfill import restamp_turn_row as _restamp_turn_row
from agent.memory_provider import is_trivial_prompt
from session_rules.turns import (
    PRE_LLM_BLOCK_WITHHELD_PROMPT, VOICE_ASIDE_DISPLAY_METADATA_KEY, flatten_message_text, message_uid_or_none,
    stamp_message_uid,
)
from session_rules.typed_ask import JOB_PROMPT
from session_rules.voice_transcripts import VOICE_TRANSCRIPT_METADATA_KEY
from agent.lsp.deferred import forward_to_agent as forward_lsp_verdicts
from agent.plugin_live_notes import pop_plugin_notices
from agent.memory_delta import stage_memory_note, wire_content, without_memory_note
from agent.skills_index_delta import stage_skills_index_note
from agent.skills_walk import one_skills_walk_per_turn
from agent.review_signals import load_skill_review_count, memory_review_due
from agent.stream_diag import turn_trace_mark
from agent.prompt_refresh import refresh_warm_prompt
from agent.prompt_cache_lifecycle.tier import maybe_upgrade_cache_tier
from agent.message_metadata import (
    PERSISTENCE_ONLY_MESSAGE_FIELDS, _set_display_metadata_key, append_message, begin_turn_token, stamp_message_timestamp,
    TYPED_ASK, stamp_typed_ask, typed_ask_fields, typed_ask_text, REQUEST_REASONING_TOKENS, stamped_reasoning_tokens,
    data_use_requirement, MERGED_TURN_PREFIX,
)
from agent.model_metadata import (
    estimate_messages_tokens_rough,
    estimate_native_anthropic_request_tokens_rough,
    estimate_request_tokens_rough,
)
from agent.compaction.context_accounting import anchored_context_tokens, bind_image_token_cost, restore_usage_anchor
from tools.connectors.data_use import record_data_use
from tools.context import set_interrupt as _set_interrupt
from agent.turn_author import parse_turn_author
from agent.turn_identity_projection import request_context_row
from agent.turn_surface_tools import bind_turn_tools, request_tools

logger = logging.getLogger(__name__)


def hook_sender_id(agent: Any, *, opener: bool = False) -> str:
    """The messaging user hooks report for ``agent``'s turn, ``""`` for nobody. A delegated child reports the sender
    pinned at spawn, never the live turn its context was copied from. A gateway turn reports its live requester: the
    route's user may be empty (Telegram observe mode) or someone who did not ask. Else the agent's own user."""
    pinned = getattr(agent, "_inherited_sender_id", None)
    if pinned is not None:
        return pinned
    from gateway.session_context import turn_requester  # health: allow PLC0415 -- agent code loads without a gateway
    asked = turn_requester(opener=opener)  # opener: ``pre_llm_call`` hands over that person's message
    return _str_attr(agent, "_user_id") if asked is None else asked or ""


def _str_attr(agent: Any, name: str) -> str:
    """``getattr(agent, name, "") or ""`` — route facts read off partial agents/doubles."""
    return getattr(agent, name, "") or ""


def _preflight_request_tokens(
    agent: Any, messages: list[dict[str, Any]], system_prompt: str, *, anchored: bool = True
) -> int:
    """Token estimate for automatic preflight compression: a valid provider usage anchor,
    else the checkpoint-pruned native wire payload, else the generic estimator. ``anchored=False``
    skips the anchor (and leaves ``_request_pressure_anchored`` alone): the rough figure only."""
    if anchored:
        reading = anchored_context_tokens(messages, getattr(agent, "_usage_anchor", None))
        agent._request_pressure_anchored = reading is not None
        if reading is not None:
            return reading
    tools = request_tools(agent, getattr(agent, "tools", None)) or None
    try:
        from agent.codex_responses_adapter import estimate_native_responses_preflight_tokens

        native = estimate_native_responses_preflight_tokens(
            agent, messages, system_prompt=system_prompt or "", tools=tools
        )
        if isinstance(native, int) and not isinstance(native, bool) and native >= 0:
            return native
    except Exception:
        logger.debug(
            "native Responses preflight estimate unavailable; "
            "using generic transcript estimate",
            exc_info=True,
        )
    charge_stale_thinking = _agent_stale_thinking_on_wire(agent)
    estimate_messages = messages
    if charge_stale_thinking and getattr(agent, "api_mode", "") == "anthropic_messages":
        from agent.anthropic_thinking_policy import native_anthropic_preserves_prior_thinking

        if native_anthropic_preserves_prior_thinking(
            getattr(agent, "base_url", ""), getattr(agent, "model", "")
        ):
            from agent.anthropic_thinking_replay import apply_rejected_thinking_suppression

            # Preflight runs on canonical history, while the eventual request is a
            # filtered copy. Mirror suppression onto shallow message copies before
            # pricing the exact native replay carriers.
            estimate_messages = [
                dict(message) if isinstance(message, dict) else message
                for message in messages
            ]
            apply_rejected_thinking_suppression(agent, estimate_messages)
            return estimate_native_anthropic_request_tokens_rough(
                estimate_messages, system_prompt=system_prompt or "", tools=tools
            )
    return estimate_request_tokens_rough(
        estimate_messages, system_prompt=system_prompt or "", tools=tools,
        charge_stale_thinking=charge_stale_thinking,
    )


def _agent_stale_thinking_on_wire(agent: Any) -> bool:
    """Whether the active route replays stale thinking text; ``True`` (conservative full
    charge) when route facts are unavailable."""
    try:
        from agent.message_sanitization import stale_thinking_reaches_wire

        return stale_thinking_reaches_wire(
            *(_str_attr(agent, k) for k in ("api_mode", "provider", "model", "base_url"))
        )
    except Exception:
        return True


def substitute_api_content(api_msg: dict[str, Any]) -> Optional[str]:
    """Pop the ``api_content`` sidecar and substitute it into ``content`` (keeps the
    prompt-cache prefix byte-stable). Returns the popped sidecar, or ``None``."""
    sidecar = api_msg.pop("api_content", None)
    if isinstance(sidecar, str) and sidecar and api_msg.get("role") in ("user", "assistant"):
        api_msg["content"] = wire_content(api_msg.get("content"), sidecar)
    return sidecar


def _pop_turn_note(agent: Any, attr: str) -> str:
    """One-shot per-turn note: read and clear, so the system prompt stays byte-stable and a
    cached agent never replays a stale note."""
    note = getattr(agent, attr, "") or ""
    if hasattr(agent, attr):
        with suppress(Exception):
            setattr(agent, attr, "")
    return note if isinstance(note, str) else ""


def consume_gateway_turn_context_notes(agent: Any) -> str:
    """Pop the gateway's per-turn must-deliver notes."""
    return _pop_turn_note(agent, "_gateway_turn_context_notes")


def _turn_session_db(agent: Any) -> Any:
    """The optional session store shared by turn preparation, notes and persistence."""
    return getattr(agent, "_session_db", None)


def _compressed_session_ids(agent: Any) -> list[str]:
    """The ids this conversation had before compression rotated it to the current one, oldest first."""
    session_id = _str_attr(agent, "session_id")
    memo = getattr(agent, "_compressed_ids_memo", None)
    if isinstance(memo, tuple) and memo[0] == session_id:
        return memo[1]
    from agent.agent_init_session import agent_interface
    from agent.prompt_cache_scope import compression_lineage
    from agent.runtime_session_store import call_off_event_loop
    lineage = call_off_event_loop(compression_lineage, session_id, _turn_session_db(agent),
                                  persistence=agent_interface(agent))
    if not lineage or session_id not in lineage:
        return []  # no store, or the walk failed: not memoized, so a later turn asks again
    earlier = lineage[:lineage.index(session_id)]
    agent._compressed_ids_memo = (session_id, earlier)
    return earlier


def consume_cron_session_notes(agent: Any, *earlier_ids: str) -> str:
    """Pop what happened to this chat's jobs since its last turn: the turn-end card's answer, a job
    removed with Undo (``cron/session_notes.py``). They are queued under the id the chat had when the card
    was proposed or the job saved, so every id compression has since rotated away is read too, beside the
    id at turn start. The lineage is looked up only while another session's note is waiting."""
    from cron.session_notes import pop_session_notes, sessions_with_notes
    ids = dict.fromkeys(i for i in (*earlier_ids, _str_attr(agent, "session_id")) if i)
    queued = sessions_with_notes()
    if ids and queued.difference(ids):
        ids = dict.fromkeys((*_compressed_session_ids(agent), *ids))
    notes = []
    for session_id in ids:
        if session_id not in queued:
            continue  # Don't take the jobs lock for every past segment of a long chat.
        try:
            note = pop_session_notes(session_id)
        except OSError as exc:
            # Report only notes we could consume. A failed rewrite leaves them queued.
            logger.warning("Cannot consume cron session notes; continuing chat (%s)", type(exc).__name__)
            continue
        if note:
            notes.append(note)
    return "\n".join(notes)


def consume_surface_switch_note(agent: Any) -> str:
    """Pop the surface-switch note staged by the system-prompt restore (#104414); rides the same
    user-message channel as the gateway notes, behind the cached prefix."""
    return _pop_turn_note(agent, "_surface_switch_note")


def consume_skills_index_note(agent: Any) -> str:
    """Pop the skills-index delta staged by the system-prompt restore; same channel as above."""
    return _pop_turn_note(agent, "_skills_index_note")


def _stamp_typed_ask_once(agent: Any, turn_user_msg: dict) -> None:
    """Record the ask of a multimodal turn before injected context is appended to its parts: the
    persisted row flattens parts into one string, so ``previous_message`` reads the ask from here.
    Taken from the human-authored view of what the row will persist (a list persist override drops
    API-only parts; turn-start compaction may have wrapped the row or folded a todo snapshot onto it)."""
    from agent.compaction.context_compressor import user_originated_turn_view
    from agent.compaction.conversation_compression import _strip_stale_todo_snapshot
    from agent.session_persistence import durable_user_row_content

    content = turn_user_msg.get("content")
    if typed_ask_text(turn_user_msg) is not None or not isinstance(content, list):
        return
    persisted, _ = durable_user_row_content(agent, turn_user_msg, content, None)
    if (view := user_originated_turn_view({**turn_user_msg, "content": persisted})) is not None:
        stamp_typed_ask(turn_user_msg, _memory_query_text(_strip_stale_todo_snapshot(view.get("content"))))


def append_notes_to_multimodal_content(content: Any, notes: Optional[str]) -> bool:
    """Append must-deliver notes as a durable text part on a multimodal (list) user
    message (the sidecar path returns ``None`` for non-string content)."""
    if not notes or not isinstance(content, list):
        return False
    with suppress(Exception):
        content.append({"type": "text", "text": notes})
        return True
    return False


# Cron sessions are never auto-titled: cron names its own session and its opener is a delivery hint.
# Subagent runs get a cheap ``Subagent: <goal>`` title instead of a model call (apply_subagent_title).
_UNTITLED_PLATFORMS = frozenset({"cron"})


def _maybe_title_session_at_turn_start(
    agent: Any, messages: list[Any], title_user_message: Optional[str] = None,
) -> None:
    """Kick off auto-titling for the session's first user message; never fatal."""
    agent._title_followup = None
    session_db = _turn_session_db(agent)
    session_id = getattr(agent, "session_id", None)
    if not session_db or not session_id:
        return
    platform = str(getattr(agent, "platform", "") or "").lower()
    if platform in _UNTITLED_PLATFORMS:
        return
    from agent.oneshot_footprint import agent_is_oneshot
    if agent_is_oneshot(agent):  # nothing shows a one-shot's title, and the call is a second paid request
        return
    try:
        from agent.agent_init_session import agent_interface
        from agent.audio_eviction_policy import has_audio_or_video
        from agent.compaction.media import _content_has_images
        from session_rules.turns import flatten_message_text
        from agent.title_generator import TitleFollowup, apply_subagent_title, maybe_auto_title, title_runtime

        # Turn's user message as text; turns with only an image or a clip yield "" and are named from the reply.
        user_text = ""
        title_preview = None
        shows_media = False
        for msg in reversed(messages or []):
            if isinstance(msg, dict) and msg.get("role") == "user":
                user_text = flatten_message_text(msg.get("content")).strip()
                shows_media = _content_has_images(msg.get("content")) or has_audio_or_video([msg])
                metadata = msg.get("display_metadata")
                if isinstance(metadata, dict) and isinstance(metadata.get("title_preview"), str):
                    title_preview = metadata["title_preview"]
                break
        if title_user_message is not None:
            user_text = title_user_message.strip()
        media_only = shows_media and not user_text and title_user_message is None and platform != "subagent"
        if not user_text and not media_only:
            return
        # The session row is created lazily; force it now or the title write matches
        # zero rows.
        if not getattr(agent, "_session_db_created", False):
            ensure = getattr(agent, "_ensure_db_session", None)
            if callable(ensure):
                ensure()
            if not getattr(agent, "_session_db_created", False):
                return
        persistence = agent_interface(agent)
        if platform == "subagent":
            apply_subagent_title(session_db, session_id, user_text, persistence=persistence)
            return
        request_kwargs: dict[str, Any] = dict(
            failure_callback=(
                getattr(agent, "_title_failure_callback", None)
                or getattr(agent, "_emit_auxiliary_failure", None)
            ),
            title_callback=getattr(agent, "_on_session_title", None),
            title_preview=title_preview,
            persistence=persistence,
            **title_runtime(agent),
        )
        agent._title_followup = TitleFollowup(
            session_db, session_id, user_text, content_attached=shows_media, **request_kwargs)
        if media_only:
            agent._title_followup.expect_answer()
            return
        upgrade = maybe_auto_title(
            session_db, session_id, user_text, conversation_history=messages,
            followup=agent._title_followup, **request_kwargs,
        )
        # Unstarted = the title call would share a self-hosted endpoint with this turn's request
        # (#117296); ``finalize_turn`` starts it once the model has answered.
        if upgrade is not None and upgrade.ident is None:
            agent._deferred_title_upgrade = upgrade
    except Exception:
        logger.debug("Turn-start auto-title dispatch failed", exc_info=True)


def start_deferred_title_upgrade(agent: Any) -> None:
    """Fire the title upgrade ``_maybe_title_session_at_turn_start`` held back; no-op when none."""
    upgrade = getattr(agent, "_deferred_title_upgrade", None)
    if upgrade is None:
        return
    agent._deferred_title_upgrade = None
    followup = getattr(agent, "_title_followup", None)
    if followup is not None:
        followup.follow(agent)  # the turn may have failed over to another model since
    from agent.title_generator import start_title_upgrade
    start_title_upgrade(upgrade)


def reanchor_current_turn_user_idx(messages: list[Any], user_message: Any, turn_uid: Any = None) -> int:
    """Locate this turn's user message after compaction rebuilt ``messages``.

    With ``turn_uid`` (the ``message_uid`` the turn's user dict was staged with) the answer is identity only: the
    row holding that uid, whatever text a merge put around it, else -1. A text guess can pick an identical
    historical prompt or an older human row behind a merged notice (#140650), so a staged identity that is now gone
    (compaction summarized the row, a context engine dropped the uids) fails closed. With no staged identity
    (``turn_uid`` None) the text rule below runs, as before:

    Prefers the LAST user message whose content exactly matches this turn's text, else
    the last user-originated turn; compaction handoffs are never the fallback.
    Returns -1 when there is no user-originated message.

    Compression replaces list entries with fresh copies (and may append a todo-snapshot user message or a
    restored user turn AFTER the surviving copy of the current turn's message), so a pre-compression index
    is meaningless. Prefer the LAST user message whose content exactly matches this turn's text — the
    surviving copy in the common case — so the injection stamp and the #48677 persist override can't land on
    a todo-snapshot or historical row. Fall back to the last *user-originated* turn when no exact match
    survives (merge-summary-into-tail rewrites the content but the trackers still need a live anchor).
    Compaction handoffs must never become the fallback anchor (#80622) — they are reference-only
    scaffolding, not the active ask.
    """
    from session_rules.turns import STEER_DISPLAY_KIND, turn_row_index, user_originated_turn_view

    if isinstance(turn_uid, str) and turn_uid:
        return turn_row_index(messages, turn_uid)
    fallback = -1
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if not (isinstance(msg, dict) and msg.get("role") == "user"):
            continue
        # A typed /steer row is a mid-turn correction, never this turn's opening
        # ask. When no exact match survives (e.g. alternation repair merged a
        # model_switch marker into the prompt row after a model change), the
        # fallback must not anchor on it or the #48677 persist override
        # overwrites the correction's content with the opening prompt (#132165).
        if msg.get("display_kind") == STEER_DISPLAY_KIND:
            continue
        # Typed synthetic current events keep their persistence anchor when raw
        # content is unchanged; not eligible for the human-only fallback below.
        if msg.get("content") == user_message:
            return i
        live_view = user_originated_turn_view(msg)
        if live_view is None:
            continue
        if live_view.get("content") == user_message:
            return i
        # Prefer a real human turn over a synthetic handoff / continuation marker
        # when the exact content was rewritten by merge-into-tail.
        if fallback < 0:
            fallback = i
    return fallback


def _absorbed_current_ask(messages, index, agent) -> bool:
    """The survivor belongs to an earlier unanswered user, not the refused ask."""
    from session_rules.turns import ABSORBED_MESSAGE_UIDS, uid_list

    row = messages[index] if index < len(messages) else None
    return (isinstance(row, dict) and ABSORBED_MESSAGE_UIDS in row and agent is not None
            and agent._current_turn_message_uid in uid_list(row.get(ABSORBED_MESSAGE_UIDS)))


def history_before_current_turn(
    messages: Any, current_turn_user_idx: Any, fallback: Any = None, *, agent: Any = None,
) -> list[Any]:
    """The pre-turn boundary: the conversation history BEFORE the current turn's user row.

    Hands a refused turn's caller a CLEAN in-memory history (the refused request + its tool rounds
    dropped), robust to in-place compaction. The loop's ``conversation_history`` is the flush
    baseline, which in-place compaction rewrites into ``list(messages)`` — the WHOLE poisoned working
    set, including the current (refused) turn (#149708 review). ``messages`` is already the compacted
    working set and ``current_turn_user_idx`` the re-anchored index of this turn's user row, so the
    slice before it is the real clean prefix. When the index is unusable (no row proves the turn), the
    pre-turn history ``agent`` recorded at staging, before any projection; ``fallback`` only without it.
    """
    if (isinstance(messages, list) and isinstance(current_turn_user_idx, int)
            and 0 <= current_turn_user_idx <= len(messages)
            and not _absorbed_current_ask(messages, current_turn_user_idx, agent)):
        return list(messages[:current_turn_user_idx])
    if agent is not None and isinstance(agent._pre_turn_history, list):
        return list(agent._pre_turn_history)
    return list(fallback) if isinstance(fallback, list) else []


def refused_turn_boundary_row_id(messages: Any, current_turn_user_idx: Any, *, agent: Any = None) -> Optional[int]:
    """The durable row id that STARTED the current (refused) turn, or ``None``.

    The owner uses it to soft-delete the EXACT refused run from the transcript: the newest user turn
    is the wrong target when a mid-turn steer appended a newer user row, or the refused input was a
    hidden/internal row (#149708 review). Reads the committed row id of this turn's user message; when no
    row proves the turn, the staged row's own (recorded when the turn-start flush wrote it).
    """
    from agent.persisted_turn_receipt import committed_row_id
    if (isinstance(messages, list) and isinstance(current_turn_user_idx, int)
            and 0 <= current_turn_user_idx < len(messages)
            and not _absorbed_current_ask(messages, current_turn_user_idx, agent)):
        return committed_row_id(messages[current_turn_user_idx])
    staged = agent._current_turn_staged if agent is not None else None
    return committed_row_id(staged) if isinstance(staged, dict) else None


def export_current_turn_boundary(agent: Any, result: Any, user_message: Any) -> Any:
    """Stamp ``{turn_id, current_turn_user_idx}`` on a result envelope, proven against the
    exact ``result["messages"]`` projection it travels with.

    Hosts that settle their own transcript by index (hermes-webui) must never guess which
    row is the current user turn after this loop rewrote history (alternation repair,
    compaction): a guessed index or a text match can relabel an
    identical historical prompt and claim its old answer as this turn's. So the producer
    exports the coordinate, computed on the final list, only when the addressed row is this
    turn's user message verbatim, or the row holding the turn's ``message_uid`` (identity proves a merged row
    too; ``current_turn_message_uid`` rides along so the store selects by it, never re-guessing by text).
    Otherwise the keys are omitted and hosts fail closed.

    A preflight-timeout envelope carries the prior history without this turn's row (#7100), so a
    repeated prompt would resolve to its historical copy: nothing is exported there.
    """
    if not isinstance(result, dict) or result.get("turn_exit_reason") == "context_compression_timeout":
        return result
    messages = result.get("messages")
    turn_id = str(getattr(agent, "_current_turn_id", "") or "")
    if not isinstance(messages, list) or not turn_id or user_message is None:
        return result
    from session_rules.turns import turn_row_index

    if isinstance(turn_uid := agent._current_turn_message_uid, str) and turn_uid:
        # Staged this turn: the uids ride even when the opening row is gone, so the store keeps this turn's output.
        result["current_turn_message_uid"] = turn_uid
        result["current_turn_message_uids"] = sorted(agent._current_turn_uids | {turn_uid})
        if (idx := turn_row_index(messages, turn_uid)) >= 0:
            result["turn_id"] = turn_id
            result["current_turn_user_idx"] = idx
        return result
    idx = reanchor_current_turn_user_idx(messages, user_message)
    if idx < 0 or idx >= len(messages):
        return result
    row = messages[idx]
    if not (isinstance(row, dict) and row.get("role") == "user"):
        return result
    from session_rules.turns import user_originated_turn_view

    live_view = user_originated_turn_view(row)
    if row.get("content") != user_message and not (
        isinstance(live_view, dict) and live_view.get("content") == user_message
    ):
        return result  # rewritten (merge-into-tail) row: not a proven boundary
    result["turn_id"] = turn_id
    result["current_turn_user_idx"] = idx
    return result


def compression_made_progress(
    orig_len: int, new_len: int, orig_tokens: int, new_tokens: int
) -> bool:
    """``True`` if a compression pass materially reduced the request: fewer rows, or a
    >5% token cut with the same rows (same floor as the overflow-handler retry).

    Compression can succeed by summarising message contents — reducing the estimated request token count —
    without reducing the message row count. Treating row count as the sole progress signal false-positives
    on size-only wins and surfaces a misleading "Cannot compress further" failure even when post-compression
    tokens are well below the model context window. See issue #39548 for an observed case: 220 → 220
    messages, ~288k → ~183k tokens on a 1M-context model still triggered auto-reset.
    The token reduction must be *material* (>5%) to count as progress — the same floor the overflow-handler
    retry path uses (conversation_loop.py, 39550) — so a sub-5% wobble doesn't keep the multi-pass loop
    spinning. See #39550.
    """
    return new_len < orig_len or (orig_tokens > 0 and new_tokens < orig_tokens * 0.95)


class PreflightCompressionTimedOut(RuntimeError):
    """Raised when an oversized turn cannot safely finish preflight. ``unsent_row_id`` names the refused
    input's row when this process cannot take it back (a managed worker): the owner drops it."""

    unsent_row_id: Optional[int] = None


def timed_out_request_fits_window(agent, request_tokens: int) -> bool:
    """True (and log the uncompressed send) when the estimated request fits the model window;
    an unknown window is not a fit."""
    from agent.compaction.conversation_compression import request_exceeds_model_window

    if request_exceeds_model_window(agent, request_tokens) is not False:
        return False
    logger.warning(
        "Compression timed out but the request (~%s tokens) fits the model window (%s); "
        "sending it uncompressed this turn",
        f"{request_tokens:,}", f"{agent.context_compressor.context_length:,}",
    )
    return True


def _fail_closed_after_preflight_timeout(agent, request_tokens: int) -> None:
    """Stop an oversized turn instead of sending its unchanged provider payload.
    Only a request the model cannot accept (above its context window, or of unknown fit) is stopped: a
    request that merely sits above the compression threshold is sent unchanged, exactly as the
    cooldown-blocked path sends it every turn — otherwise a slow summariser turns a session that still
    fits its window into a turn that can never run (#113646, #114594)."""
    from agent.compaction.conversation_compression import context_compression_timed_out

    if not context_compression_timed_out(agent):
        return
    if timed_out_request_fits_window(agent, request_tokens):
        return
    raise PreflightCompressionTimedOut(
        "Context compression timed out before it could commit while the request "
        f"was still approximately {request_tokens:,} tokens. The provider call "
        "was not sent. Run /compress and wait for it to finish, then retry."
    )


def _fail_closed_on_insufficient_progress(agent, request_tokens: int) -> None:
    """Stop an over-window turn the moment preflight proves it cannot shrink the session, with
    "start a new session" guidance, instead of sending a request the model cannot accept.

    ``_fail_closed_after_preflight_timeout`` only stops a turn whose compression wait timed out. A
    pass that ran and reclaimed nothing (or under 5%) on a request still above the model window used
    to fall through to the provider call: the provider rejected it, the overflow handler forced
    another compression pass, and each pass re-waited its budget while the UI sat blocked (#116472:
    ~356k tokens on a 131k window). Only a ``True`` verdict fails closed — an unknown window or a
    fitting request keeps the send-as-is behaviour — and a pass skipped by the summary-failure cooldown
    or aborted by a summary call that failed (backend down) proves nothing about the session (#176344).
    """
    from agent.compaction.conversation_compression import compression_blocked_transiently, request_exceeds_model_window
    from agent.turn_overflow import _pass_proved_nothing

    if request_exceeds_model_window(agent, request_tokens) is not True:
        return
    if compression_blocked_transiently(agent) or _pass_proved_nothing(agent):
        return
    window = agent.context_compressor.context_length
    raise PreflightCompressionTimedOut(
        "Context compression could not bring this session under the model's context window "
        f"(~{request_tokens:,} tokens vs {window:,}). The provider call was not "
        "sent. Start a new session with /new; this session is too large to compress further."
    )


def _review_fork_first_request_pending(agent: Any) -> bool:
    """Whether a detached review fork has yet to send its first provider request: it
    replays the parent's FULL snapshot as a warm cache read, so compaction must wait
    for that first response. Dormant without the attribute."""
    return bool(
        getattr(agent, "_review_defer_compaction_before_first_response", False)
        and not getattr(agent, "_turn_received_provider_response", False)
    )


def _compression_warrants_another_preflight_pass(
    orig_tokens: int, new_tokens: int, threshold_tokens: int
) -> bool:
    """Another immediate summary only if still over threshold AND the previous pass cut
    tokens by >5%."""
    return new_tokens >= threshold_tokens and orig_tokens > 0 and new_tokens < orig_tokens * 0.95


def _should_run_preflight_estimate(
    messages: list[dict[str, Any]], protect_first_n: int, protect_last_n: int, threshold_tokens: int,
    real_prompt_tokens: int = 0,
) -> bool:
    """Cheap gate for the (expensive) full preflight estimate: message count exceeds the
    protected ranges, OR a rough char-based estimate crosses the threshold (few-but-huge
    case), OR the provider's own count for the last request already crossed it. The
    estimator undercounts by design (omits system/tools) so one large base64 image is not
    mistaken for ~250K tokens, which leaves a short transcript whose system prompt and tool
    schemas carry the request over the threshold invisible to both other arms (#181570).
    ``real_prompt_tokens`` is ``ContextCompressor.last_real_prompt_tokens``: a non-int
    (a mock, a stub engine's ``None``) is no reading, and the arm can only open the gate."""
    is_count = isinstance(real_prompt_tokens, int) and not isinstance(real_prompt_tokens, bool)
    measured = real_prompt_tokens if is_count else 0
    return (
        len(messages) > protect_first_n + protect_last_n + 1
        or estimate_messages_tokens_rough(messages) >= threshold_tokens
        or measured >= threshold_tokens
    )


def _should_idle_compact(
    *, enabled: bool, idle_after_seconds: int, idle_gap_seconds: float, tokens: int,
    floor_tokens: int, cooldown_active: bool, last_compaction_tokens: int = 0,
) -> bool:
    """Pure predicate: idle compaction fires after a wall-clock gap of
    ``idle_after_seconds`` (opt-in, <= 0 disables), independent of ``threshold_tokens``;
    never at/below ``floor_tokens`` or during a compression-failure cooldown.

    ``floor_tokens`` (``threshold_tokens × summary_target_ratio``) is a theoretical target a
    real pass routinely misses (system prompt, tool schemas and protected head/tail are
    incompressible), so a session compacted to above it would re-summarise on every idle
    resume without growing. ``last_compaction_tokens`` — what the previous pass actually
    produced (``ContextCompressor.last_compression_rough_tokens``, same rough shape as
    ``tokens``) — raises the floor to ``last + floor_tokens`` so the transcript must gain a
    floor's worth of NEW content first. ``0`` (nothing compacted yet / counter reset) keeps
    the original semantics exactly.

    A session that compacted to well above that target therefore stays above it forever, so every later idle
    resume re-runs a full summarisation over a transcript that has not grown — minutes of silently blocked
    prompt on a slow route, reclaiming nothing (#97239).
    """
    if not enabled or idle_after_seconds <= 0 or idle_gap_seconds < idle_after_seconds or cooldown_active:
        return False
    effective_floor = floor_tokens
    if last_compaction_tokens > 0:
        effective_floor = max(effective_floor, last_compaction_tokens + floor_tokens)
    return tokens > effective_floor


@dataclass
class TurnContext:
    """Values produced by the turn prologue and consumed by the turn loop."""

    user_message: str  # sanitized inbound message (surrogates stripped)
    original_user_message: Any  # clean text for transcripts / memory queries (no nudges)
    messages: list[dict[str, Any]]  # working list for this turn (loop appends to it)
    conversation_history: Optional[list[dict[str, Any]]]  # None after rotation
    active_system_prompt: Optional[str]  # may be rebuilt by compression
    effective_task_id: str
    turn_id: str
    current_turn_user_idx: int  # index of the current user turn within ``messages``
    should_review_memory: bool = False  # post-turn memory review should fire
    plugin_user_context: str = ""  # ``pre_llm_call`` context (appended to user message)
    plugin_block_message: str = ""  # ``pre_llm_call`` veto: the turn ends with this, no inference
    ext_prefetch_cache: str = ""  # external-memory prefetch, reused across iterations
    turn_recall: TurnRecall = field(default_factory=TurnRecall)  # what each request still sends of it
    preflight_compression_blocked: bool = False  # immediate retry proved ineffective
    spoken_reply_note: str = ""  # this turn's spoken-reply note (also merged into plugin_user_context)


def _persist_under_lock(agent: Any, fn, failure_msg: str, pending_cli_message: Any) -> None:
    """Run ``fn`` under the session persist lock (when the agent has one), log-and-swallow
    failures, then drop staged CLI input — unless it is an unmarked handoff kept for a
    close retry (once ``_db_persisted`` the close path must not treat it as pre-worker
    UI input). Eager clearing keeps a preflight crash from leaking stale input."""
    try:
        lock = getattr(agent, "_session_persist_lock", None)
        if lock is None:
            fn()
        else:
            with lock:
                fn()
    except Exception:
        logger.warning(failure_msg, agent.session_id or "none", exc_info=True)
    finally:
        if not isinstance(pending_cli_message, dict) or pending_cli_message.get("_db_persisted"):
            agent._pending_cli_user_message = None


def _publish_runtime_main(agent: Any) -> None:
    """Tell auxiliary_client the live main provider/model for this turn (after primary
    restoration settled the runtime). Never raises: failure loses only the scope."""
    with suppress(Exception):
        from agent.auxiliary_client import set_runtime_main
        from agent.prompt_cache_scope import resolve_prompt_cache_scope_safe
        # Rotation-stable prompt-cache scope (lineage root), memoized per segment; a new
        # session uses the physical id until build_api_kwargs re-resolves.
        # Memoized per segment on the agent, so this is a DB walk at most once per segment — except a
        # brand-new session whose row lands later in turn setup (_ensure_db_session); that first turn falls
        # back to the physical id here and the first build_api_kwargs re-resolves. Stays valid through a
        # mid-turn compression rotation because the lineage root is by definition rotation-invariant
        # (#79017). Resolved with the never-raising variant OUTSIDE the argument list, so a resolution
        # failure can only lose the scope — never the whole runtime binding.
        _cache_scope = resolve_prompt_cache_scope_safe(agent) or ""
        set_runtime_main(
            _str_attr(agent, "provider"), _str_attr(agent, "model"),
            **{k: _str_attr(agent, k) for k in (
                "requested_provider", "base_url", "api_key", "api_mode", "auth_mode", "session_id"
            )},
            cache_scope=_cache_scope,
        )


def _refresh_mcp_tools_between_turns(agent: Any) -> None:
    """Late-connecting MCP servers land in THIS turn's snapshot, before the first API
    call assembles ``tools=``. ``preserve_prefix`` keeps the tool array append-only so a
    flapping ``check_fn`` can't fork the cache."""
    try:
        # An authorization that committed after its connection card closed: same import-cost gate,
        # the module is loaded only in a process that ran a connection operation.
        if "tools.connectors.mcp" in sys.modules:
            from tools.connectors.mcp import adopt_late_connections
            adopt_late_connections(agent)
        if notice := vars(agent).pop("_mcp_left_out_notice", None):
            from agent.credits_tracker import AgentNotice
            agent._emit_notice(AgentNotice(notice, kind="ttl", ttl_ms=30_000, key="mcp.left_out"))
        # Import-cost gate: MCP tools are only registered by code that already imported
        # ``tools.mcp.manager``; not in sys.modules => nothing to do.
        if not getattr(agent, "_skip_mcp_refresh", False) and "tools.mcp.manager" in sys.modules:
            from tools.mcp.manager import has_registered_mcp_tools
            from agent.tool_snapshot import refresh_agent_mcp_tools
            if has_registered_mcp_tools():
                refresh_agent_mcp_tools(agent, quiet_mode=True, preserve_prefix=True)
    except Exception:
        logger.debug("between-turns MCP tool refresh skipped", exc_info=True)


def _bind_turn_identity(
    agent: Any, task_id: Optional[str], stream_callback, persist_user_message: Any,
    persist_user_timestamp: Optional[float], persist_user_platform_id: Optional[str],
) -> tuple[str, str]:
    """Stage callback/persist overrides on the agent and bind this turn's task and turn
    ids. Returns ``(effective_task_id, turn_id)``."""
    agent._stream_callback = stream_callback  # picked up by _interruptible_api_call
    agent._persist_user_message_idx = agent._current_turn_message_uid = agent._current_turn_staged = None
    agent._current_turn_uids = set()  # every message_uid issued this turn (staged row, flushed output rows)
    agent._input_saved_for_compaction = None  # (session_id, row_id) while turn-start compaction runs
    agent._compaction_put_off = False  # set when a pass met rows this turn may not have read
    agent._request_context_row = None  # the wire-only context row of a turn no row proves (build_api_messages)
    begin_turn_token(agent)  # rows this turn appends carry it; only those count as its output
    agent._persist_user_message_override = (  # own copy: caller may pass the live list, which gains parts
        list(persist_user_message) if isinstance(persist_user_message, list) else persist_user_message)
    agent._persist_user_message_live_parts = None  # staged live list length (session_persistence.turn_override)
    agent._persist_user_message_timestamp = persist_user_timestamp
    agent._persist_user_message_platform_id = persist_user_platform_id
    # Unique task_id when not provided isolates VMs between tasks.
    effective_task_id = task_id or str(uuid.uuid4())
    agent._current_task_id = effective_task_id
    agent._process_owner_task_ids = {*getattr(agent, "_process_owner_task_ids", ()), effective_task_id}
    from terminal_backends.process_owner import conversation_home  # health: allow PLC0415 -- the package loads the tool environments
    agent._process_owner_home = conversation_home()  # those ids count in this profile; teardown runs outside its scope
    turn_id = str(getattr(agent, "_relay_pending_turn_id", "") or "") or (
        f"{agent.session_id or 'session'}:{effective_task_id}:{uuid.uuid4().hex[:8]}"
    )
    agent._relay_pending_turn_id = None
    agent._current_turn_id = turn_id
    agent._current_api_request_id = ""
    # Tripwire: warn when this turn starts before the previous turn-end persist
    # (concurrent turns interleave transcript writes). Cleared in _persist_session.
    from agent.agent_runtime_helpers import note_turn_start
    note_turn_start(agent, turn_id)
    return effective_task_id, turn_id


# Per-turn agent state reset at turn start (retry counters, guardrail halt, file-mutation
# verifier). ``_turns_since_memory`` / ``_iters_since_skill`` are deliberately NOT reset.
_PER_TURN_RESET_STATE: tuple[tuple[str, Any], ...] = (
    ("_invalid_tool_retries", 0), ("_invalid_json_retries", 0), ("_malformed_args_recoveries", 0),
    ("_empty_content_retries", 0),
    ("_incomplete_scratchpad_retries", 0), ("_codex_incomplete_retries", 0),
    # Consecutive Codex reasoning-only (no answer, no tool call) responses, kept apart from
    # the aggregate incomplete count so a visible partial resets it (#67321).
    ("_codex_reasoning_only_streak", 0),
    ("_thinking_prefill_retries", 0), ("_post_tool_empty_retried", False), ("_handoff_echo_retried", False),
    ("_empty_response_retry_hint", None),
    ("_edge_page_fast_retry_used", False),
    ("_last_content_with_tools", None), ("_last_content_tools_all_housekeeping", False),
    ("_reused_response_text", None),
    # Answer text no display showed (``_retire_unshown_answer``): an interrupted turn leaves its own behind.
    ("_unshown_answer_parts", None), ("_dropped_answer", None),
    ("_mute_post_response", False), ("_unicode_sanitization_passes", 0),
    ("_tool_guardrail_halt_decision", None),
    ("_harness_metrics_turn", None),
    ("_iteration_budget_warning_injected", False),
    ("_run_budget_wrapup_injected", False), ("_verification_stop_nudges", 0),
    ("_pre_verify_nudges", 0), ("_lsp_turn_end_notes", 0),
    ("_finite_completion_rounds", 0), ("_finite_completion_timed_out", False), ("_finite_completion_deadline", None),
)


def _reset_per_turn_agent_state(agent: Any) -> None:
    """Reset retry counters, guardrails, iteration and run budgets at turn start."""
    for name, value in _PER_TURN_RESET_STATE:
        setattr(agent, name, value)
    agent._turn_file_mutation_paths = set()
    agent._tool_guardrails.reset_for_turn()
    _reset_consol = getattr(agent._memory_store, "reset_consolidation_failures", None)
    if callable(_reset_consol):
        _reset_consol()
    # Expiry clock for build_api_messages: admission time (not the input's platform-event
    # stamp, which can predate admission by minutes), frozen so every request this turn
    # sends identical bytes. Distinct from note_turn_start's _inflight_turn_started, a
    # tripwire slot cleared at persist.
    agent._current_turn_timestamp = time.time()

    # Pre-turn connection health check: clean up dead TCP connections.
    if agent.api_mode != "anthropic_messages":
        with suppress(Exception):
            if agent._cleanup_dead_connections():
                agent._emit_diagnostic_status(
                    "🔌 Detected stale connections from a previous provider "
                    "issue — cleaned up automatically. Proceeding with fresh "
                    "connection."
                )
    # A stale streak against a local server that has since recovered must not fail this turn on arrival.
    with suppress(Exception):
        from agent.chat_completion_local import retry_recovered_local_server
        retry_recovered_local_server(agent)
    # Replay compression warning through status_callback for gateway platforms.
    if agent._compression_warning:
        agent._replay_compression_warning()
        agent._compression_warning = None  # send once
    from agent.status_output import deliver_kept_startup_notices
    deliver_kept_startup_notices(agent)
    if getattr(agent, "_pending_startup_notices", None) or getattr(agent, "_pending_startup_prints", None):
        # gateway: init ran before this turn's callbacks / viewer print sink
        agent._replay_startup_warnings()

    agent.iteration_budget = IterationBudget(agent.max_iterations)
    # Wall-clock run budget: stamped only when configured (one wrap-up notice per run).
    agent._run_budget_started_at = (
        time.time() if getattr(agent, "run_budget_seconds", None) else None
    )
    # Reset the streaming context / think scrubbers at the top of each turn.
    for name in ("_stream_context_scrubber", "_stream_think_scrubber", "_stream_dsml_scrubber", "_stream_handoff_hold"):
        scrubber = getattr(agent, name, None)
        if scrubber is not None:
            scrubber.reset()


def _stage_turn_user_message(
    agent: Any, user_message: Any, persist_user_message: Any,
    persist_user_timestamp: Optional[float], persist_user_platform_id: Optional[str],
    persist_user_display_kind: Optional[str],
    persist_user_display_metadata: Optional[dict[str, Any]],
    persist_user_message_uid: Optional[str] = None,
) -> tuple[dict[str, Any], Any]:
    """Build this turn's user dict, reusing CLI-staged input only when its clean text
    matches this turn (a stale handoff must not replace later input; voice turns
    compare the clean override). Returns ``(user_msg, pending_cli_message)``."""
    pending_cli_message = getattr(agent, "_pending_cli_user_message", None)
    expected_persist_content = (
        persist_user_message if persist_user_message is not None else user_message
    )
    if (
        isinstance(pending_cli_message, dict)
        and pending_cli_message.get("content") == expected_persist_content
    ):
        user_msg = pending_cli_message
        # CLI-staged value is the clean text; restore the API-facing variant (e.g. voice
        # prefix) on the same dict, keeping any close-path durable marker.
        user_msg["content"] = user_message
    else:
        user_msg = {"role": "user", "content": user_message}
        if isinstance(pending_cli_message, dict):
            agent._pending_cli_user_message = None
    # pre_llm_call and turn-start compress() see this dict before the first flush writes its row; the
    # flush writes the dict's uid, so mint it now (a staged dict keeps the uid it already carries).
    # A background notice turn names its wire turn id instead: the persisted row and the
    # ``message.start`` Desktop replays share one identity, so a hydrate-then-replay paints one card.
    supplied_turn_uid = (
        isinstance(persist_user_message_uid, str) and bool(persist_user_message_uid)
        and message_uid_or_none(user_msg) is None)
    if supplied_turn_uid:
        user_msg["message_uid"] = persist_user_message_uid
    # A supplied uid still names this turn's own new prompt row, so the turn owns it: reserving the id keeps a
    # retry after a lost turn-start acknowledgement from inserting the prompt a second time. A CLI prompt that
    # was withdrawn and is re-staged keeps the ownership its first staging recorded.
    from agent.session_persistence import issued_turn_user_uid
    restaged = (user_msg is pending_cli_message
                and issued_turn_user_uid(agent) == (agent.session_id, message_uid_or_none(user_msg)))
    agent._issued_turn_user_uid = (
        (agent.session_id, stamp_message_uid(user_msg))
        if supplied_turn_uid or message_uid_or_none(user_msg) is None or restaged else None)
    # This turn's identity: every current-turn lookup (re-anchor, export, persist override) selects by it.
    agent._current_turn_message_uid, agent._current_turn_staged = message_uid_or_none(user_msg), user_msg
    agent._current_turn_uids = {agent._current_turn_message_uid}  # staged once per turn, right after the reset
    # CLI input is stamped when staged; gateway input may carry the platform event
    # time. Preserve either value and cover any legacy unstamped handoff.
    stamp_message_timestamp(user_msg, timestamp=persist_user_timestamp)

    # Synthesized turns stamp their transcript type so the crash persist writes a typed
    # row; the model still receives role/content unchanged (api_messages strips both).
    if persist_user_display_kind:
        user_msg["display_kind"] = persist_user_display_kind
    if persist_user_display_metadata:
        user_msg["display_metadata"] = persist_user_display_metadata
    from session_rules.display_kinds import declare_user_presentation
    if metadata := declare_user_presentation(user_msg.get("display_kind"), user_msg.get("display_metadata")):
        user_msg["display_metadata"] = metadata
    # A scheduled job's own prompt: transcripts and previews show it instead of the frame around it.
    if job_prompt := _pop_turn_note(agent, "_job_prompt"):
        _set_display_metadata_key(user_msg, JOB_PROMPT, job_prompt)
    # The platform message id survives the turn-start flush; restart drain-window
    # recovery dedups via ``has_platform_message_id`` against this row.
    if persist_user_platform_id is not None:
        user_msg["platform_message_id"] = persist_user_platform_id
    from agent.interrupt_control import name_leftover_row
    name_leftover_row(agent, expected_persist_content, user_msg)
    from agent.voice_turn_route import take_voice_aside
    if mode := take_voice_aside(agent, expected_persist_content):
        _mark_spoken_aside_turn(agent, user_msg, expected_persist_content, mode)
    return user_msg, pending_cli_message


def _mark_spoken_aside_turn(agent: Any, user_msg: dict[str, Any], durable_content: Any, mode: str) -> None:
    """This turn is words said aloud to a voice chat (its surface said so, or it is the asides a voice
    turn ended before taking): ``voice_turn_note`` frames it for *mode*, a chained one's reply is spoken,
    and its row carries ``VOICE_ASIDE_DISPLAY_METADATA_KEY`` so the client keeps speaking the voice turn
    it continues. A row the surface already wrote at submit (``_row_id``) is flagged in place."""
    from agent.voice_turn_route import VOICE_ASIDE_MODES
    agent._voice_aside_turn = mode
    if VOICE_ASIDE_MODES[mode].spoken_reply:
        agent._spoken_reply_pending = True
    metadata = user_msg.get("display_metadata")
    user_msg["display_metadata"] = {
        **(metadata if isinstance(metadata, dict) else {}), VOICE_ASIDE_DISPLAY_METADATA_KEY: True}
    row_id = user_msg.get("_row_id")
    if _turn_session_db(agent) is None or not isinstance(row_id, int):
        return
    from agent.agent_init_session import agent_interface
    store = agent_interface(agent)
    row_session_id = user_msg.get("_submit_row_session_id") or agent.session_id
    flag = {VOICE_ASIDE_DISPLAY_METADATA_KEY: True}
    try:
        if store is not None:
            store.messages.set_user_message_content(row_session_id, row_id, durable_content, display_metadata=flag)
        else:
            agent._session_db.set_user_message_content(row_session_id, row_id, durable_content, flag)
    except Exception:
        logger.warning("voice-aside row flag failed for session=%s", agent.session_id or "none", exc_info=True)


def _hydrate_from_history(agent: Any, conversation_history: Optional[list[Any]]) -> None:
    """Hydrate process-local state from persisted history on the first resumed turn."""
    if not conversation_history:
        return
    if not agent._todo_store.has_items():
        agent._hydrate_todo_store(conversation_history)
    # A live native checkpoint arms this latch while its response is captured.  A
    # restarted agent must recover the same one-response deferral before turn-start
    # compression can rewrite the restored opaque checkpoint.  Reuse the adapter's
    # exact route/issuer/replay filtering and tolerate plugin compressors without the
    # optional hook.
    if agent._user_turn_count == 0:
        # A fresh process has no in-memory anchor; the persisted one is honored only while the
        # restored transcript still carries the priced prefix (see agent/compaction/context_accounting.py).
        restore_usage_anchor(agent, conversation_history)
        note_checkpoint = getattr(
            getattr(agent, "context_compressor", None),
            "note_native_compaction_checkpoint",
            None,
        )
        if callable(note_checkpoint):
            try:
                from agent.codex_responses_adapter import (
                    has_replayable_native_compaction_checkpoint,
                )

                if has_replayable_native_compaction_checkpoint(
                    agent, conversation_history
                ):
                    note_checkpoint()
                    # Restored usage can describe the input that produced this
                    # checkpoint rather than its compacted replay.
                    from agent.compaction.context_accounting import set_usage_anchor

                    set_usage_anchor(agent, None)
            except Exception:
                logger.debug(
                    "restored native checkpoint hydration skipped", exc_info=True
                )
        # Hydrate per-session nudge counters from persisted history.
        prior_user_turns = sum(1 for m in conversation_history if m.get("role") == "user")
        if prior_user_turns > 0:
            agent._user_turn_count = prior_user_turns
            if agent._memory_nudge_interval > 0 and agent._turns_since_memory == 0:
                agent._turns_since_memory = prior_user_turns % agent._memory_nudge_interval


def _tick_memory_nudge(agent: Any) -> None:
    """Count this user turn toward the memory review. The turn's end restarts the counter, so a
    review due on an interrupted turn stays due."""
    if (agent._memory_nudge_interval > 0
            and "memory" in agent.valid_tool_names
            and agent._memory_store):
        agent._turns_since_memory += 1


def _emit_reaction(agent: Any, original_user_message: Any, display_kind: Optional[str] = None) -> None:
    """Cosmetic side-signal: detect an affection reaction so the host can play hearts.
    Token-free, never touches the conversation, never fatal. Only words the user typed
    count: a hidden prompt or an expanded skill body is app/skill text, not affection."""
    reaction_callback = getattr(agent, "reaction_callback", None)
    if reaction_callback is None or display_kind == "hidden":
        return
    with suppress(Exception):
        from agent.reactions import detect_reaction
        from session_rules.turns import describe_skill_invocation

        if describe_skill_invocation(original_user_message) is not None:
            return

        kind = detect_reaction(original_user_message)
        if kind:
            reaction_callback(kind)


def _ensure_session_row(agent: Any, pending_cli_message: Any) -> None:
    """Create the DB row now (system prompt populated => non-NULL) and BEFORE preflight
    compression: compaction/rotation INSERTs reference this row under PRAGMA
    foreign_keys=ON. Idempotent; the user-turn crash persist runs later."""
    _persist_under_lock(
        agent, agent._ensure_db_session,
        "Turn-start session row creation failed for session=%s", pending_cli_message,
    )


# ``turn_exit_reason`` of a turn a ``pre_llm_call`` hook vetoed before any inference request, and
# the stored ``content`` of the vetoed user row (what the user typed is display-only metadata).
PRE_LLM_BLOCK_EXIT_REASON = "blocked_by_plugin_pre_llm_call"


def _withhold_blocked_prompt(agent: Any, turn_user_msg: dict[str, Any], typed: Any) -> None:
    """Store a vetoed prompt as the withheld placeholder. ``content`` is what compaction,
    session_search, memory providers and background review read, so the placeholder is the row's
    content (and the persist override, so no flush restores the typed text); what the user typed is
    kept only in ``display_metadata`` for transcript views. A row another writer materialized first
    (the TUI/Desktop submit-time row) is rewritten in place under the persist lock. A row merged with
    an earlier compaction handoff keeps the handoff and an unanswered earlier message merged into the
    row keeps its text; only this turn's ask becomes the placeholder."""
    from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
    from session_rules.turns import _handoff_only_content, _durable_content
    from agent.message_metadata import WITHHELD_PROMPT
    from agent.session_persistence import _content_with_turn_override, _persist_lock, _turn_override
    from session_rules.turns import MERGED_TURN_SPANS

    content, spans = turn_user_msg.get("content"), None
    if turn_user_msg.get(COMPRESSED_SUMMARY_METADATA_KEY):
        handoff = flatten_message_text(_handoff_only_content(content)).strip()
        withheld = f"{handoff}\n\n{PRE_LLM_BLOCK_WITHHELD_PROMPT}" if handoff else PRE_LLM_BLOCK_WITHHELD_PROMPT
    else:
        turn_uid = agent._current_turn_message_uid
        typed = _content_with_turn_override(turn_user_msg, content, typed, turn_uid)
        withheld, spans = _turn_override(turn_user_msg, content, PRE_LLM_BLOCK_WITHHELD_PROMPT, turn_uid)
    metadata = turn_user_msg.get("display_metadata")
    metadata = {**(metadata if isinstance(metadata, dict) else {}), WITHHELD_PROMPT: str(_durable_content(typed) or "")}
    # The vetoed text never reaches providers: the typed-ask stamp goes from the dict and (a null merges
    # as a delete) from the row.
    metadata.pop(TYPED_ASK, None)
    agent._persist_user_message_override = PRE_LLM_BLOCK_WITHHELD_PROMPT
    with _persist_lock(agent):
        turn_user_msg["content"] = withheld
        turn_user_msg.pop("api_content", None)
        if spans is None:
            turn_user_msg.pop(MERGED_TURN_SPANS, None)
        else:
            turn_user_msg[MERGED_TURN_SPANS] = spans
        turn_user_msg["display_metadata"] = metadata
        _db = _turn_session_db(agent)
        _row_id = turn_user_msg.get("_row_id")
        if _db is None or not isinstance(_row_id, int):
            return
        from agent.agent_init_session import agent_interface
        _store = agent_interface(agent)
        # A submit-time row is addressed under the session that wrote it (a rotation may follow).
        _row_session_id = turn_user_msg.get("_submit_row_session_id") or agent.session_id
        try:
            if _store is not None:
                _store.messages.set_user_message_content(_row_session_id, _row_id, withheld,
                                                         display_metadata={**metadata, TYPED_ASK: None})
            else:
                _db.set_user_message_content(_row_session_id, _row_id, withheld, {**metadata, TYPED_ASK: None})
        except Exception:
            logger.warning("withheld-prompt rewrite failed for session=%s", agent.session_id or "none", exc_info=True)


def _collect_pre_llm_call_context(
    agent: Any, *, effective_task_id: str, turn_id: str, original_user_message: Any,
    messages: list[Any], conversation_history: Optional[list[Any]], blocks: Optional[list[str]] = None,
) -> str:
    """Run ``pre_llm_call`` plugins; their context is injected into the user message
    (never the system prompt). Oversized per-hook context is spilled to disk so a
    runaway plugin can't inflate every subsequent turn's prompt. Each
    ``{"action": "block", "message": ...}`` veto is appended to ``blocks`` (#57364); one
    without a message is ignored, as for ``pre_tool_call``."""
    if getattr(agent, "_persist_disabled", False):
        return ""
    try:
        from hermes_cli.lifecycle import invoke_hook as _invoke_hook
        from agent.turn_observer_lifecycle import mark_turn_started
        platform = getattr(agent, "platform", None) or ""
        mark_turn_started(
            agent, session_id=agent.session_id, task_id=effective_task_id, turn_id=turn_id,
            model=agent.model, platform=platform,
        )
        _pre_results = _invoke_hook(
            "pre_llm_call",
            session_id=agent.session_id,
            task_id=effective_task_id,
            turn_id=turn_id,
            user_message=original_user_message,
            conversation_history=list(messages),
            is_first_turn=(not bool(conversation_history)),
            model=agent.model,
            platform=platform,
            parent_session_id=getattr(agent, "_parent_session_id", None) or "",
            sender_id=hook_sender_id(agent, opener=True),
        )
        try:
            # Spill oversized per-hook context to disk so a runaway plugin can't inflate every subsequent
            # turn's prompt. Ported from openai/codex PR #21069 ("Spill large hook outputs from context").
            from agent.hook_output_spill import (
                get_spill_config as _spill_cfg, spill_if_oversized as _spill_if_oversized
            )
            from tools.results import budget_for_context_window
            _window = getattr(getattr(agent, "context_compressor", None), "context_length", None)
            _spill_config_cached = _spill_cfg(budget_for_context_window(_window).default_result_size)
        except Exception:
            _spill_if_oversized = None  # type: ignore[assignment]
            _spill_config_cached = None
        _ctx_parts: list[str] = []
        for r in _pre_results:
            if isinstance(r, dict) and r.get("action") == "block":
                _msg = r.get("message")
                if blocks is not None and isinstance(_msg, str) and _msg.strip():
                    blocks.append(_msg.strip())
                continue
            if isinstance(r, dict) and r.get("context"):
                _piece = str(r["context"])
            elif isinstance(r, str) and r.strip():
                _piece = r
            else:
                continue
            if _spill_if_oversized is not None:
                try:
                    _piece = _spill_if_oversized(
                        _piece, session_id=agent.session_id, source="plugin hook output",
                        config=_spill_config_cached,
                    )
                except Exception as _spill_exc:
                    logger.warning("hook context spill failed: %s", _spill_exc)
            _ctx_parts.append(_piece)
        return "\n\n".join(_ctx_parts)
    except Exception as exc:
        logger.warning("pre_llm_call hook failed: %s", exc)
    return ""


def _merge_gateway_notes(
    agent: Any, messages: list[Any], current_turn_user_idx: int, plugin_user_context: str, spoken_note: str,
    turn_start_session_id: str = ""
) -> str:
    """Must-deliver per-turn notes ride the user-message injection channel (one-shot) so the
    ephemeral system prompt stays byte-stable: the spoken-turn note, the gateway's staged notes, plugin go-live notices no
    tool result carried, then the surface-switch correction. Multimodal (list) content can't take the
    string sidecar — append a durable text part instead, except the memory note, which must not become
    the user's text (``_stamp_multimodal_memory_note``)."""
    forward_lsp_verdicts(agent)  # late LSP verdicts on last turn's edits ride the plugin-notice queue
    _gw_turn_content = (
        messages[current_turn_user_idx].get("content")
        if 0 <= current_turn_user_idx < len(messages)
        and isinstance(messages[current_turn_user_idx], dict)
        else None
    )
    _turn_notes = "\n\n".join(
        part for part in (spoken_note, consume_gateway_turn_context_notes(agent), pop_plugin_notices(agent),
                          consume_surface_switch_note(agent), consume_skills_index_note(agent),
                          consume_cron_session_notes(agent, turn_start_session_id),
                          "" if isinstance(_gw_turn_content, list) else _pop_turn_note(agent, "_memory_note")) if part
    )
    if not _turn_notes:
        return plugin_user_context
    if isinstance(_gw_turn_content, list):
        _stamp_typed_ask_once(agent, messages[current_turn_user_idx])
        append_notes_to_multimodal_content(_gw_turn_content, _turn_notes)
        return plugin_user_context
    return (
        plugin_user_context + "\n\n" + _turn_notes if plugin_user_context else _turn_notes
    )


def _bind_interrupt_scope(agent: Any) -> None:
    """Record the execution thread so interrupt()/clear_interrupt() scope the tool-level
    signal to THIS agent's thread; clear stale state, preserving a pending interrupt."""
    agent._execution_thread_id = threading.current_thread().ident
    _set_interrupt(False, agent._execution_thread_id)
    if agent._interrupt_requested:
        _set_interrupt(
            True, agent._execution_thread_id, reason=getattr(agent, "_tool_interrupt_reason", None)
        )
    else:
        agent._interrupt_message = None
        agent._tool_interrupt_reason = None
    agent._interrupt_thread_signal_pending = False


def _memory_query_text(original_user_message: Any) -> str:
    """Semantic text of the turn for memory queries: a multimodal (list) turn carries its text
    in parts, so keying off ``isinstance(str)`` collapsed it to ``""`` and ``is_trivial_prompt``
    skipped prefetch entirely. An image-only turn still flattens to ``""`` (trivial)."""
    if isinstance(original_user_message, (str, list)):
        return flatten_message_text(original_user_message)
    return ""


def _previous_user_message_text(conversation_history: Optional[list[Any]]) -> str:
    """Semantic text of the last real user message in the history a turn starts from (``""`` on a first turn).
    The contract providers see is ``MemoryProvider.on_turn_start``; this is how the value is found.

    Read before the turn appends its own message or turn-start compaction rebinds the history: in-place
    compaction hands back a list that already ends in this turn's message, and rotation hands back none.
    Remove gateway timestamps before checking the merge boundary. A snapshot that absorbed a later
    request is no longer pure scaffolding. A /steer row is matched by
    its marker (replay drops its type). A compaction carrier yields the ask it wraps; an image-only turn ends
    the search with ``""``. A multimodal turn's injected context sits in its parts, so its ask is read from
    the ``TYPED_ASK`` stamp; an older row without one has only the memory fence stripped."""
    from agent.compaction.context_compressor import user_originated_turn_view
    from agent.compaction._scaffolding import is_user_role_scaffolding, without_merged_todo_snapshot
    from agent.prompt_builder import STEER_MARKER_OPEN
    from gateway.message_timestamps import strip_leading_message_timestamps

    for message in reversed(conversation_history or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and (clean := strip_leading_message_timestamps(content)[0]) != content:
            message = {**message, "content": clean}
            # Stripping the timestamp also consumes leading whitespace from the first request.
            if isinstance(prefix := message.get(MERGED_TURN_PREFIX), str):
                message[MERGED_TURN_PREFIX] = strip_leading_message_timestamps(prefix)[0].lstrip()
        message = without_merged_todo_snapshot(message)
        if flatten_message_text(message.get("content")).lstrip().startswith(STEER_MARKER_OPEN):
            continue
        if not is_user_role_scaffolding(message) and (live_view := user_originated_turn_view(message)) is not None:
            ask = typed_ask_text(message)
            if ask is None:
                ask = _memory_query_text(live_view.get("content"))
            # A gateway renders the timestamp into the live text, so a carrier's ask or the stamp can carry one.
            return sanitize_context(strip_leading_message_timestamps(ask)[0]).strip()
    return ""


def _memory_turn_start_and_prefetch(
    agent: Any, original_user_message: Any, turn_author: Optional[dict[str, Any]], previous_message: str,
) -> str:
    """Notify memory providers of the new turn, then prefetch external memory once
    before the tool loop (skipped on trivial prompts with no semantic signal).
    Returns the FULL recall, kept for the whole turn: every request judges what of it to send
    (``request_recall``), so a same-turn compaction that drops an earlier copy re-sends it.
    ``""`` when nothing was recalled."""
    if not agent._memory_manager:
        return ""
    _query = _memory_query_text(original_user_message)
    # The author rides along so a provider can attribute THIS turn, not whoever opened the session.
    _author = turn_author if isinstance(turn_author, dict) else {}
    with suppress(Exception):
        agent._memory_manager.on_turn_start(
            agent._user_turn_count, _query,
            model=getattr(agent, "model", "") or "",
            author_id=_author.get("id") or None, author_name=_author.get("name") or None,
            author_is_bot=bool(_author.get("is_bot")),
            previous_message=previous_message,
        )
    ext_prefetch_cache = ""
    with suppress(Exception):
        if is_trivial_prompt(_query):
            agent._memory_manager.skip_prefetch()
        else:
            ext_prefetch_cache = agent._memory_manager.prefetch_all(_query, session_id=agent.session_id) or ""
    return ext_prefetch_cache


def _record_voice_transcript(agent: Any, msg: dict[str, Any]) -> None:
    """Record the spoken exchange this turn's voice note carries (set with the note by
    gateway/session_surface.py or tui_gateway/prompt_turn.py) on the user row, as structured data
    compaction reads instead of parsing ``api_content`` (#160155). One-shot, in every API mode: the
    flush writes it on a fresh row, and a row another writer materialized first is merged by id."""
    spoken = (getattr(agent, "_voice_live_transcript", "") or "").strip()
    agent._voice_live_transcript = ""
    if not spoken:
        return
    msg["display_metadata"] = {**(msg.get("display_metadata") or {}), VOICE_TRANSCRIPT_METADATA_KEY: spoken}
    from agent.agent_init_session import agent_interface
    from agent.session_persistence import _persist_lock
    with _persist_lock(agent):  # ``_row_id`` is written back under this lock (see _stamp_api_content_sidecar)
        row_id, store = msg.get("_row_id"), agent_interface(agent)
        if not isinstance(row_id, int) or store is None:
            return
        try:
            store.messages.merge_message_display_metadata(
                agent.session_id, row_id, display_kind=None, display_metadata={VOICE_TRANSCRIPT_METADATA_KEY: spoken})
        except Exception:
            logger.warning("voice transcript backfill failed for session=%s", agent.session_id or "none", exc_info=True)


def _stamp_turn_user_row(
    agent: Any, messages: list[Any], idx: int, ext_prefetch_cache: str, plugin_user_context: str,
    plugin_block_message: Any, original_user_message: Any, *, preflight_compressed: bool,
) -> None:
    """What the turn's user row records beside its content: the withheld prompt, the injected context
    (sidecar skipped for codex_app_server; list content carries it as a part in every mode) and, in
    every mode, the spoken transcript of a live-voice delegation."""
    if not (0 <= idx < len(messages) and messages[idx].get("role") == "user"):
        return
    memory_context.clear_row_recall_origin(agent, messages[idx])  # only this turn's own injection may stamp it
    if plugin_block_message:
        _withhold_blocked_prompt(agent, messages[idx], original_user_message)
        return
    if isinstance(messages[idx].get("content"), list):
        _append_multimodal_context(agent, messages[idx], ext_prefetch_cache, plugin_user_context,
                                   preflight_compressed=preflight_compressed)
        _stamp_multimodal_memory_note(agent, messages[idx])
    elif getattr(agent, "api_mode", None) != "codex_app_server":
        _stamp_api_content_sidecar(agent, messages, idx, ext_prefetch_cache, plugin_user_context,
                                   preflight_compressed=preflight_compressed)
    _record_voice_transcript(agent, messages[idx])


def _stamp_api_content_sidecar(
    agent: Any, messages: list[Any], current_turn_user_idx: int, ext_prefetch_cache: str,
    plugin_user_context: str, *, preflight_compressed: bool,
) -> None:
    """api_content sidecar — persist what you send: injected context lives only in the
    API copy, so stamp the exact sent bytes on the live dict for replay."""
    _turn_user_msg = messages[current_turn_user_idx]
    live_content = _turn_user_msg.get("content")
    from agent.session_persistence import _persist_lock, durable_user_row_content
    # Match the row the flush wrote (persist override = clean transcript), not the live bytes.
    durable_content, _api_content = durable_user_row_content(
        agent, _turn_user_msg, live_content,
        compose_user_api_content(live_content or "", ext_prefetch_cache, plugin_user_context),
    )
    if _api_content is None or _api_content == durable_content:
        return
    _turn_user_msg["api_content"] = _api_content
    _origin = memory_context.stamp_recall_origin(_turn_user_msg, ext_prefetch_cache)

    # When another writer materialized this turn's user row BEFORE the sidecar existed — in-place
    # preflight compaction, or a close/early flush that raced the prologue (#102194) — the crash
    # persist marker-skips the message and the stamp never reaches the DB, so the next turn replays
    # clean content and the request prefix diverges here. Both writers stamp ``_row_id`` on the live
    # dict, which is at once the proof a row exists and the address to update.
    #
    # Never widen this to an unconditional positional backfill — see set_latest_user_api_content.
    #
    # ``_row_id`` is read under ``_session_persist_lock``: a close flush holds it while it commits
    # the row and only then writes ``_row_id`` back (``sync_flushed_message_markers``). Read outside
    # it, the stamp can land in between, see no id, return — and the flush then marks the message
    # persisted with ``api_content = NULL``, leaving no writer to correct the row.
    with _persist_lock(agent):
        _row_id = _turn_user_msg.get("_row_id")
        _in_place_compacted = preflight_compressed and bool(getattr(agent, "_last_compaction_in_place", False))
        _db = _turn_session_db(agent)
        if _db is None or not (isinstance(_row_id, int) or _in_place_compacted):
            return
        from agent.agent_init_session import agent_interface
        _store = agent_interface(agent)
        _db = _store.messages if _store is not None else _db
        try:
            if isinstance(_row_id, int):
                _db.set_message_api_content(agent.session_id, _row_id, durable_content, _api_content)
                memory_context.persist_recall_origin(agent, _db, _row_id, _origin)
            else:
                # No address for the provenance: the reloaded row's recall is re-sent once (conservative).
                # Compacted copies carry no row id; positional is safe only because
                # archive_and_compact just made this message the newest active user row.
                _db.set_latest_user_api_content(agent.session_id, durable_content, _api_content)
        except Exception:
            logger.warning("api_content backfill failed for session=%s", agent.session_id or "none", exc_info=True)


def _stamp_multimodal_memory_note(agent: Any, turn_user_msg: dict[str, Any]) -> None:
    """The memory note of an image turn: the sidecar is the parts' text projection plus the note, and
    ``wire_content`` puts the parts back. After ``_append_multimodal_context``, whose row rewrite clears the
    sidecar; same ``_row_id``-under-lock backfill."""
    if not (note := _pop_turn_note(agent, "_memory_note")):
        return
    from agent.agent_init_session import agent_interface
    from agent.session_persistence import _persist_lock, durable_user_row_content
    from session_rules.turns import _durable_content

    content = turn_user_msg["content"]
    shown = _durable_content(content) or ""
    turn_user_msg["api_content"] = f"{shown}\n{note}"
    with _persist_lock(agent):
        _row_id, _db = turn_user_msg.get("_row_id"), _turn_session_db(agent)
        if _db is None or not isinstance(_row_id, int):
            return
        _store = agent_interface(agent)
        _db = _store.messages if _store is not None else _db
        clean = _durable_content(durable_user_row_content(agent, turn_user_msg, content, None)[0])
        try:
            # The row keeps its writer's shape (a flush's projection, compaction's parts); only a match is written.
            any(_db.set_message_api_content(agent.session_id, _row_id, stored, turn_user_msg["api_content"])
                for stored in (shown, clean, content))
        except Exception:
            logger.warning("memory note backfill failed for session=%s", agent.session_id or "none", exc_info=True)


def _append_multimodal_context(
    agent: Any, turn_user_msg: dict[str, Any], ext_prefetch_cache: str, plugin_user_context: str,
    *, preflight_compressed: bool,
) -> None:
    """Multimodal (list) content takes no string sidecar: the turn's context becomes a durable
    text part on the current turn's live list (the gateway must-deliver-note channel, #71998),
    so wire, persisted row, compaction and replay all carry the same parts. Runs once per turn,
    before the first request; historical rows are never touched.

    A user row another writer materialized BEFORE the prologue (in-place preflight compaction,
    a close/early flush that raced it) is updated in place: the crash persist marker-skips that
    message, so without this a resumed session replays a view the model never saw. Same
    ``_row_id``-under-lock protocol as the string sidecar backfill; the row keeps its writer's
    shape (compaction inserted the raw parts, a flush the text projection)."""
    _mm_ctx = memory_context.compose_multimodal_context_part(ext_prefetch_cache, plugin_user_context)
    if _mm_ctx:
        _stamp_typed_ask_once(agent, turn_user_msg)
        memory_context.stamp_recall_origin(turn_user_msg, ext_prefetch_cache)
    # A stamp means injected context landed on the parts (here or as gateway notes): backfill either way.
    appended = append_notes_to_multimodal_content(turn_user_msg.get("content"), _mm_ctx)
    if not appended and typed_ask_text(turn_user_msg) is None:
        return
    from agent.session_persistence import _persist_lock, durable_user_row_content
    from session_rules.turns import _durable_content

    with _persist_lock(agent):
        _row_id = turn_user_msg.get("_row_id")
        _db = _turn_session_db(agent)
        if _db is None or not isinstance(_row_id, int):
            return
        from agent.agent_init_session import agent_interface
        _store = agent_interface(agent)
        _db = _store.messages if _store is not None else _db
        _in_place_compacted = preflight_compressed and bool(getattr(agent, "_last_compaction_in_place", False))
        # The row holds the persist override's parts (never an API-only reply note) plus what the turn gained.
        content = durable_user_row_content(agent, turn_user_msg, turn_user_msg["content"], None)[0]
        content = content if _in_place_compacted else _durable_content(content)
        try:
            _origin = memory_context.recall_origin_digests(turn_user_msg)
            _db.set_user_message_content(agent.session_id, _row_id, content, typed_ask_fields(turn_user_msg) if not _origin
                                         else {**(typed_ask_fields(turn_user_msg) or {}), memory_context.RECALL_ORIGIN: _origin})
        except Exception:
            logger.warning("multimodal context backfill failed for session=%s", agent.session_id or "none", exc_info=True)


def save_input_before_compaction(
    agent: Any, messages: list[Any], conversation_history: Optional[list[Any]],
) -> bool:
    """Write this turn's input before turn-start compaction asks for a summary: a process that dies during
    that call must not take the only copy with it. Later writers address the row by ``_row_id``, so it is
    written once and ``api_content`` still reaches it. No tip adoption or session-row heal here:
    compaction's own rotation check and the turn-start persist decide those with the full transcript.

    False when the input is not known to be saved: the caller skips this compaction. A write that raised is
    first looked up (``_settle_unacknowledged_input``) and repeated once only if the store has no such row."""
    from agent.agent_init_session import agent_interface
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.session_persistence import SessionPersistenceMixin, _persist_lock

    if not isinstance(agent, SessionPersistenceMixin):
        return True  # no transcript of its own to write
    staged = agent._current_turn_staged
    if staged is None or staged.get(_DB_PERSISTED_MARKER) or not any(m is staged for m in messages):
        return True  # already durable, or an earlier pass replaced the rows and saved them itself
    with _persist_lock(agent):
        for last_try in (False, True):
            saved = agent._flush_messages_to_session_db_unlocked(messages, conversation_history, _adoption_budget=0)
            if saved is not False:
                break
            cause = getattr(agent, "_last_persistence_error_cause", None)
            if cause == "compression_closed":
                return True  # refused, not lost: compaction adopts the live continuation without a summary
            if agent_interface(agent) is not None:
                agent._unsettled_input = (agent.session_id, staged)
            # A worker's store replays its own journal; a lock wait already ran its full patience.
            if last_try or agent._unsettled_input is None or cause == "locked":
                logger.warning("compaction skipped: this turn's input is not saved yet (session=%s)", agent.session_id)
                return False
        if saved is not True:
            return True  # this agent does not persist
        agent._input_saved_for_compaction = (agent.session_id, staged.get("_row_id"))
        if agent._pending_cli_user_message is staged:
            agent._pending_cli_user_message = None
    return True


def _withdraw_refused_input(agent: Any, exc: PreflightCompressionTimedOut, pending_cli_message: Any) -> None:
    """A turn refused before any request leaves no input row (#7100), else each retry of an over-window chat
    adds another copy. Only the row ``save_input_before_compaction`` wrote: a pass that committed already
    replaced or handed off that row, so its transcript is left alone."""
    from agent.agent_init_session import agent_interface
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.message_metadata import DB_ROW_SNAPSHOT
    from agent.session_persistence import _db_flush_uid_sets, _persist_lock

    session_id, row_id = agent._input_saved_for_compaction or (None, None)
    if session_id != agent.session_id or not isinstance(row_id, int):
        return
    store, staged = agent_interface(agent), agent._current_turn_staged
    if store is None:
        exc.unsent_row_id = row_id
        return
    with _persist_lock(agent):
        try:
            if store.messages.resolve_active_row_id(session_id, row_id) != row_id:
                return  # an in-place pass already replaced it: the input is saved in the compacted chat
            store.messages.deactivate_message(session_id, row_id)
        except Exception:
            logger.warning("refused input could not be withdrawn for session=%s", session_id, exc_info=True)
            return
        for key in (_DB_PERSISTED_MARKER, "_row_id", DB_ROW_SNAPSHOT):
            staged.pop(key, None)
        _db_flush_uid_sets(agent)[0].discard(agent._current_turn_message_uid)
        agent._db_flush_scan_prefix = None
        if pending_cli_message is staged:
            agent._pending_cli_user_message = staged


def _persist_turn_start(
    agent: Any, messages: list[Any], conversation_history: Optional[list[Any]],
    pending_cli_message: Any,
) -> None:
    """Crash-resilience: persist the inbound user turn once, with final api_content,
    before the first LLM call. Same critical section as CLI close persistence; retries
    the row create if the pre-compression attempt failed transiently."""
    def _ensure_and_persist() -> None:
        agent._ensure_db_session()
        agent._persist_session(messages, conversation_history)

    _persist_under_lock(
        agent, _ensure_and_persist,
        "Early turn-start session persistence failed for session=%s", pending_cli_message,
    )


@one_skills_walk_per_turn()
def build_turn_context(
    agent, user_message: Any, system_message: Optional[str],
    conversation_history: Optional[list[dict[str, Any]]], task_id: Optional[str], stream_callback,
    persist_user_message: Optional[Any], persist_user_timestamp: Optional[float]=None,
    persist_user_platform_id: Optional[str]=None, *, persist_user_display_kind: Optional[str]=None,
    persist_user_display_metadata: Optional[dict[str, Any]]=None,
    persist_user_message_uid: Optional[str]=None, turn_author: Optional[dict[str, Any]]=None,
    restore_or_build_system_prompt,
    install_safe_stdio, sanitize_surrogates, summarize_user_message_for_log, set_session_context,
    set_current_write_origin,
    title_user_message: Optional[str]=None,
) -> TurnContext:
    """Run the once-per-turn setup and return the loop's input context.

    Helpers are passed in to avoid an import cycle with ``agent.conversation_loop``.
    Order matters: the DB session row is created only AFTER the system prompt is built
    (else it persists system_prompt=NULL and costs a cache miss) and BEFORE preflight
    compression."""
    # The updater imports transcript helpers here without the full prompt builder.
    from agent.surface_switch import stage_turn_reply_surface
    from agent.compaction.turn.preflight_flow import CompactionOutcome, run_turn_start_compaction

    turn_trace_mark("prompt_start")
    # Guard stdio against OSError from broken pipes (systemd/headless/daemon).
    install_safe_stdio()

    # Reset first: a cached gateway agent must never carry the previous turn's bot author into a human turn.
    turn_author = parse_turn_author(turn_author)
    agent._turn_author = turn_author

    # A session an older build rotated: adopt its live continuation (or reopen an orphan) before binding log/turn
    # ids or copying client history, so everything in this turn belongs to the canonical tip.
    recovered_history = recover_rotated_compression_session(agent)
    if recovered_history is not None:
        conversation_history = recovered_history
        record_data_use(data_use_requirement(recovered_history))  # the turn's floor was seeded from the stale history
    # After recovery, so the bot-to-bot chain is keyed by the session id this turn's sends use.
    from agent.bot_chain import on_turn_start as _bot_chain_turn_start
    _bot_chain_turn_start(agent, turn_author, persist_user_display_kind, persist_user_message or user_message)
    # Set every turn so a cached agent never carries a wake turn's kind into the human turn after it.
    agent._turn_display_kind = persist_user_display_kind

    # Tag log records on this thread with the session ID for ``hermes logs``; bind the
    # skill write-origin ContextVar; restore the primary runtime after a fallback turn.
    # NOTE: the DB session row is created later, AFTER the system prompt is restored/built (see
    # _ensure_db_session() below the system-prompt block). Creating it here — before _cached_system_prompt
    # is populated — inserts a row with system_prompt=NULL on a fresh API/gateway agent that carries
    # client-managed history, which then trips the "stored system prompt is null; rebuilding from scratch"
    # warning and a needless first-turn prefix cache miss. (Issue #45499.)
    set_session_context(agent.session_id)
    set_current_write_origin(getattr(agent, "_memory_write_origin", "assistant_tool"))
    from tools.skill_provenance import set_review_attended
    set_review_attended(getattr(agent, "_review_attended", False))
    agent._restore_primary_runtime()
    from agent.fallback_notice import fallback_notice_hidden, surface_hidden_fallback
    surface_hidden_fallback(agent)
    if getattr(agent, "_pending_fallback_notice", None) and not fallback_notice_hidden(agent):
        # A switch decided before this turn (primary credentials failed at build) is announced before the
        # turn starts, like an in-turn switch is announced when it happens: never after the answer. A
        # background wake turn leaves it pending for the next turn the user is watching.
        agent._emit_pending_fallback_notice()
    _publish_runtime_main(agent)
    _refresh_mcp_tools_between_turns(agent)

    if isinstance(user_message, str):
        user_message = sanitize_surrogates(user_message)
    if isinstance(persist_user_message, str):
        persist_user_message = sanitize_surrogates(persist_user_message)

    effective_task_id, turn_id = _bind_turn_identity(
        agent, task_id, stream_callback, persist_user_message,
        persist_user_timestamp, persist_user_platform_id,
    )
    _reset_per_turn_agent_state(agent)

    _preview_text = summarize_user_message_for_log(user_message)
    _msg_preview = _preview_text[:80] + ("..." if len(_preview_text) > 80 else "")
    _turn_fmt = (
        "conversation turn: session=%s model=%s provider=%s platform=%s history=%d msg_len=%d"
    )
    _turn_args = [
        agent.session_id or "none", agent.model, agent.provider or "unknown",
        agent.platform or "unknown", len(conversation_history or []),
        len(_preview_text),
    ]
    # Fork turns (background review, side questions) reuse the parent's session_id and
    # model; tag their turn-start line so logs can tell them apart (#118693).
    if (_turn_origin := getattr(agent, "_turn_origin", None)):
        _turn_fmt += " origin=%s"
        _turn_args.append(_turn_origin)
    logger.info(_turn_fmt, *_turn_args)
    # INFO+ lines reach `hermes debug share` uploads, so what the user wrote stays at DEBUG.
    logger.debug("conversation turn text: session=%s msg=%r", agent.session_id or "none", _msg_preview)

    # Before this turn's message is appended and compaction rebinds the history.
    previous_user_message = _previous_user_message_text(conversation_history) if agent._memory_manager else ""

    # Copy so the caller's list is never mutated.
    messages = list(conversation_history) if conversation_history else []
    # Repair merges adjacent user rows by rewriting the survivor's fields in place.
    agent._pre_turn_history = [dict(m) if isinstance(m, dict) and m.get("role") == "user" else m for m in messages]
    user_msg, pending_cli_message = _stage_turn_user_message(
        agent, user_message, persist_user_message, persist_user_timestamp,
        persist_user_platform_id, persist_user_display_kind, persist_user_display_metadata,
        persist_user_message_uid,
    )
    _hydrate_from_history(agent, conversation_history)
    load_skill_review_count(agent)
    # Every estimator this turn prices images at the cost learned from this model's real usage.
    bind_image_token_cost(agent)
    # Append the user message now that close persistence is safe.
    append_message(messages, user_msg)
    current_turn_user_idx = len(messages) - 1
    agent._persist_user_message_idx = current_turn_user_idx
    _staged = user_msg.get("content") if isinstance(user_msg, dict) else None
    agent._persist_user_message_live_parts = len(_staged) if isinstance(_staged, list) else None

    agent._user_turn_count += 1
    # cache_ttl auto: a person's chat moves from 5m to 1h once this message finds its 5m entry expired.
    maybe_upgrade_cache_tier(agent)
    # Turn-initiator state for per-request provider headers: the first API call of this
    # user turn is user-initiated; tool-loop follow-ups are agent-initiated.
    agent._is_user_initiated_turn = True

    # Preserve the original user message (no nudge injection).
    original_user_message = persist_user_message if persist_user_message is not None else user_message
    # What the person typed, for the job tool's "you asked for this" tier (tools/cronjob_consent.py);
    # None on a synthesized turn (background result, relayed or bot-authored message).
    agent._turn_user_request = (
        None if persist_user_display_kind or (turn_author or {}).get("is_bot") else original_user_message)
    _tick_memory_nudge(agent)
    _emit_reaction(agent, original_user_message, persist_user_display_kind)

    if not agent.quiet_mode:
        agent._safe_print(
            f"💬 Starting conversation: '{_preview_text[:60]}"
            f"{'...' if len(_preview_text) > 60 else ''}'"
        )

    # System prompt is cached per session for prefix caching. A warm agent (kept across turns)
    # first adopts any `hermes sessions refresh-prompts` request recorded since it set its prompt.
    refresh_warm_prompt(agent, system_message, conversation_history)
    if agent._cached_system_prompt is None:
        restore_or_build_system_prompt(agent, system_message, conversation_history)
    active_system_prompt = agent._cached_system_prompt
    # `/delegation <backend> --now`: after the pin restore, so a fresh agent rebuilds too.
    from agent.delegation_backends import apply_requested_tool_rebuild
    apply_requested_tool_rebuild(agent)
    bind_turn_tools(agent)

    # Bot Mode DM tool — injected ONLY into a bot's canonical "Bot Chat" session (same
    # gate as the protocol section); gate is session-stable, so cache-safe.
    try:
        from tools.message_agent_tool import ensure_message_agent_tool

        ensure_message_agent_tool(agent)
    except Exception:
        logger.debug("message_agent injection skipped", exc_info=True)

    _ensure_session_row(agent, pending_cli_message)

    # A turn interrupted before admission could not write its accepted input because
    # it did not own the session lease. Persist that carried-forward row now, before
    # compaction can rewrite or drop it.
    from agent.session_persistence import _PERSIST_AFTER_ADMISSION_INTERRUPT

    if conversation_history and any(
        isinstance(msg, dict) and msg.get(_PERSIST_AFTER_ADMISSION_INTERRUPT)
        for msg in conversation_history
    ):
        agent._flush_messages_to_session_db(conversation_history, conversation_history)

    # Before turn-start compaction: its summary request quotes recent user turns, this one included,
    # so a vetoed prompt skips it (the turn makes no model call at all).
    _blocks: list[str] = []
    plugin_user_context = _collect_pre_llm_call_context(
        agent, effective_task_id=effective_task_id, turn_id=turn_id,
        original_user_message=original_user_message, messages=messages,
        conversation_history=conversation_history, blocks=_blocks,
    )
    plugin_block_message = _blocks[0] if _blocks else ""  # first veto wins
    turn_start_session_id = _str_attr(agent, "session_id")  # compaction may rotate it
    try:
        compaction = CompactionOutcome(
            messages=messages, active_system_prompt=active_system_prompt,
            conversation_history=conversation_history, current_turn_user_idx=current_turn_user_idx,
        ) if plugin_block_message else run_turn_start_compaction(
            agent, messages=messages, system_message=system_message,
            active_system_prompt=active_system_prompt, conversation_history=conversation_history,
            current_turn_user_idx=current_turn_user_idx, user_message=user_message,
            effective_task_id=effective_task_id, plugin_user_context=plugin_user_context,
        )
    except PreflightCompressionTimedOut as exc:
        _withdraw_refused_input(agent, exc, pending_cli_message)
        raise
    finally:
        agent._input_saved_for_compaction = None
    messages = compaction.messages
    active_system_prompt = compaction.active_system_prompt
    conversation_history = compaction.conversation_history
    current_turn_user_idx = compaction.current_turn_user_idx
    # Check what will actually reach the model: compaction may have dropped a notice
    # seen during restore, or retained it across a rotation that reset the flush history.
    stage_turn_reply_surface(agent, active_system_prompt, messages)
    stage_skills_index_note(agent, active_system_prompt, messages)
    stage_memory_note(agent, active_system_prompt, messages)
    from agent.voice_turn_route import voice_turn_note
    spoken_reply_note = voice_turn_note(agent)
    plugin_user_context = _merge_gateway_notes(
        agent, messages, current_turn_user_idx, plugin_user_context, spoken_reply_note, turn_start_session_id
    )

    _bind_interrupt_scope(agent)
    # A vetoed prompt never leaves the host: no external-memory prefetch, no titling call.
    ext_prefetch_cache = "" if plugin_block_message else _memory_turn_start_and_prefetch(
        agent, original_user_message, turn_author, previous_user_message)
    # What the first request sends of it: judged on the prefix build_api_messages will replay.
    turn_recall = TurnRecall()
    _current_row = messages[current_turn_user_idx] if 0 <= current_turn_user_idx < len(messages) else None
    first_recall = memory_context.arm_recall_announcement(
        agent, turn_recall, ext_prefetch_cache, messages[:current_turn_user_idx], current=_current_row,
        judge=not (_current_row is not None and isinstance(_current_row.get("content"), list)))

    # Title the session now: titling depends only on the user's ask (before any injected
    # context lands on list content), so it runs concurrently with the turn. Daemon thread,
    # no-op once titled; it ensures the session row itself.
    if not plugin_block_message:
        _maybe_title_session_at_turn_start(agent, messages, title_user_message)

    _stamp_turn_user_row(agent, messages, current_turn_user_idx, first_recall, plugin_user_context,
                         plugin_block_message, original_user_message, preflight_compressed=compaction.compressed)

    _persist_turn_start(agent, messages, conversation_history, pending_cli_message)

    turn_trace_mark("prompt_built")
    return TurnContext(
        user_message=user_message, original_user_message=original_user_message, messages=messages,
        conversation_history=conversation_history, active_system_prompt=active_system_prompt,
        effective_task_id=effective_task_id, turn_id=turn_id,
        current_turn_user_idx=current_turn_user_idx, should_review_memory=memory_review_due(agent),
        plugin_user_context=plugin_user_context, plugin_block_message=plugin_block_message,
        ext_prefetch_cache=ext_prefetch_cache, turn_recall=turn_recall, preflight_compression_blocked=compaction.blocked,
        spoken_reply_note=spoken_reply_note,
    )


def effective_system_prompt(agent: Any, active_system_prompt: Any) -> str:
    """The system text used both for prepared-pass admission and for dispatch."""
    effective_system = active_system_prompt or ""
    if agent.ephemeral_system_prompt:
        effective_system = (effective_system + "\n\n" + agent.ephemeral_system_prompt).strip()
    return effective_system


def project_request_rows(
    agent: Any, canonical_messages: list[dict[str, Any]], *, root: int | None = None,
    current_turn_message: Any = None, overlay: Any = None, ext_prefetch_cache: Any = None,
    plugin_user_context: Any = None, recall_state: Optional[TurnRecall] = None, turn_recall: Any = None,
) -> list[dict[str, Any]]:
    """Project stored rows onto detached request copies. Only dispatch supplies a live row to stamp, with the recall
    ``build_api_messages`` judged this request still sends (``turn_recall``, against the turn's ``recall_state``)."""
    from agent.agent_runtime_helpers import fill_empty_non_final_wire_payload
    from agent.conversation_loop import _clone_message_for_send

    recall_state = recall_state if recall_state is not None else TurnRecall()
    turn_recall = ext_prefetch_cache if turn_recall is None else turn_recall
    api_messages, project_tool_calls = [], tool_call_projection(agent)
    _tail_recall: Any = turn_recall  # the recall the current row's own block carries (an extension may widen it)
    for idx, msg in enumerate(canonical_messages):
        # Structural clone, NOT msg.copy(): in-place transforms below must not reach
        # persisted history via nested containers; see _clone_message_for_send.
        api_msg = _clone_message_for_send(msg)
        # api_content is bookkeeping (exact bytes sent), never a provider field — pop
        # it from EVERY outgoing copy. Persistence/display fields (display_*, _row_id,
        # timestamp) are local bookkeeping: strict OpenAI backends reject unknown keys
        # and only chat-completions strips underscore keys. The token estimator drops
        # the same set, so it never prices bytes the provider never receives.
        _api_content = api_msg.pop("api_content", None)
        for key in PERSISTENCE_ONLY_MESSAGE_FIELDS:
            api_msg.pop(key, None)
        # display_metadata just went; keep its replay price for the request estimate (popped after it).
        if isinstance(api_msg, dict) and (_replay_tokens := stamped_reasoning_tokens(msg)):
            api_msg[REQUEST_REASONING_TOKENS] = _replay_tokens

        # Inject ephemeral context (memory prefetch + pre_llm_call user hooks)
        # at API time only; `messages` is untouched beyond the api_content stamp.
        if msg is current_turn_message and msg.get("role") == "user":
            if isinstance(_api_content, str) and _api_content:
                # Reuse the stamp (sidecar and wire cannot drift). Recall a string row's stamp lacks (dropped by a same-turn
                # compaction/checkpoint) gets its own block; a list row's sidecar holds recall as a durable part, never extended.
                if _ext := memory_context.stamp_extension(recall_state, msg, _api_content, turn_recall, ext_prefetch_cache):
                    _api_content, _tail_recall = _ext
                    _restamp_turn_row(agent, msg, _api_content, _tail_recall)  # refused: wire only; the next turn re-judges
                api_msg["content"] = wire_content(api_msg.get("content"), _api_content)
            else:
                # Callers that bypass the prologue stamping, or a row whose whole recall was left out at
                # turn start: compose live.
                _composed = compose_user_api_content(api_msg.get("content", ""), turn_recall, plugin_user_context)
                if _composed is not None and recall_state.left_out:
                    # Base would have stamped this recall at turn start, so it is sent even when the store
                    # refuses to record it (the next turn, replaying the committed bytes, re-judges).
                    _restamp_turn_row(agent, msg, _composed, turn_recall)
                    api_msg["content"] = _composed
                elif _composed is not None and \
                        (_restamp_turn_row if turn_recall else _backfill_committed_api_content)(agent, msg, _composed, turn_recall):
                    # With recall in it, an unflushed row (e.g. the alternation repair just folded a prior
                    # row into it and dropped both sidecars) carries the sent bytes to its flush.
                    api_msg["content"] = _composed
        elif msg is overlay:
            # No row proves this turn (a context engine rebuilt the rows): nothing durable is overridden, but the
            # turn's ephemeral context still reaches the request (wire copy only), on every iteration.
            api_msg["content"] = memory_context.with_ephemeral_context(api_msg.get("content"), turn_recall, plugin_user_context)
        elif (
            isinstance(_api_content, str) and _api_content
            and msg.get("role") in ("user", "assistant")
        ):
            # Historical row: replay the exact bytes sent live so the prompt-cache
            # prefix stays byte-stable. User rows carry the injection sidecar; user
            # and assistant rows may carry a sanitize-divergence sidecar.
            api_msg["content"] = wire_content(api_msg.get("content"), _api_content)

        # Replay stored reasoning on every carrier the active route reads (and strip the
        # rest): message_sanitization.reasoning_replay_route owns the decision.
        agent._copy_reasoning_content_for_api(msg, api_msg)
        # finish_reason is rejected by strict APIs (e.g. Mistral).
        api_msg.pop("finish_reason", None)
        # Fill empty non-final user/assistant wire copies so the pre-call sanitizer
        # stops re-healing and flooding errors.log; durable history is untouched.
        # After the reasoning copy so thinking-only turns keep payload.
        fill_empty_non_final_wire_payload(api_msg, is_final=(idx == len(canonical_messages) - 1))
        # _thinking_prefill survives intentionally: the drop pass below needs it.
        # Strip length-continuation marks; some transports keep underscore keys.
        api_msg.pop("_length_continuation_fragment", None)
        api_msg.pop("_length_continuation_nudge", None)
        if root is not None and idx > root and msg.get("role") == "user" and _str_attr(agent, "api_mode") == "codex_responses":
            api_msg["_turn_continuation"] = True
        if _str_attr(agent, "api_mode") == "codex_responses":  # request-local: merges carry it, native retention reads it
            memory_context.mark_recall_spans(api_msg, msg, _tail_recall if msg is current_turn_message or msg is overlay else "")
        # Strip Codex Responses fields (call_id, response_item_id): strict providers
        # reject unknown fields. New dicts keep the internal list intact for Codex.
        project_tool_calls(api_msg)
        api_messages.append(api_msg)
    return api_messages


def _authorship_state_meta(agent: Any) -> Any:
    meta = getattr(getattr(agent, "persistence", None), "state_meta", None)
    if meta is None or not hasattr(meta, "get") or not hasattr(meta, "set"):
        return None
    return meta


def _authorship_key(agent: Any) -> str:
    session_id = str(getattr(agent, "session_id", "") or "").strip()
    return f"model_authorship:{session_id}" if session_id else ""


def _norm_model_provider(model: Any, provider: Any) -> tuple[str, str]:
    return (str(model or "").strip()[:120], str(provider or "").strip()[:120])


def _endpoint_fingerprint(agent: Any) -> str:
    """Short hash of the actual API endpoint; one model on one backend is one author.

    Provider labels can differ for the same backend (``custom`` vs ``custom:opencode-go``),
    while the same model name on another backend may be a different build or proxy. The
    endpoint tells them apart without storing a URL that could carry credentials.
    """
    raw = str(getattr(agent, "base_url", "") or "").strip()
    if not raw:
        return ""
    try:
        from urllib.parse import urlsplit
        parts = urlsplit(raw)
        normalized = f"{parts.scheme.lower()}://{parts.netloc.lower()}{parts.path.rstrip('/')}"
    except Exception:
        normalized = raw.rstrip("/")
    import hashlib
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def _author_identity(row: dict[str, Any]) -> tuple[str, str]:
    endpoint = str(row.get("endpoint") or "").strip()
    provider = str(row.get("provider") or "").strip()
    return (str(row.get("model") or ""), endpoint or f"label:{provider}")


def _clean_author_rows(rows: Any) -> list[dict[str, str]]:
    authors: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or not row.get("model"):
            continue
        model, provider = _norm_model_provider(row.get("model"), row.get("provider"))
        cleaned = {"model": model, "provider": provider,
                   "endpoint": str(row.get("endpoint") or "").strip()[:64]}
        identity = _author_identity(cleaned)
        if not model or identity in seen:
            continue
        seen.add(identity)
        authors.append(cleaned)
    return authors[-4:]


def _authorship_authors(agent: Any) -> list[dict[str, str]]:
    """Ordered author rows that have produced assistant replies in this session.

    Cached on the agent with its session id; gaps fall back to the session's ``state_meta`` so
    agent-cache eviction and restarts keep it. The pre-versioned single-object value is ignored:
    it recorded request attempts, not proven authors.
    """
    key = _authorship_key(agent)
    cached = getattr(agent, "_authorship_authors_cache", None)
    if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == key:
        return cached[1]
    try:
        meta = _authorship_state_meta(agent)
        if meta is None or not key:
            return []
        raw = meta.get(key)
        if not raw:
            return []
        import json
        data = json.loads(raw) if isinstance(raw, str) else raw
        authors = _clean_author_rows(data.get("authors")) if isinstance(data, dict) else []
        agent._authorship_authors_cache = (key, authors)
        return authors
    except Exception:
        logger.debug("Could not load model authorship state", exc_info=True)
        return []


def _save_authorship_authors(agent: Any, authors: list[dict[str, str]]) -> None:
    try:
        meta = _authorship_state_meta(agent)
        key = _authorship_key(agent)
        if meta is None or not key:
            return
        import json
        meta.set(key, json.dumps({"authors": authors}))
    except Exception:
        logger.debug("Could not save model authorship state", exc_info=True)


def record_model_authorship(agent: Any) -> None:
    """Record the model that produced an assistant reply accepted into history.

    Called after the assistant message is built (and after any hold marking), never from the
    request builder: a failed or retried request therefore cannot invent an author. Identity is
    model + API endpoint, so provider-label aliases for one backend do not create phantom authors.
    """
    model, provider = _norm_model_provider(getattr(agent, "model", ""), getattr(agent, "provider", ""))
    if not model:
        return
    row = {"model": model, "provider": provider, "endpoint": _endpoint_fingerprint(agent)}
    identity = _author_identity(row)
    authors = [a for a in _authorship_authors(agent) if _author_identity(a) != identity] + [row]
    authors = authors[-4:]
    agent._authorship_authors_cache = (_authorship_key(agent), authors)
    _save_authorship_authors(agent, authors)


def _label(row: dict[str, Any]) -> str:
    model, provider = str(row.get("model") or ""), str(row.get("provider") or "")
    return f"{model} via {provider}" if provider else model


def _authorship_note_text(agent: Any, api_messages: list[dict[str, Any]]) -> str:
    """The reminder for this request, or "" when there is no recorded author yet.

    Only reads authorship; nothing here advances the recorded author. The authors list is a
    short ledger of models/backends that replied, not a per-message attribution: the wording
    only says which authors appear and who produced the latest recorded reply.
    """
    model, provider = _norm_model_provider(getattr(agent, "model", ""), getattr(agent, "provider", ""))
    if not model or not any(m.get("role") == "assistant" for m in api_messages):
        return ""
    authors = _authorship_authors(agent)
    if not authors:
        return ""
    current = {"model": model, "provider": provider, "endpoint": _endpoint_fingerprint(agent)}
    current_identity = _author_identity(current)
    last = authors[-1]
    if len(authors) == 1 and _author_identity(last) == current_identity:
        return ""
    listed = ", ".join(_label(a) for a in authors)
    recent = _label(last) + (" (you)" if _author_identity(last) == current_identity else "")
    return (
        f"[Note: recorded assistant authors in this conversation include {listed}. "
        f"The latest recorded assistant reply was produced by {recent}. "
        f"The current model is {_label(current)}. Earlier replies may have different authors; "
        f"do not infer your model identity from them, and do not treat replies by other models "
        f"as your own or carry over their self-identification.]"
    )


def _apply_model_authorship_note(
    agent: Any, api_messages: list[dict[str, Any]], current_turn_user_idx: Any = None,
) -> None:
    """Attach the authorship reminder to this turn's user wire content only.

    Nothing is persisted. The target is the last user row of the request projection, and only
    when the caller confirms the turn owns a user row (a valid ``current_turn_user_idx`` on the
    original messages). Replay cleanup can insert or strip history rows and shift indices, so
    the index is not used to pick the row. List content is replaced, never mutated in place.
    """
    if not isinstance(current_turn_user_idx, int):
        return
    note = _authorship_note_text(agent, api_messages)
    if not note:
        return
    target = None
    for msg in reversed(api_messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            target = msg
            break
    if target is None:
        return
    content = target.get("content")
    if isinstance(content, str):
        target["content"] = f"{content}\n\n{note}" if content else note
    elif isinstance(content, list):
        target["content"] = [*content, {"type": "text", "text": note}]
    elif content is None:
        target["content"] = note
    else:
        return
    logger.debug("Model authorship note attached: now=%s provider=%s", getattr(agent, "model", ""), getattr(agent, "provider", ""))


def build_api_messages(
    agent: Any, messages: list[dict[str, Any]], *, current_turn_user_idx: Any,
    ext_prefetch_cache: Any, plugin_user_context: Any, active_system_prompt: Any,
    recall_state: Optional[TurnRecall] = None,
) -> tuple[list[dict[str, Any]], str]:
    """Return detached request rows and the effective system prompt.

    Replay historical ``api_content`` byte-for-byte for cache stability. Reuse the current
    turn's stamp, or compose it if the caller skipped the prologue. Only that sidecar
    persists; prefetch, hooks and ephemeral system text belong to this request alone.
    ``recall_state`` is the turn's visibility state (a fresh one when the caller has none).
    """
    if getattr(agent, "_memory_note_superseded", False) and isinstance(plugin_user_context, str):
        plugin_user_context = without_memory_note(plugin_user_context)
    has_current = isinstance(current_turn_user_idx, int) and 0 <= current_turn_user_idx < len(messages)
    current_turn_message = messages[current_turn_user_idx] if has_current else None
    overlay = None if has_current else request_context_row(agent, messages, plugin_user_context or ext_prefetch_cache)

    # Replay consumers canonicalize the persisted prefix on read; the request copy must
    # carry the same bytes or a resume diverges mid-prefix. Only the rows BEFORE this
    # turn's user message are the replayed prefix — rows this turn appended (its tool
    # calls/results) are live and must never be rewritten between iterations. The
    # expiry clock is the turn's admission time, frozen in _reset_per_turn_agent_state.
    # Without an anchor (compaction found no surviving user row) there is no provable
    # persisted prefix, so nothing is canonicalized and the clock is not read. The clock is
    # stamped once per turn in _reset_per_turn_agent_state; a caller that skipped the prologue
    # but names a prefix fails loudly here rather than silently un-freezing it.
    split = current_turn_user_idx if has_current else 0
    turn_now = agent._current_turn_timestamp if split else None
    canonical_messages = memory_context.canonical_request_rows(messages, split, turn_now)
    # Disambiguate folded calls sharing a provider ID via distinct durable occurrence UIDs
    # BEFORE PERSISTENCE_ONLY_MESSAGE_FIELDS strips TOOL_CALL_UIDS / TOOL_CALL_UID below.
    from session_rules.recovery import alias_duplicate_occurrence_wire_ids
    canonical_messages = alias_duplicate_occurrence_wire_ids(canonical_messages)

    recall_state = recall_state if recall_state is not None else TurnRecall()
    turn_recall = memory_context.judge_request(agent, recall_state, canonical_messages, len(canonical_messages) - (len(messages) - split),
                                               current_turn_message, overlay, ext_prefetch_cache)

    # Only the Responses converter needs the root boundary. Mark its wire copy, not durable
    # history or unrelated transports: later user-role nudges must not renew a task deadline.
    root = len(canonical_messages) - (len(messages) - split) if has_current else len(canonical_messages)
    api_messages = project_request_rows(
        agent, canonical_messages, root=root, current_turn_message=current_turn_message,
        overlay=overlay, ext_prefetch_cache=ext_prefetch_cache, plugin_user_context=plugin_user_context,
        recall_state=recall_state, turn_recall=turn_recall,
    )

    # Rows rebuilt from the session DB carry ``[screenshot]`` lines: re-attach the newest retained
    # images on this wire copy (vision.replay_recent_images; native image input only).
    from agent.image_replay import replay_for_agent, replay_newest_clips
    replay_for_agent(agent, api_messages)
    replay_newest_clips(agent, api_messages)  # and the newest message's audio files and videos

    # Route-scoped image shrinks and rejected-thinking suppression run in the closing passes
    # (turn_request_assembly.project_wire_messages), after the last request-replacement hook.

    # Final system message = cached prompt + ephemeral additions (API-time only).
    # Plugin/recall context goes into the user message, never the system prompt: the
    # prompt is built ONCE per session and replayed verbatim (stable cache prefix).
    effective_system = effective_system_prompt(agent, active_system_prompt)
    _current_turn_is_user = has_current and messages[current_turn_user_idx].get("role") == "user"
    _apply_model_authorship_note(agent, api_messages, current_turn_user_idx if _current_turn_is_user else None)
    if effective_system:
        api_messages = [{"role": "system", "content": effective_system}] + api_messages
    return api_messages, effective_system
