"""Extracted gateway run_turn_progress responsibility; consumed by TurnRunner."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import queue
import re
import threading
import time
from contextlib import suppress
from datetime import datetime
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent.i18n import t
from agent.interrupt_compat import _accepts_keyword
from agent.redact import redact_sensitive_text
from agent.compaction.assembly import strip_stale_dangerous_confirmations
from gateway.config import Platform
from gateway.media_repair import repair_explicit_computer_use_media_paths
from gateway.platforms.base import BasePlatformAdapter
from gateway.platforms.helpers import send_chunks, typing_metadata_for_turn
from gateway.turn_context import TurnContext
from hermes_cli.config import cfg_get
from utils import is_truthy_value

if TYPE_CHECKING:  # string annotations only; never imported at runtime (cycle)
    from gateway.run import GatewayRunner
    from gateway.run_turn_runner import TurnRunner

# Log-record parity with the origin module.
logger = logging.getLogger("gateway.run")


def _latest_only(ctx) -> bool:
    """``tool_progress_grouping: latest``: one bubble showing the current action without its arguments."""
    return getattr(ctx, "progress_grouping", None) == "latest"


class _ToolAction(str):
    """A ``latest`` queue entry that the next tool action replaces. Hints and thinking text stay plain strings."""


def _unshown_lines(st, lines: list, *, actions: bool) -> list:
    """``latest``: the text among *lines* that no message shows yet, and its tool action only with *actions*."""
    shown = (st.shown or (None, ""))[1]
    return [line for line in lines if (actions if isinstance(line, _ToolAction) else line not in shown)]


def _append_progress_repeat_count(message: str, occurrences: int) -> str:
    """Put a repeat counter after a closing code fence on its own line: ```` ``` (×N) ```` is not a
    valid closing fence, so Telegram/Markdown renderers would leave the block open."""
    suffix = f"(×{occurrences})"
    body = message.rstrip("\r\n")
    if re.search(r"(?:^|\n)[ \t]*```[ \t]*\r?\Z", body):
        line_end = "\r\n" if message.endswith("\r\n") else "\n"
        return f"{body}{line_end}{suffix}"
    return f"{message} {suffix}"


# ── display.tool_progress_fold: a bubble's progress behind one click-to-reveal spoiler ────────
#
# A folded bubble is ``-# 🛠️ N tools · click to show\n||<every line>||``: ONE spoiler (a spoiler per
# line needs a click per line; ``-#`` inside a spoiler hides only its first line) opening on a text
# line (``||`` fused to a fence opener does not hide the block). A folding turn queues its lines as
# ``("__fold__", text, is_tool)``: tool lines, counted, and thinking text (in its own code block);
# a plain line in the same bubble (the first-run hint) sits in the fold too.
# Every message the drain sends is self-contained: its own summary, one ``||`` pair, balanced fences.

# A ``||`` would end the spoiler early and a ```` ``` ```` run open or end a code block: a U+200B
# after the first character breaks each invisibly, so the only fences in a fold are a tool line's
# own. A form feed between them does not count: Discord's markdown parser drops it before parsing.
_FOLD_BREAKERS = re.compile(r"\|(?=\f*\|)|`(?=\f*`\f*`)")
# A tool line's own code block: header, the code, an optional "(×N)" repeat line after the fence.
_FENCED_TOOL_LINE = re.compile(r"([^\n]+)\n```\n(.*)\n```(?:\n([^\n]*))?", re.DOTALL)


def _fold_safe(text: str) -> str:
    return _FOLD_BREAKERS.sub(lambda m: m.group() + "\u200b", text)


def _fold_thinking(text: str) -> tuple:
    """Thinking text for a fold: in its own code block under the 💬 prefix, like a command, so no
    markdown it holds can pair with the lines around it (a block needs code to render at all)."""
    code = _fold_safe(text) if text.strip() else "\u200b"
    return ("__fold__", f"{t('gateway.progress.thinking_prefix', text='').rstrip()}\n```\n{code}\n```", False)


def _fold_tool_line(text: str) -> tuple:
    """Hidden is no reason to skip redaction: the full command (or verbose args) is redacted, and
    everything but the line's own fences is made fold-safe (``a || b`` is a common command)."""
    text = redact_sensitive_text(text)
    if not (m := _FENCED_TOOL_LINE.fullmatch(text)):
        # One line: a preview's own line breaks (a path, a memory entry) could start a pipe table.
        return ("__fold__", _fold_safe(" ".join(text.splitlines())), True)
    # Only the code is multi-line: a fenced preview (a path holding ```) must not smuggle a
    # multi-line head or a fence fused to text past the one-line rule above.
    head, code, tail = m.groups()
    rest = "" if tail is None else "\n" + _fold_safe(" ".join(tail.splitlines()))
    return ("__fold__", f"{_fold_safe(' '.join(head.splitlines()))}\n```\n{_fold_safe(code)}\n```{rest}", True)


def _is_folded(line) -> bool:
    return isinstance(line, tuple) and line[:1] == ("__fold__",)


def _line_text(line) -> str:
    return line[1] if _is_folded(line) else str(line)


def _fold_summary(count: int) -> str:
    key = "gateway.progress.tool_fold_summary_one" if count == 1 else "gateway.progress.tool_fold_summary_many"
    return "-# " + t(key, count=count)


def _render_fold(lines: list) -> str:
    """The summary, then every line of the bubble in one spoiler."""
    body = "\n".join(_line_text(line) for line in lines)
    # U+200B pads: a leading | would join the opening ||, a trailing \ escape the closing one.
    body = ("\u200b" if body.startswith("|") else "") + body + ("\u200b" if body.endswith(("\\", "|")) else "")
    return f"{_fold_summary(sum(line[2] for line in lines if _is_folded(line)))}\n||{body}||"


def _fold_pieces(line, limit: int, len_fn) -> list:
    """A line of a folding bubble too long for one, as pieces that each fit with their own summary
    and spoiler. The chunker closes and reopens a tool line's code fence; a continuation repeats the
    line's header (``💻 terminal …``) so its spoiler opens on text, never fused to the fence."""
    text = _line_text(line)
    budget = limit - len_fn(_fold_summary(10 ** 6)) - len_fn("\n||||\u200b\u200b")
    if len_fn(text) <= budget:
        return [line]
    head = text.split("\n", 1)[0]
    cont = (head if len(head) <= 80 else head[:77] + "...") + " …\n"
    chunks = BasePlatformAdapter.truncate_message(text, max(1, budget - len_fn(cont)), len_fn=len_fn)
    chunks = [(cont if i and chunk.startswith("```") else "") + re.sub(r" \(\d+/\d+\)$", "", chunk)
              for i, chunk in enumerate(chunks)]
    return [(*line[:1], chunk, *line[2:]) for chunk in chunks] if _is_folded(line) else chunks


def _note_flood(st, result) -> bool:
    """True when a failed progress edit was refused by flood control; arms ``st.flood_until`` from
    the result's ``retry_after``, else the wait stated in its error text (default 30s), so no
    progress call fires into the open window. The edit is owed: ``st.flood_pending`` is set."""
    from gateway.delivery_ledger import flood_wait_seconds, is_flood_error
    error = getattr(result, "error", "") or ""
    if not (is_flood_error(error) or "flood" in error.lower() or "retry after" in error.lower()):
        return False
    try:
        wait = float(getattr(result, "retry_after", None) or 0.0)
    except (TypeError, ValueError):
        wait = 0.0
    if wait <= 0:
        # Raw platform wording (the Telegram overflow-split path forwards the exception text with
        # no retry_after): honour the stated wait, or a 185 s penalty becomes a 30 s window.
        wait = flood_wait_seconds(error, default=30.0)
    st.flood_until = time.monotonic() + wait
    st.flood_pending = True
    return True


def _in_flood_window(st) -> bool:
    return time.monotonic() < st.flood_until


# Attempts a carried remainder (lines a content reset rolled out of a flood-held bubble, never
# shown) gets against non-flood send failures before the roll gives the group up.
_OWED_SEND_ATTEMPTS = 5


def _owed_send_failed(st) -> bool:
    """True when a failed send of a carried remainder should stay owed for a later tick: unlike a
    fresh tool line, those lines exist nowhere else on screen, so a permission or network failure
    is retried (bounded) instead of dropped. Arms ``flood_pending`` so the idle tick retries."""
    st.owed_send_failures += 1
    if st.owed_send_failures >= _OWED_SEND_ATTEMPTS:
        logger.warning("Progress: gave up on carried tool-progress lines after %d failed sends",
                       _OWED_SEND_ATTEMPTS)
        st.owed_send_failures, st.owed_fresh = 0, False
        return False
    st.flood_pending = True
    return True


def _is_unconfirmed_edit(result) -> bool:
    """True when an edit may have landed and nothing shows that any of it did (an SDK transport's
    ``uncertain`` receipt). Repeating it on the same message posts nothing twice."""
    if result.success or not BasePlatformAdapter._is_partial_delivery(result):
        return False
    raw = result.raw_response
    return bool(raw.get("ambiguous")) and not (
        raw.get("delivered_message_ids") or raw.get("delivered_prefix") or result.continuation_message_ids)


def _owe_unconfirmed_edit(st, result) -> bool:
    """True when *result* leaves its edit owed: the caller keeps the lines and the message id. The idle
    tick repeats it a bounded number of times; after that the next tool line or the final flush does."""
    if not _is_unconfirmed_edit(result):
        return False
    st.unconfirmed_edits += 1
    _note_flood(st, result)
    st.flood_pending = st.unconfirmed_edits < _OWED_SEND_ATTEMPTS
    return True


def _settle_progress_send(st, result) -> None:
    """A fresh progress send retires the owed update unless flood control refused it: a 429 is a
    confirmed non-delivery (the window reopens, the update stays owed), while any other failure
    may have landed (timeout) or never will (permission), so re-sending would duplicate or spin."""
    if result.success or not _note_flood(st, result):
        st.flood_pending = False


def _tool_lifecycle_payload(call_id, tool_name, args) -> dict:
    """The ``ToolStartPayload`` contract every client reads (``tool_id``/``name``/``context``),
    plus the ``tool_call_id``/``tool_name`` the gateway's own consumers were built on."""
    from agent.display import build_tool_preview, tool_labels_for_call
    name = str(tool_name or "tool")
    args = args if isinstance(args, dict) else {}
    from gateway.session_tool_events import bounded_args
    payload = {"tool_id": str(call_id or ""), "name": name, "context": build_tool_preview(name, args, max_len=80) or "",
               "tool_call_id": str(call_id or ""), "tool_name": name, "args": bounded_args(args)}
    if labels := [label.as_payload() for label in tool_labels_for_call(name, args)]:
        payload["labels"] = labels
    return payload


def _tool_complete_payload(call_id, tool_name, args, result, *, is_error=None, verbose=False) -> dict:
    """``tool.complete`` as every viewer reads it: the start contract plus the executor's verdict and
    the result (ACP renders paths/output and failure from it), and ``result_text`` under /verbose."""
    from gateway.session_tool_events import bounded_result
    if is_error is None:
        from agent.display import _detect_tool_failure
        is_error = _detect_tool_failure(tool_name, result)[0]
    payload = {**_tool_lifecycle_payload(call_id, tool_name, args), "is_error": bool(is_error),
               "result": bounded_result(result, is_error)}
    if verbose:
        from tui_gateway.tool_progress import _tool_result_text
        payload["result_text"] = _tool_result_text(result)
    return payload


def publish_worker_tool_event(authority, session_id, generation, frame) -> bool:
    """A managed worker's tool frame, published exactly as an in-process turn publishes its own
    (the shared viewer stream and this admission's API observers). False for any other frame."""
    kind = frame.get("type")
    fields = {"type", "tool_call_id", "name", "args"} | ({"result", "is_error"} if kind == "tool.complete" else set())
    if (kind not in ("tool.start", "tool.complete") or set(frame) != fields
            or not isinstance(frame["tool_call_id"], str) or not isinstance(frame["name"], str)
            or not isinstance(frame["args"], dict)
            or (kind == "tool.complete" and (not isinstance(frame["result"], str) or type(frame["is_error"]) is not bool))):
        return False
    call_id, name, args, result = frame["tool_call_id"], frame["name"], frame["args"], frame.get("result")
    if kind == "tool.start":
        payload = _tool_lifecycle_payload(call_id, name, args)
    else:
        verbose = getattr(authority.sessions[session_id], "tool_progress_mode", None) == "verbose"
        payload = _tool_complete_payload(call_id, name, args, result, is_error=frame["is_error"], verbose=verbose)
    authority.publish_execution(session_id, generation, kind, payload)
    from gateway.session_api_turn import publish_api_tool_event, publish_api_tool_progress
    publish_api_tool_event(authority, session_id, generation, kind, call_id, name, args, result)
    # A worker sends no progress events: progress-only observers get the executor's preview of its
    # args and the frame's own verdict, taken before the result was bounded.
    if kind == "tool.start":
        from agent.display import build_tool_preview
        publish_api_tool_progress(authority, session_id, generation, "tool.started", name,
                                  build_tool_preview(name, args), args, tool_call_id=call_id)
    else:
        publish_api_tool_progress(authority, session_id, generation, "tool.completed", name, None, None,
                                  is_error=frame["is_error"], result=result, tool_call_id=call_id)
    return True


def tool_log_line(ts: str, tool_name: str, preview: str | None) -> str:
    """One ``tool_progress: log`` line: ``<ts>  <tool>: "<preview>"``.

    The preview is JSON-encoded so an embedded ``"`` (a nested shell command, a Windows
    path) cannot break the log's column structure, and a tool with no preview gets no
    dangling ``:``.
    """
    line = f"{ts}  {tool_name}"
    return f"{line}: {json.dumps(preview, ensure_ascii=False)}" if preview else line


class GatewayTurnProgressMixin:

    def _skip_discord_voice_consult_text_progress(self) -> bool:
        """True when this turn is a Grok Voice hand-off whose text stays out of the bound channel
        (no "running terminal" bubbles in #general for a spoken task; decided at turn start)."""
        return getattr(self._ctx, "voice_consult_silent", False)  # ty: ignore[missing-attribute]

    # ── shared thread→loop plumbing ─────────────────────────────────────────────────────────

    def _schedule(self, coro, log_message: str, loop=None):
        """Hop a coroutine from the agent's sync worker thread onto the gateway loop."""
        from gateway.run import safe_schedule_threadsafe
        return safe_schedule_threadsafe(
            coro, self._ctx._loop_for_step if loop is None else loop, logger=logger, log_message=log_message,
        )

    def _agent_interrupted(self) -> bool:
        """True once the user sent `stop` (agent_holder[0] is the shared agent handle)."""
        try:
            agent = self._ctx.agent_holder[0] if self._ctx.agent_holder else None
            return bool(agent is not None and getattr(agent, "is_interrupted", False))
        except Exception:
            return False

    def _stream_consumer(self):
        holder = self._ctx.stream_consumer_holder
        return holder[0] if holder else None

    def _drain_progress_queue(self) -> None:
        q = self._ctx.progress_queue
        with suppress(Exception):
            while not q.empty():
                q.get_nowait()

    def _track_progress_result(self, result) -> None:
        """Remember a delivered progress/status message id for end-of-turn cleanup."""
        ctx = self._ctx
        if ctx._cleanup_progress and getattr(result, "success", False) and getattr(result, "message_id", None):
            ctx._cleanup_msg_ids.append(str(result.message_id))

    def _track_future_cleanup_id(self, fut) -> None:
        try:
            res = fut.result()
        except Exception:
            return
        self._track_progress_result(res)

    # ── progress_callback (agent thread → progress queue) ───────────────────────────────────

    def progress_callback(self, event_type: str, tool_name: str | None = None, preview: str | None = None, args: dict | None = None, **kwargs):
        """Callback invoked by agent on tool lifecycle events."""
        ctx = self._ctx
        if local_viewer_turn(self):
            try:
                from gateway import local_viewer_events
                local_viewer_events.publish_progress(self, event_type, tool_name, preview, kwargs)
            except Exception:
                # Best-effort: a viewer frame never blocks the failure notice below, but a lost one is logged.
                logger.debug("Local viewer progress publish failed for %s", event_type, exc_info=True)
        # Failed subagent → one clean user-facing notice, handled FIRST, before every progress-queue
        # gate: platforms with tool_progress off must still hear about a dead delegation.
        if event_type == "subagent.complete":
            self._progress_subagent_notice(preview, kwargs)
            return
        self._progress_live_status(event_type, tool_name, args)
        # "log" mode: append tool.started lines to the log queue, silent in chat. Handled before
        # the progress_queue guard because log mode runs without a chat progress queue.
        if ctx.log_queue is not None and event_type == "tool.started" and tool_name and tool_name != "_thinking":
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ctx.log_queue.put(tool_log_line(ts, tool_name, preview))
        if not ctx.progress_queue or not ctx._run_still_current():
            return
        # Live Discord supervisor consult: don't dump progress bubbles into the bound text
        # channel unless discord_text_mirror is on.
        if self._skip_discord_voice_consult_text_progress():
            return
        if event_type == "tool.completed" and not ctx.long_tool_hint_fired[0]:
            self._progress_onboarding_hint(kwargs)
            return
        # "_thinking" is assistant scratch text between tool calls, never ordinary tool progress:
        # only relayed when the platform explicitly opted into thinking_progress.
        if event_type == "_thinking" or tool_name == "_thinking":
            thinking_text = (preview if tool_name == "_thinking" else tool_name) if ctx._thinking_enabled else None
            if thinking_text:
                ctx.progress_queue.put(_fold_thinking(thinking_text) if getattr(ctx, "tool_progress_fold", False)
                                       else t("gateway.progress.thinking_prefix", text=thinking_text))
            return
        # Native task cards consume the ID-bearing tool_start/tool_complete callbacks instead;
        # name-correlated text events would duplicate cards and mispair concurrent same-tool calls.
        if ctx._native_slack_task_cards and event_type in {"tool.started", "tool.completed"}:
            return
        # tool_progress off → only _thinking passes (above). Only tool.started renders. clarify:
        # send_clarify IS the user-facing rendering (a bubble would duplicate it, and verbose mode
        # would dump the raw args JSON right under the prompt). Post-`stop`: N parallel tool calls
        # fire N tool.started events before the interrupt check, so a late stop must not render them.
        if (
            not ctx.tool_progress_enabled
            or event_type != "tool.started"
            # The adapter's send_clarify IS the user-facing rendering (interactive buttons or the
            # numbered-text fallback), so a progress bubble is pure duplication — and in verbose mode it
            # dumps the raw tool-call args JSON into the chat. Because
            # the progress queue drains on a background task, that raw JSON typically lands right underneath
            # the rendered prompt (#52374).
            or tool_name == "clarify"
            or self._agent_interrupted()
        ):
            return
        # "new" mode: only report when tool changes
        if ctx.progress_mode == "new" and tool_name == ctx.last_tool[0]:
            return
        ctx.last_tool[0] = tool_name
        msg = self._progress_build_message(tool_name, preview, args)
        if msg is not None:
            self._progress_emit(msg)

    def _progress_subagent_notice(self, preview, kwargs: dict) -> None:
        """Only terminal failure statuses render (same notice rail as credit warnings)."""
        ctx = self._ctx
        from gateway.warning_notifications import render_notification
        status = kwargs.get("status")
        try:
            from agent.subagents.progress import SUBAGENT_FAILURE_STATUSES, format_subagent_complete_failure
            if status in SUBAGENT_FAILURE_STATUSES and ctx._run_still_current():
                line = format_subagent_complete_failure(kwargs.get("goal"), preview, kwargs)
                render_notification(
                    lambda: self._schedule(self._runner._deliver_platform_notice(ctx.source, line), "subagent failure notice scheduling error"),
                    platform=ctx.source.platform, user_config=ctx.user_config)
        except Exception:
            logger.debug("subagent failure notice failed", exc_info=True)

    def _progress_live_status(self, event_type: str, tool_name, args) -> None:
        """Live status line (Slack assistant status): stash the tool phrase on the adapter; the
        _keep_typing refresh renders it. Plain dict write, safe from the sync worker thread."""
        ctx = self._ctx
        adapter = ctx._live_status_adapter
        if adapter is None or ctx._live_status_mode == "off" or tool_name == "_thinking":
            return
        try:
            if event_type == "tool.started" and tool_name and ctx._run_still_current():
                from agent.display import build_status_phrase
                adapter.set_status_text(ctx.source.chat_id, build_status_phrase(tool_name, args if ctx._live_status_mode == "full" else None))
            elif event_type == "tool.completed":
                # Between tools the model is genuinely "thinking" again — revert to the static default.
                adapter.set_status_text(ctx.source.chat_id, None)
        except Exception as err:
            logger.debug("live status update failed: %s", err)

    def _progress_onboarding_hint(self, kwargs: dict) -> None:
        """First-touch onboarding: the first time a tool exceeds _LONG_TOOL_THRESHOLD_S while
        streaming every tool (progress_mode == "all"), append a one-time /verbose hint."""
        from gateway.run import _hermes_home, _load_gateway_config
        ctx = self._ctx
        try:
            if (kwargs.get("duration") or 0) >= ctx._LONG_TOOL_THRESHOLD_S and ctx.progress_mode == "all":
                from agent.onboarding import TOOL_PROGRESS_FLAG, is_seen, mark_seen, tool_progress_hint_gateway
                cfg = _load_gateway_config()
                gate_on = is_truthy_value(cfg_get(cfg, "display", "tool_progress_command"), default=False)
                if gate_on and not is_seen(cfg, TOOL_PROGRESS_FLAG):
                    ctx.long_tool_hint_fired[0] = True
                    ctx.progress_queue.put(tool_progress_hint_gateway())
                    mark_seen(_hermes_home / "config.yaml", TOOL_PROGRESS_FLAG)
        except Exception as err:
            logger.debug("tool-progress onboarding hint failed: %s", err)

    @staticmethod
    def folds_tool_progress(disp, adapter) -> bool:
        """``display.tool_progress_fold: spoiler`` for one turn, decided once when the turn is built
        (``TurnContext.tool_progress_fold``) and read by every progress path. Needs tool progress on
        and an adapter whose class sets ``supports_spoiler_fold = True``: it renders one ``||spoiler||``
        spanning lines and code blocks, and ``-# `` subtext (``is True``: a mock attribute is not one).
        A native-stream adapter never folds: its tool lines normally show in its stream bubble.
        Grouping ``latest`` shows one action without its arguments: there is nothing to hide."""
        return (bool(disp.tool_progress_enabled) and not _latest_only(disp)
                and getattr(adapter, "supports_spoiler_fold", False) is True
                and not getattr(type(adapter), "SUPPORTS_NATIVE_STREAMING", False)
                and disp.resolve_display_setting(disp.user_config, disp.platform_key, "tool_progress_fold") == "spoiler")

    @staticmethod
    def _preview_cap() -> int:
        """tool_preview_length (default 40): the one-line preview budget for "all"/"new" modes."""
        from agent.display import get_tool_preview_max_len
        pl = get_tool_preview_max_len()
        return pl if pl > 0 else 40

    def _progress_terminal_blocks(self, adapter, tool_name, args, emoji, fold=False):
        """(full, short) fenced blocks for a terminal command on markdown platforms, else (None, None).

        No language tag: Slack mrkdwn renders it as a literal first code line. Verbose shows the FULL
        command; "all"/"new" truncate to one line capped at ``tool_preview_length``. Consecutive
        terminal calls drop the repeated header so back-to-back commands render as adjacent blocks,
        except when folded (``fold``): a spoiler must open on a text line, not on a fence.
        """
        if not (
            getattr(adapter, "supports_code_blocks", False) and tool_name == "terminal" and isinstance(args, dict)
            and isinstance(args.get("command"), str) and args["command"].strip()
        ):
            return None, None
        cmd_full = args["command"].rstrip()
        header = "" if self._ctx.last_was_terminal_block[0] and not fold else t("gateway.progress.tool_head", emoji=emoji, tool=tool_name) + "\n"
        cap = self._preview_cap()
        lines = cmd_full.splitlines()
        cmd_short = lines[0] if lines else cmd_full
        if len(cmd_short) > cap:
            cmd_short = cmd_short[:cap - 3] + "..."
        elif len(lines) > 1:
            cmd_short += " ..."
        return f"{header}```\n{cmd_full}\n```", f"{header}```\n{cmd_short}\n```"

    def _progress_build_message(self, tool_name, preview, args) -> Optional[str]:
        """Render the progress line. Verbose mode queues directly (no dedup) and returns None."""
        ctx = self._ctx
        from agent.display import get_tool_emoji
        emoji = get_tool_emoji(tool_name, default="⚙️")
        if _latest_only(self._ctx):  # ty: ignore[missing-attribute]
            from agent.display import get_tool_verb
            verb = get_tool_verb(tool_name)
            return f"{emoji} {verb}…" if verb else t("gateway.progress.tool_pending", emoji=emoji, tool=tool_name)
        try:
            adapter = self._runner._delivery_adapter_for(ctx.source)
        except Exception:
            adapter = None
        fold = getattr(ctx, "tool_progress_fold", False)
        code_full, code_short = self._progress_terminal_blocks(adapter, tool_name, args, emoji, fold)
        verbose = ctx.progress_mode == "verbose"
        code = code_full if verbose or fold else code_short  # a folded command is hidden: show it whole
        ctx.last_was_terminal_block[0] = code is not None
        if verbose:
            if code is None and args:
                from agent.display import get_tool_preview_max_len, verbose_tool_args_text
                # tool_preview_length 0 (default) = no truncation in verbose mode; the user asked
                # for full detail and platform message-length limits handle the rest.
                args_str = verbose_tool_args_text(args, get_tool_preview_max_len(),
                                                  getattr(adapter, "supports_code_blocks", False))
                code = t("gateway.progress.tool_verbose", emoji=emoji, tool=tool_name, keys=list(args.keys()), args=args_str)
            elif code is None:
                code = (t("gateway.progress.tool_preview", emoji=emoji, tool=tool_name, preview=preview) if preview
                        else t("gateway.progress.tool_pending", emoji=emoji, tool=tool_name))
            ctx.progress_queue.put(_fold_tool_line(code) if fold else code)
            return None
        if code is not None:
            return code
        if not preview:
            return t("gateway.progress.tool_pending", emoji=emoji, tool=tool_name)
        from agent.display import get_tool_verb, prepare_tool_preview, tool_verb_connector, verb_drops_preview
        prepared = prepare_tool_preview(tool_name, args, fallback=preview, max_len=self._preview_cap())
        preview = adapter.format_tool_preview(prepared) if adapter is not None else prepared.text
        # Friendly labels: human-phrased line for built-in tools ("🔍 Searching the web for ...")
        # by prefixing the verb onto the computed preview, so the command/url/query is kept.
        verb = get_tool_verb(tool_name)
        if not verb:
            return t("gateway.progress.tool_preview", emoji=emoji, tool=tool_name, preview=preview)
        return f"{emoji} {verb}" if verb_drops_preview(tool_name) else f"{emoji} {verb}{tool_verb_connector(tool_name)}{preview}"

    def _progress_emit(self, msg: str) -> None:
        """Dedup consecutive identical lines (execute_code boilerplate), then route to the native
        stream bubble when the consumer accepts tool progress, else the progress queue."""
        ctx = self._ctx
        sc = self._stream_consumer()
        native = sc is not None and getattr(sc, "accepts_tool_progress", False)
        if _latest_only(ctx):
            # Repeats too: text in between may have cleared the line, which this thread cannot see.
            if native:
                sc.on_tool_progress(msg, replace=True)
            else:
                ctx.progress_queue.put(_ToolAction(msg))
            return
        if msg == ctx.last_progress_msg[0]:
            ctx.repeat_count[0] += 1
            if native:
                sc.on_tool_progress(_append_progress_repeat_count(msg, ctx.repeat_count[0] + 1))
            else:
                ctx.progress_queue.put(("__dedup__", msg, ctx.repeat_count[0]))
            return
        ctx.last_progress_msg[0], ctx.repeat_count[0] = msg, 0
        if native:
            sc.on_tool_progress(msg)
        else:
            ctx.progress_queue.put(_fold_tool_line(msg) if getattr(ctx, "tool_progress_fold", False) else msg)

    # ── Slack-native task cards (progress-queue drain) ──────────────────────────────────────

    @dataclasses.dataclass
    class _TaskCardState:
        """Task-card rail state for ``_send_native_task_card_progress``."""
        adapter: Any
        tasks: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
        task_order: list[str] = dataclasses.field(default_factory=list)
        fallback_msg_id: Optional[str] = None
        native_failed: bool = False
        # TERMINAL for the turn, distinct from native_failed: no later publication
        # in this turn may deliver task text through the native lane OR the text
        # fallback. Two causes, both properties of the destination rather than of
        # one attempt: the connector's egress guard refused the chat, or the chat
        # cannot host a card (no thread anchor). Declared rather than set
        # dynamically so the state is visible where it lives.
        publication_suppressed: bool = False
        anonymous_seq: int = 0
        latest_only: bool = False  # the text fallback shows only the current action

        @staticmethod
        def _compact(value: Any, limit: int = 120) -> str:
            text = re.sub(r"\s+", " ", str(value or "")).strip()
            return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."

        def visible_tasks(self) -> list[dict[str, str]]:
            return [self.tasks[task_id] for task_id in self.task_order[-8:]]

        def fallback_text(self) -> str:
            labels = {"in_progress": t("gateway.progress.task_status_running"),
                      "complete": t("gateway.progress.task_status_complete"),
                      "error": t("gateway.progress.task_status_error")}
            tasks = self.visible_tasks()
            if self.latest_only:  # the newest running action (else the newest), without its preview
                running = [task for task in tasks if task["status"] == "in_progress"] or tasks
                tasks = [{**task, "title": task["title"].partition(" - ")[0]} for task in running[-1:]]
            lines = [t("gateway.progress.task_line", title=task["title"], status=labels.get(task["status"], task["status"]))
                     for task in tasks]
            return t("gateway.progress.task_card_title") + "\n" + "\n".join(lines)

        def _upsert(self, call_id: str, title: str) -> dict[str, str]:
            if call_id not in self.tasks:
                self.task_order.append(call_id)
            self.tasks[call_id] = {"id": call_id, "title": self._compact(title), "status": "in_progress"}
            return self.tasks[call_id]

        def apply_event(self, raw: Any) -> bool:
            event_type = raw.get("type") if isinstance(raw, dict) else None
            if event_type not in {"tool.started", "tool.completed"}:
                return False
            call_id = str(raw.get("tool_call_id") or "")
            if not call_id:
                self.anonymous_seq += 1
                call_id = f"anonymous_{self.anonymous_seq}"
            tool_name = str(raw.get("tool_name") or "tool")
            if event_type == "tool.started":
                preview = self._compact(raw.get("preview"), 64)
                self._upsert(call_id, f"{tool_name} - {preview}" if preview else tool_name)
                return True
            # Completion-only events are rare but valid on some runtimes; keep their real ID instead
            # of guessing a same-name pending call.
            task = self.tasks.get(call_id) or self._upsert(call_id, tool_name)
            task["status"] = "error" if raw.get("is_error") else "complete"
            return True

    async def _task_card_send_or_edit_fallback(self, st) -> None:
        ctx = self._ctx
        text = st.fallback_text()
        from gateway.relay.egress import declined_send

        if st.publication_suppressed:
            return
        if st.fallback_msg_id:
            result = await st.adapter.edit_message(
                chat_id=ctx.source.chat_id, message_id=st.fallback_msg_id, content=text, metadata=ctx._progress_metadata,
            )
            if getattr(result, "success", False):
                return
            # P5(b): R5-4 made a declined native CARD terminal but left this
            # editable-text fallback: a declined edit fell through to
            # _send_progress_text and re-sent the same task text to the refused
            # chat. The decline must set the terminal state here too.
            if declined_send(result):
                logger.warning(
                    "Task-card fallback edit DECLINED by the connector's egress "
                    "guard; suppressing progress delivery for the rest of this "
                    "turn (the destination is not approved)"
                )
                st.publication_suppressed = True
                return
            if st.latest_only:
                return  # never a second message: the next event tries this one again
        result = await self._send_progress_text(st, text)
        if getattr(result, "success", False) and getattr(result, "message_id", None):
            st.fallback_msg_id = str(result.message_id)
        elif getattr(result, "success", False) and st.latest_only:
            st.publication_suppressed = True  # nothing to edit

    async def _task_card_publish(self, st) -> None:
        ctx = self._ctx
        if not st.tasks:
            return
        if st.publication_suppressed:
            # Publication was suppressed earlier in the turn (egress refusal or a chat
            # that cannot host a card); every later publication would re-deliver the
            # same task text there.
            return
        # Resolve eligibility in the owning adapter BEFORE transport I/O: a first
        # timeout/disconnect must not turn an un-cardable chat into text fallback.
        # Optional for older adapters; only an explicit False refuses publication.
        destination_supported = getattr(st.adapter, "native_task_card_destination_supported", None)
        if callable(destination_supported) and destination_supported(
            ctx.source.chat_id, reply_to=ctx._progress_reply_to, metadata=ctx._progress_metadata,
        ) is False:
            self._task_card_uncardable_destination(st)
            if st.publication_suppressed:
                return
        if not st.native_failed:
            result = await st.adapter.send_native_task_card_progress(
                chat_id=ctx.source.chat_id, tasks=st.visible_tasks(), title=t("gateway.progress.task_card_title"),
                reply_to=ctx._progress_reply_to, metadata=ctx._progress_metadata, fallback_text=st.fallback_text(),
            )
            if getattr(result, "success", False):
                return
            # P5(b): an AUTHORIZATION decline is not a broken card lane. The
            # fallback below sends the same task text to the same chat, which
            # turns a refused card into delivered plain text. Stop the lane
            # without re-delivering; the refusal is already logged.
            from gateway.relay.egress import declined_send

            if declined_send(result):
                # TERMINAL, and stored SEPARATELY from native_failed. Reusing
                # native_failed suppressed exactly ONE update: the next progress
                # event skipped this branch (the lane is already "failed") and
                # went straight to the text fallback. A refusal does not expire
                # after one tick.
                st.publication_suppressed = True
                st.native_failed = True
                logger.warning(
                    "Slack native task-card progress DECLINED by the connector's "
                    "egress guard — suppressing the text fallback for the rest "
                    "of this turn (the destination is not approved)"
                )
                return
            st.native_failed = True
            from gateway.run_turn_runner import _CARD_DESTINATION_REFUSALS
            if getattr(result, "error", None) in _CARD_DESTINATION_REFUSALS:
                self._task_card_uncardable_destination(st, getattr(result, "error", "unknown error"))
                if st.publication_suppressed:
                    return
            else:
                logger.warning(
                    "Slack native task-card progress failed; falling back "
                    "to an editable text update: %s", getattr(result, "error", "unknown error"),
                )
        # Once the native rail fails, every later lifecycle event edits the same fallback message.
        await self._task_card_send_or_edit_fallback(st)

    def _task_card_uncardable_destination(self, st, reason: str = "no thread anchor") -> None:
        """The chat cannot host a card (flat DM: no thread anchor) — a property of the destination,
        not a transient outage. The text fallback exists to keep a WORKING card lane live through a
        transient failure, not to invent text bubbles the operator never asked for: with Slack's tier
        default (``tool_progress: off``) the lane goes silent for the turn. An operator who WROTE
        ``new``/``all`` asked for text progress, so the editable fallback carries it instead."""
        if self._ctx.tool_progress_enabled:
            st.native_failed = True
            logger.info(
                "Slack native task cards are unsupported for this destination (%s); "
                "tool progress continues as an editable text update", reason,
            )
            return
        st.publication_suppressed = True
        logger.info(
            "Slack native task cards are unsupported for this destination (%s); "
            "tool progress stays off for this turn", reason,
        )

    def _task_card_drain(self, st) -> bool:
        changed = False
        try:
            while True:
                changed = st.apply_event(self._ctx.progress_queue.get_nowait()) or changed
        except queue.Empty:
            pass
        except Exception:
            logger.debug("Slack native progress queue drain failed", exc_info=True)
        return changed

    async def _send_native_task_card_progress(self, adapter) -> None:
        """Drain progress into native cards; supported destinations retain editable fallback.
        Unsupported destinations and egress refusals suppress publication, never finalization.

        See #29483.
        """
        ctx = self._ctx
        st = self._TaskCardState(adapter, latest_only=_latest_only(ctx))
        try:
            while ctx._run_still_current():
                try:
                    raw = ctx.progress_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.1)
                    continue
                if not self._agent_interrupted() and st.apply_event(raw):
                    await self._task_card_publish(st)
        except asyncio.CancelledError:
            if self._task_card_drain(st) and ctx._run_still_current() and not self._agent_interrupted():
                await self._task_card_publish(st)
        finally:
            if hasattr(adapter, "stop_native_task_card_progress"):
                # Best-effort on the turn-cleanup path: an escaping transport exception would skip
                # final-delivery logic (cleanup awaits catch only CancelledError).
                try:
                    await adapter.stop_native_task_card_progress(
                        ctx.source.chat_id, reply_to=ctx._progress_reply_to, metadata=ctx._progress_metadata,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    logger.debug("task-card stop failed during turn cleanup", exc_info=True)

    # ── editable progress bubbles (progress-queue drain) ────────────────────────────────────

    @dataclasses.dataclass
    class _ProgressEditState:
        """Mutable editable-bubble state shared by ``send_progress_messages`` and its helpers."""
        adapter: Any
        progress_lines: list
        progress_msg_id: Any
        can_edit: bool
        _progress_len_fn: Any
        _PROGRESS_TEXT_LIMIT: int
        _edit_accepts_metadata: bool
        # monotonic() until which a flood-refused edit's retry_after runs: no progress call fires
        # into that window, the buffer just keeps absorbing lines (#76494).
        flood_until: float = 0.0
        # A progress update held back by that window or by the edit throttle: delivered once it closes,
        # even when no further tool event arrives (a long-running last tool must not leave the bubble stale).
        flood_pending: bool = False
        held_line: Any = None  # one message per tool: the line taken off the queue but not sent yet (throttle)
        shown: Any = None  # (message_id, text) of the last confirmed send/edit: the final flush skips a repeat
        # (message_id, text) of bubbles a content reset closed while their update was flood-held.
        owed_bubbles: list = dataclasses.field(default_factory=list)
        # The buffer (no bubble id yet) holds a remainder a reset carried out of a flood-held
        # bubble: owed as a fresh bubble, so a further reset carries it on instead of clearing it.
        owed_fresh: bool = False
        owed_send_failures: int = 0
        # A split send/edit the adapter delivered only partly, with its certain-undelivered tail
        # (``raw_response["undelivered_chunks"]``): only that tail is retried, ahead of newer lines.
        owed_tail: Any = None
        owed_tail_failures: int = 0
        unconfirmed_edits: int = 0  # edits in a row that may not have landed (``_owe_unconfirmed_edit``)
        # The turn folds tool progress: its lines are ``("__fold__", text, is_tool)``, and a bubble
        # holding one is rendered by ``_render_fold``.
        fold: bool = False

    def _progress_edit_state(self, adapter, fold: bool = False) -> TurnRunner._ProgressEditState:
        ctx = self._ctx
        len_fn = adapter.message_len_fn if isinstance(adapter, BasePlatformAdapter) else len
        try:
            raw_limit = int(getattr(adapter, "MAX_MESSAGE_LENGTH", 4000) or 4000)
        except Exception:  # health: allow BLE001 -- moved unchanged from run_turn_runner.py (main has the same handler): a plugin adapter's odd MAX_MESSAGE_LENGTH falls back to 4000
            raw_limit = 4000
        # Per-chat resolution (relay adapter fronting N platforms): cap and length unit follow the
        # chat's underlying platform; native adapters return their scalar/property unchanged.
        if isinstance(adapter, BasePlatformAdapter):
            with suppress(Exception):
                raw_limit = int(adapter.max_message_length_for_chat(ctx.source.chat_id) or 4000)
                len_fn = adapter.message_len_fn_for_chat(ctx.source.chat_id)
        return self._ProgressEditState(
            adapter=adapter, progress_lines=[], progress_msg_id=None,
            # "separate" = one message per tool (pre-v0.9 behavior)
            can_edit=ctx.progress_grouping != "separate",
            _progress_len_fn=len_fn,
            # Leave room for platform quirks / formatting; tiny test adapters keep a usable limit.
            _PROGRESS_TEXT_LIMIT=max(1, raw_limit - (64 if raw_limit > 128 else 0)),
            # Overflow edits pass metadata (Telegram topic/thread routing) only when edit_message takes it.
            _edit_accepts_metadata=bool(ctx._progress_metadata) and _accepts_keyword(adapter.edit_message, "metadata"),
            fold=fold,
        )

    async def _edit_progress_message(self, st, message_id: str, content: str):
        ctx = self._ctx
        kwargs = {"chat_id": ctx.source.chat_id, "message_id": message_id, "content": content}
        if getattr(st.adapter, "REQUIRES_EDIT_FINALIZE", False):
            kwargs["finalize"] = True
        if st._edit_accepts_metadata:
            kwargs["metadata"] = ctx._progress_metadata
        result = await st.adapter.edit_message(**kwargs)
        if result.success:
            st.unconfirmed_edits, st.shown = 0, (message_id, content)
        return result

    @staticmethod
    def _progress_text(lines: list) -> str:
        if any(map(_is_folded, lines)):
            return _render_fold(lines)
        return "\n".join(str(line) for line in lines)

    @staticmethod
    def _cap_sized_pieces(st, line) -> list:
        """One progress item as pieces that each fit the cap: a /verbose terminal block is one item of
        any length, and a group holding it would make the adapter split the message itself, so a
        partial delivery could no longer be settled or carried by line. Fences are closed/reopened."""
        if getattr(st, "fold", False):
            return _fold_pieces(line, st._PROGRESS_TEXT_LIMIT, st._progress_len_fn)
        text = str(line)
        if st._progress_len_fn(text) <= st._PROGRESS_TEXT_LIMIT:
            return [line]
        chunks = BasePlatformAdapter.truncate_message(text, st._PROGRESS_TEXT_LIMIT, len_fn=st._progress_len_fn)
        return [re.sub(r" \(\d+/\d+\)$", "", chunk) for chunk in chunks]

    def _split_progress_groups(self, st, lines: list) -> list[list]:
        """Partition progress lines into platform-sized editable bubbles."""
        groups: list[list] = []
        current: list = []
        for line in (piece for item in lines for piece in self._cap_sized_pieces(st, item)):
            candidate = current + [line]
            if current and st._progress_len_fn(self._progress_text(candidate)) > st._PROGRESS_TEXT_LIMIT:
                groups.append(current)
                candidate = [line]
            current = candidate
        return groups + ([current] if current else [])

    async def _send_progress_text(self, st, text: str):
        ctx = self._ctx
        result = await st.adapter.send(
            chat_id=ctx.source.chat_id, content=text, reply_to=ctx._progress_reply_to, metadata=ctx._progress_metadata,
        )
        if result.success:
            st.shown = (result.message_id, text)
        self._track_progress_result(result)
        return result

    async def _send_progress_line(self, st, line):
        """One queued line as its own message (no editable bubble). A folded line goes as cap-sized,
        self-contained messages: handed whole to the adapter it would be split through the spoiler.
        They stop at the first failed send, a partial delivery once one landed (``send_chunks``)."""
        groups = self._split_progress_groups(st, [line]) if getattr(st, "fold", False) else [[line]]
        return await send_chunks([self._progress_text(g) for g in groups], lambda text: self._send_progress_text(st, text))

    @staticmethod
    def _hold_partial_tail(st, result) -> bool:
        """True when the adapter delivered a split payload only partly (its head is on screen and must
        never be sent again). The tail it reports certain-undelivered (``undelivered_chunks``) becomes
        ``st.owed_tail``; an uncertain tail (timeout) is not resent, as ``_send_with_retry`` does."""
        if not BasePlatformAdapter._is_partial_delivery(result):
            return False
        if result.raw_response.get("undelivered_chunks"):
            st.owed_tail = result
        return True

    def _settle_partial_progress(self, st, result, rest: list) -> bool:
        """A partly delivered progress group is settled, never retried whole: its unsent tail is owed on
        its own and the groups after it (``rest``) are carried as a fresh bubble that follows the tail."""
        if not self._hold_partial_tail(st, result):
            return False
        _note_flood(st, result)
        st.progress_msg_id, st.progress_lines = None, rest
        st.owed_fresh = st.flood_pending = bool(rest)
        return True

    async def _owed_tail_blocks(self, st) -> bool:
        """Deliver the owed tail of a partial split first; True while it is still owed (newer progress
        then waits behind it, so the chat reads in order)."""
        if st.owed_tail is None:
            return False
        resume = getattr(st.adapter, "_resume_partial_send", None)
        ctx = self._ctx
        result = resume and await resume(
            ctx.source.chat_id, st.owed_tail, reply_to=ctx._progress_reply_to, metadata=ctx._progress_metadata)
        if result is None or result.success:
            if result is not None:
                self._track_progress_result(result)
            st.owed_tail, st.owed_tail_failures = None, 0  # landed, or the adapter cannot resume: never replay the head
            return False
        raw = result.raw_response if isinstance(result.raw_response, dict) else {}
        flooded = _note_flood(st, result)
        st.owed_tail_failures += 0 if flooded else 1
        if raw.get("undelivered_chunks") and (flooded or st.owed_tail_failures < _OWED_SEND_ATTEMPTS):
            st.owed_tail = result  # only what is still certain-undelivered stays owed
            return True
        if not flooded:
            logger.warning("Progress: gave up on the undelivered tail of a split tool-progress message")
        st.owed_tail, st.owed_tail_failures = None, 0
        return False

    async def _roll_progress_overflow_if_needed(self, st) -> bool:
        """Start fresh editable progress bubbles before a bubble exceeds limit.

        Returns True when it delivered/split the buffer or a transient edit failure left it
        intact for retry — either way the caller skips the normal send/edit path this tick.
        """
        if not st.progress_lines or not st.can_edit or _in_flood_window(st):
            return False
        groups = self._split_progress_groups(st, st.progress_lines)
        if len(groups) <= 1:
            return False
        if await self._owed_tail_blocks(st):
            return True  # newer bubbles wait behind the owed tail of an earlier split
        if st.progress_msg_id is not None:
            result = await self._edit_progress_message(st, st.progress_msg_id, self._progress_text(groups[0]))
            if _owe_unconfirmed_edit(st, result):
                return True
            if self._settle_partial_progress(st, result, [line for g in groups[1:] for line in g]):
                return True
            if not result.success:
                if getattr(result, "retryable", False) or _note_flood(st, result):
                    logger.debug("[%s] Transient overflow edit failure — keeping can_edit=True", st.adapter.name)
                    return True
                st.can_edit = False
                # Fall back to the existing non-edit behavior.
                return False
            groups = groups[1:]
        for i, group in enumerate(groups):
            result = await self._send_progress_text(st, self._progress_text(group))
            if self._settle_partial_progress(st, result, [line for g in groups[i + 1:] for line in g]):
                return True
            if not result.success and _note_flood(st, result):
                # Confirmed non-delivery: stop sending into the window; the unsent continuations stay
                # owed and go out as a fresh bubble rather than overwriting the last one.
                st.progress_msg_id, st.progress_lines = None, [line for g in groups[i:] for line in g]
                return True
            if st.owed_fresh and not result.success and _owed_send_failed(st):
                st.progress_msg_id, st.progress_lines = None, [line for g in groups[i:] for line in g]
                return True
            if result.success and result.message_id:
                st.progress_msg_id = result.message_id
                st.owed_send_failures = 0
        st.flood_pending = st.owed_fresh = False
        # The newest continuation is the only mutable bubble: keep just its lines so later
        # edits update it instead of replaying the full transcript into new messages.
        st.progress_lines = groups[-1]
        return True

    @staticmethod
    def _is_reset_marker(raw) -> bool:
        return isinstance(raw, tuple) and len(raw) >= 1 and raw[0] == "__reset__"

    def _reset_progress_bubble(self, st) -> None:
        """Content bubble landed — close the tool-progress bubble so the next tool starts fresh
        below it; else tool edits hit the ORIGINAL message above (out of order)."""
        carried: list = []
        # latest: what is still held back belongs below the content, not on the message above.
        if _latest_only(self._ctx):  # ty: ignore[missing-attribute]
            carried = _unshown_lines(st, st.progress_lines, actions=st.flood_pending)
            st.flood_pending = bool(carried)
        elif st.flood_pending and st.can_edit and st.progress_msg_id is not None and st.progress_lines:
            # The window kept the overflow roll from running, so the bubble may hold more than one
            # message: owe the closed bubble one cap-sized edit and carry the rest into the next
            # bubble, where the roll sends it and stops at a flood refusal. A whole-buffer edit makes
            # the adapter split it and re-post its continuations on every retry (#151789).
            first, *rest = self._split_progress_groups(st, st.progress_lines)
            st.owed_bubbles.append((st.progress_msg_id, self._progress_text(first)))
            carried = [line for group in rest for line in group]
        elif st.owed_fresh and st.progress_msg_id is None:
            carried = st.progress_lines  # a carried remainder still unsent: it rides on to the next bubble
        st.owed_fresh = bool(carried)
        st.progress_msg_id, st.progress_lines = None, carried
        self._ctx.last_progress_msg[0], self._ctx.repeat_count[0] = None, 0

    def _progress_absorb(self, st, raw) -> Any:
        """Fold a queue item into the bubble buffer; returns the line to render this tick."""
        if isinstance(raw, tuple) and len(raw) == 3 and raw[0] == "__dedup__":
            _, base_msg, count = raw
            if not st.progress_lines:
                return _fold_tool_line(base_msg) if getattr(st, "fold", False) else base_msg
            line = _append_progress_repeat_count(base_msg, count + 1)
            st.progress_lines[-1] = _fold_tool_line(line) if getattr(st, "fold", False) else line
            return st.progress_lines[-1]
        if isinstance(raw, _ToolAction):
            st.progress_lines = [line for line in st.progress_lines if not isinstance(line, _ToolAction)]
        st.progress_lines.append(raw)
        return raw

    async def _flush_progress_edit(self, st) -> None:
        text = self._progress_text(st.progress_lines)
        if st.can_edit and text and st.progress_msg_id and not _in_flood_window(st) and st.shown != (st.progress_msg_id, text):
            with suppress(Exception):
                await self._edit_progress_message(st, st.progress_msg_id, text)

    async def _flush_unsent_lines(self, st) -> None:
        """Turn end without edits (one message per tool): the held line and everything still queued go out
        in order as one message, since a message each would burst into the rate limit just before the answer."""
        ctx = self._ctx  # ty: ignore[missing-attribute]
        lines = [] if st.held_line is None else [st.held_line]
        if _latest_only(ctx):
            lines = list(st.progress_lines)  # it includes the held line
        with suppress(queue.Empty):
            while True:
                raw = ctx.progress_queue.get_nowait()
                if self._is_reset_marker(raw):
                    self._reset_progress_bubble(st)
                    continue
                line = self._progress_absorb(st, raw)
                if isinstance(raw, tuple) and raw[0] == "__dedup__" and lines:
                    lines[-1] = line  # a repeat counter updates the line it counts (a folded line is a tuple too)
                else:
                    lines.append(line)
        if not lines and st.flood_pending:
            lines = st.progress_lines[-1:]  # refused by flood control earlier and still owed
        if _latest_only(ctx):
            lines = _unshown_lines(st, lines, actions=False)
        with suppress(Exception):
            if not lines or _in_flood_window(st) or await self._owed_tail_blocks(st):
                return
            for group in self._split_progress_groups(st, lines):
                if not (await self._send_progress_text(st, self._progress_text(group))).success:
                    return

    async def _drain_progress_on_cancel(self, st) -> None:
        ctx = self._ctx
        if not ctx._run_still_current() or self._agent_interrupted():
            self._drain_progress_queue()  # as in the loop: nothing renders after a stop
            return
        if not st.can_edit:
            await self._flush_unsent_lines(st)
            return
        with suppress(Exception):
            while not ctx.progress_queue.empty():
                raw = ctx.progress_queue.get_nowait()
                if self._is_reset_marker(raw):
                    # Content-bubble marker during drain: close the current progress bubble
                    # and start a fresh one for tool lines that arrived after.
                    if not _latest_only(ctx):
                        await self._roll_progress_overflow_if_needed(st)
                        await self._flush_progress_edit(st)
                    self._reset_progress_bubble(st)
                else:
                    self._progress_absorb(st, raw)
                    await self._roll_progress_overflow_if_needed(st)
        # Final edit with all remaining tools (only if editing works)
        if st.can_edit and st.progress_lines and st.progress_msg_id:
            await self._roll_progress_overflow_if_needed(st)
        if not _latest_only(ctx):
            await self._flush_progress_edit(st)
        elif st.progress_msg_id:
            with suppress(Exception):  # a refused edit still sends the text that is not a tool action
                await self._progress_send_or_edit(st, "")
        else:
            await self._flush_unsent_lines(st)

    async def _progress_restore_typing(self, st) -> None:
        ctx = self._ctx
        await asyncio.sleep(0.3)
        if ctx._run_still_current():
            # On this turn's own message, as its refresh: the chat's latest may be a newer one.
            await st.adapter.send_typing(ctx.source.chat_id, metadata=typing_metadata_for_turn(
                st.adapter, ctx.source.chat_id, ctx.event_message_id, ctx._progress_metadata))

    async def _progress_send_or_edit(self, st, msg) -> bool:
        """Deliver this tick's bubble. Returns False on a transient edit failure (retry next tick).

        Transient network errors (ConnectError, timeouts) must not disable editing; only permanent
        failures (not found, permissions) set can_edit=False. Flood control backs off but keeps editing.
        """
        ctx = self._ctx  # ty: ignore[missing-attribute]
        if _in_flood_window(st):
            st.flood_pending = True
            return False
        if await self._owed_tail_blocks(st):
            st.flood_pending = True  # this tick's lines follow the owed tail of an earlier split
            return False
        if st.can_edit and st.progress_msg_id is not None:
            if _latest_only(ctx) and st.shown == (st.progress_msg_id, self._progress_text(st.progress_lines)):
                st.flood_pending = False
                return True  # the same action again
            result = await self._edit_progress_message(st, st.progress_msg_id, self._progress_text(st.progress_lines))
            if result.success:
                st.flood_pending = False
                return True
            if _owe_unconfirmed_edit(st, result):
                return False
            if self._settle_partial_progress(st, result, []):
                return True
            if getattr(result, "retryable", False):
                logger.debug("[%s] Transient edit failure — keeping can_edit=True", st.adapter.name)
                return False
            if _note_flood(st, result):
                # Never answer a flood-refused edit with a fresh send into the same chat: Telegram
                # bills every call against the open penalty and escalates it (#76494). The buffer
                # stays intact; a later tick (or the final flush) edits the same bubble.
                logger.info("[%s] Progress edit flood control, backing off", st.adapter.name)
                return False
            st.can_edit = False
            if _latest_only(ctx):
                return await self._progress_send_or_edit(st, msg)
            result = await self._send_progress_line(st, msg)
            if not self._settle_partial_progress(st, result, []):
                _settle_progress_send(st, result)
            return True
        if not st.can_edit and _latest_only(ctx):  # without edits only text that is not a tool action goes out
            st.progress_lines = _unshown_lines(st, st.progress_lines, actions=False)
            msg = self._progress_text(st.progress_lines)
            if not msg:
                st.flood_pending = False
                return True
        # First tool: send all accumulated text as a new message; editing unsupported: just this line.
        result = await (self._send_progress_text(st, self._progress_text(st.progress_lines)) if st.can_edit
                        else self._send_progress_line(st, msg))
        if self._settle_partial_progress(st, result, []):
            return True
        if st.owed_fresh and not result.success and not _note_flood(st, result) and _owed_send_failed(st):
            return True
        _settle_progress_send(st, result)
        if result.success and result.message_id:
            st.progress_msg_id = result.message_id
            st.owed_fresh, st.owed_send_failures = False, 0
        elif result.success and _latest_only(ctx):
            st.can_edit = False  # nothing to edit: no further tool action in this turn
        if _latest_only(ctx) and not st.can_edit and not st.flood_pending:
            st.progress_lines = []  # sent, or failed in a way that may have landed: never repeated
        return True

    async def _deliver_flood_pending_progress(self, st) -> bool:
        """Idle tick: push the update a flood window or the edit throttle held back once it has closed.

        Returns True when it attempted delivery, so the caller spaces retries by the edit interval.
        The update stays owed until a send/edit lands (the delivery paths retire it), so a transient
        failure is retried on a later tick instead of being dropped.
        """
        if _in_flood_window(st) or not ((st.flood_pending and st.progress_lines) or st.owed_bubbles or st.owed_tail):
            return False
        if not self._ctx._run_still_current() or self._agent_interrupted():
            return False
        if st.owed_bubbles:
            pending = st.flood_pending
            result = await self._edit_progress_message(st, *st.owed_bubbles[0])
            if _owe_unconfirmed_edit(st, result):
                if not st.flood_pending:
                    logger.warning("Progress: gave up on a closed tool-progress message after %d unconfirmed edits",
                                   st.unconfirmed_edits)
                    st.owed_bubbles.pop(0)
                    st.unconfirmed_edits = 0
                st.flood_pending = pending  # it says whether the current bubble is owed, not this closed one
                return True
            # A partial split already put its head on screen: replaying it re-posts those
            # continuations, so it is settled once (a flood refusal still opens the window) and
            # only the tail the adapter reports certain-undelivered stays owed.
            partial = self._hold_partial_tail(st, result)
            flooded = not result.success and _note_flood(st, result)
            if result.success or partial or not (getattr(result, "retryable", False) or flooded):
                st.owed_bubbles.pop(0)
            return True
        if st.owed_tail is not None and (await self._owed_tail_blocks(st) or not (st.flood_pending and st.progress_lines)):
            return True
        if not await self._roll_progress_overflow_if_needed(st):
            await self._progress_send_or_edit(st, st.progress_lines[-1])
        return True

    async def send_progress_messages(self):
        ctx = self._ctx
        adapter = self._runner._delivery_adapter_for(ctx.source) if ctx.progress_queue else None
        if not adapter:
            return
        if ctx._native_slack_task_cards and hasattr(adapter, "send_native_task_card_progress"):
            await self._send_native_task_card_progress(adapter)
            return
        # Skip tool progress for platforms that can't edit messages (e.g. iMessage/BlueBubbles):
        # each update would be a separate bubble. getattr, not attribute access: duck-typed
        # adapters (test fakes, minimal plugins) may lack edit_message — treated as "can't edit".
        adapter_edit = getattr(type(adapter), "edit_message", None)
        if adapter_edit is None or adapter_edit is BasePlatformAdapter.edit_message:
            self._drain_progress_queue()
            return
        st = self._progress_edit_state(adapter, fold=getattr(ctx, "tool_progress_fold", False))
        try:
            await self._run_progress_loop(st)
        except asyncio.CancelledError:  # caught out here: the turn may end during any of the loop's sleeps
            await self._drain_progress_on_cancel(st)

    async def _run_progress_loop(self, st) -> None:
        ctx = self._ctx  # ty: ignore[missing-attribute]
        last_edit_ts = 0.0
        EDIT_INTERVAL = 1.5  # Minimum seconds between edits (Telegram flood control)
        while True:
            try:
                if not ctx._run_still_current():
                    self._drain_progress_queue()
                    return
                try:
                    raw = ctx.progress_queue.get_nowait()
                except queue.Empty:
                    if time.monotonic() - last_edit_ts >= EDIT_INTERVAL and await self._deliver_flood_pending_progress(st):
                        last_edit_ts = time.monotonic()
                    await asyncio.sleep(0.3)
                    continue
                # Drain silently when interrupted: events queued in the window between tool parse
                # and interrupt processing should not render as bubbles.
                if self._agent_interrupted():
                    await asyncio.sleep(0)
                    continue
                if self._is_reset_marker(raw):
                    self._reset_progress_bubble(st)
                    continue
                msg = self._progress_absorb(st, raw)
                if _latest_only(ctx) and not ctx.progress_queue.empty():
                    st.flood_pending = True  # first take what is queued: a newer action, or text it belongs below
                    continue
                if not await self._roll_progress_overflow_if_needed(st):
                    # Throttle edits: batch rapid tool updates into fewer API calls (grammY pattern:
                    # proactively rate-limit rather than react to 429s). Loop back to drain further
                    # queued messages before sending a single batched edit.
                    remaining = EDIT_INTERVAL - (time.monotonic() - last_edit_ts)
                    if remaining > 0:
                        if st.can_edit:
                            st.flood_pending = True  # owed: the idle tick shows it if no further event does
                        else:
                            st.held_line = msg  # owed: the turn may end during this sleep
                        await asyncio.sleep(remaining)
                        # Batch newer lines if available. Otherwise send the held line without waiting for another
                        # tool. One message per tool (no edits) has no later batch to carry this line.
                        if self._agent_interrupted() or (st.can_edit and not ctx.progress_queue.empty()):
                            continue
                    if not ctx._run_still_current():
                        return
                    st.held_line = None
                    if not await self._progress_send_or_edit(st, msg):
                        continue
                last_edit_ts = time.monotonic()
                await self._progress_restore_typing(st)
            except Exception as e:
                logger.error("Progress message error: %s", e, exc_info=True)
                await asyncio.sleep(1)

    # ── ID-bearing lifecycle callbacks (agent thread) ───────────────────────────────────────

    def voice_ack_callback(self, call_id, tool_name, args):
        """tool_start_callback: speak a one-time ack in the voice channel."""
        ctx = self._ctx
        if ctx._voice_ack_guild[0] is None or not ctx._run_still_current():
            return
        # Grok Voice hand-off: a silent status note to the voice (rate-limited inside
        # narrate_tool) instead of the one-shot TTS ack.
        if getattr(ctx, "voice_consult_turn", False):
            _rt_ctrl = self._runner._voice_realtime_controller_for_ack(ctx)  # ty: ignore[missing-attribute]
            if _rt_ctrl is not None:
                _rt_ctrl.narrate_tool(tool_name)
            return
        # Any other turn (typed message) while a supervisor session is live: grok owns the
        # speaker — skip the classic TTS ack entirely. The session lives on the turn's own
        # (profile) adapter.
        _rt_session = getattr(self._runner._delivery_adapter_for(ctx.source), "voice_realtime_session", None)  # ty: ignore[missing-attribute]
        if _rt_session is not None and _rt_session(ctx._voice_ack_guild[0]) is not None:
            return
        if ctx._voice_ack_fired[0]:
            return
        ctx._voice_ack_fired[0] = True
        # The bot whose call the guild was resolved on (#139345), not the default profile's.
        adapter = self._runner._delivery_adapter_for(ctx.source)
        if adapter is None or not hasattr(adapter, "play_ack_in_voice"):
            return
        try:
            self._schedule(
                adapter.play_ack_in_voice(ctx._voice_ack_guild[0]), "voice ack scheduling error", loop=ctx._voice_ack_loop,
            )
        except Exception as err:
            logger.debug("voice ack schedule failed: %s", err)

    # Slack-native task cards ride agent.tool_start_callback / tool_complete_callback so start and
    # completion correlate by the REAL tool-call id; name-correlated progress_callback text events
    # would duplicate cards and mispair concurrent calls.

    def _native_card_gate(self) -> bool:
        ctx = self._ctx
        return (bool(ctx.progress_queue) and ctx._run_still_current() and not self._agent_interrupted()
                and not self._skip_discord_voice_consult_text_progress())

    # ── Slack-native task cards: ID-bearing lifecycle callbacks (#29483) ── These ride
    # agent.tool_start_callback / agent.tool_complete_callback so start/completion events correlate by the
    # REAL tool-call id — the name-correlated text events in progress_callback would duplicate cards and
    # mispair concurrent calls to the same tool.
    def native_tool_start_callback(self, call_id, tool_name, args):
        """Queue an ID-correlated native progress start from the agent thread."""
        if not self._native_card_gate():
            return
        from agent.display import build_tool_preview
        name = str(tool_name or "tool")
        self._ctx.progress_queue.put({
            "type": "tool.started", "tool_call_id": str(call_id or ""), "tool_name": name,
            "preview": build_tool_preview(name, args or {}, max_len=64) or "",
        })

    def native_tool_complete_callback(self, call_id, tool_name, args, result):
        """Queue the matching native completion using the real tool-call ID."""
        if not self._native_card_gate():
            return
        from agent.display import _detect_tool_failure
        name = str(tool_name or "tool")
        is_error, _ = _detect_tool_failure(name, result)
        self._ctx.progress_queue.put({
            "type": "tool.completed", "tool_call_id": str(call_id or ""), "tool_name": name, "is_error": bool(is_error),
        })

    def combined_tool_start_callback(self, call_id, tool_name, args):
        """Compose the voice ack + native task-card start consumers."""
        if local_viewer_turn(self):
            from gateway import local_viewer_events
            local_viewer_events.note_tool_start(self, call_id, tool_name, args)
        self._publish_execution("tool.start", _tool_lifecycle_payload(call_id, tool_name, args))
        self._publish_api_tool("tool.start", call_id, tool_name, args)
        if self._ctx._voice_ack_guild[0] is not None:
            self.voice_ack_callback(call_id, tool_name, args)
        if self._ctx._native_slack_task_cards:
            self.native_tool_start_callback(call_id, tool_name, args)

    def combined_tool_complete_callback(self, call_id, tool_name, args, result):
        from agent.display import _detect_tool_failure
        is_error, _ = _detect_tool_failure(tool_name, result)
        owner = self._approval_owner
        live = owner[0].sessions.get(owner[1]) if owner is not None else None
        # A session's /verbose (gateway/session_busy_controls.py) ships the Result block text.
        verbose = live is not None and (getattr(live, "tool_progress_mode", None) or self._ctx.progress_mode) == "verbose"
        payload = _tool_complete_payload(call_id, tool_name, args, result, is_error=is_error, verbose=verbose)
        if local_viewer_turn(self):
            from gateway import local_viewer_events
            payload.update(local_viewer_events.complete_fields(self, call_id, tool_name, args, result, is_error=is_error))
        self._publish_execution("tool.complete", payload)
        if local_viewer_turn(self) and isinstance(payload.get("todos"), list):
            # Task state is application data, not tool chrome: the full snapshot, as the TUI gateway emits it.
            self._publish_execution("todo.updated", {"todos": payload["todos"], "revision": payload.get("revision", 0)})
        self._publish_api_tool("tool.complete", call_id, tool_name, args, result)
        if local_viewer_turn(self):
            from gateway import local_viewer_events
            local_viewer_events.publish_control_if_changed(self)
        if self._ctx._native_slack_task_cards:
            self.native_tool_complete_callback(call_id, tool_name, args, result)

    # ── hook / status bridges (agent thread → gateway loop) ────────────────────────────────

    def _step_callback_sync(self, iteration: int, prev_tools: list) -> None:
        ctx = self._ctx
        if not ctx._run_still_current():
            return
        self._publish_execution("agent.step", {"iteration": iteration})
        if iteration > 1:
            # Each step after the first follows a finished API call: main's CLI repainted its status
            # bar from the agent's counters right then (the last call is covered at turn end). Every
            # turn publishes: a messaging chat opened in a local viewer reads the same frames.
            from gateway.session_usage import publish_usage
            publish_usage(self, ctx.agent_holder[0])
        if not ctx._hooks_ref.loaded_hooks:
            return
        # prev_tools may be list[str] or list[dict] with "name"/"result" keys. Normalise so
        # "tool_names" stays backward-compatible for user hooks that do ', '.join(tool_names).
        names = [(t.get("name") or "") if isinstance(t, dict) else str(t) for t in (prev_tools or [])]
        self._schedule(
            ctx._hooks_ref.emit("agent:step", {
                "platform": ctx.source.platform.value if ctx.source.platform else "",
                "user_id": ctx.source.user_id, "session_id": ctx.session_id,
                "iteration": iteration, "tool_names": names, "tools": prev_tools,
            }),
            "agent:step hook scheduling error",
        )

    def _event_callback_sync(self, event_type: str, context: dict) -> None:
        ctx = self._ctx
        try:
            asyncio.run_coroutine_threadsafe(ctx._hooks_ref.emit(event_type, context), ctx._loop_for_step)
        except Exception as e:
            logger.debug("event_callback hook error: %s", e)

    def _local_notice_callback_sync(self, notice) -> None:
        """``AgentNotice`` -> ``notification.show`` for local viewers (the TUI's payload)."""
        from gateway.warning_notifications import is_diagnostic_notice, render_notification
        ctx = self._ctx
        if ctx.mute_notification_reply or not self._status_live() or not str(notice.text or "").strip():
            return
        render_notification(lambda: self._publish_execution("notification.show", {
            "text": str(notice.text).strip(), "level": notice.level, "kind": notice.kind,
            "ttl_ms": notice.ttl_ms, "key": notice.key, "id": notice.id}),
            platform=ctx.source.platform, user_config=ctx.user_config, diagnostic=is_diagnostic_notice(notice))

    def _local_notice_clear_callback_sync(self, key, scope=None) -> None:
        """Recovery -> ``notification.clear`` for local viewers (main's TUI payload); ``scope`` per
        ``NotificationClearPayload``."""
        if key and self._status_live():
            self._publish_execution("notification.clear", {"key": str(key), **({"scope": scope} if scope else {})})

    def _status_live(self) -> bool:
        """Status adapter present and this run is still the current generation."""
        return bool(self._ctx._status_adapter) and self._ctx._run_still_current()

    def _send_status_text(self, text: str, metadata, log_message: str) -> None:
        from gateway.bot_peer_notices import automatic_notices_allowed
        ctx = self._ctx
        if not automatic_notices_allowed(ctx.source):
            return
        self._schedule(ctx._status_adapter.send(ctx._status_chat_id, text, metadata=metadata), log_message)

    def _attach_session_title_callback(self, agent, ctx) -> None:
        """Wire the platform thread-rename lane onto the agent as `_on_session_title`.

        The titler runs in the turn prologue, so attach before the run, not after it.
        """
        try:
            # Gateway auto-title failures are not user-actionable, so never surface them as messages;
            # overriding the failure sink keeps CLI on _emit_auxiliary_failure while gateway logs debug.
            agent._title_failure_callback = lambda task, exc: logger.debug(
                "Gateway auto-title failure suppressed (not user-visible): %s: %s", task, exc,
            )
            session_id = getattr(agent, "session_id", None)
            if local_viewer_turn(self):
                # Main's CLI repainted its status-bar title when the auto-title landed.
                authority, canonical_id, _generation = self._approval_owner

                async def publish():
                    from gateway.session_contract import SessionRef
                    from gateway.session_local import publish_local_session_info
                    publish_local_session_info(authority, SessionRef(getattr(authority, "profile_id", ""), canonical_id))

                # Read and publish on the owner loop, like every other session.info publisher: read on
                # the title thread, a snapshot from before a model pick could be stamped after it and
                # land last, and viewers accept it (it names the current generation).
                agent._on_session_title = lambda title, title_source: self._schedule(
                    publish(), "Local session title republish failed to schedule")
                return
            runner = self._runner
            source = runner._recover_discord_auto_thread_source(ctx.source, ctx.session_key)
            # Both lanes spend a rate-limited platform call per title, so they use the model's title
            # only (TitleCallback); renaming twice burns Discord's 2-per-10-min budget on a throwaway.
            # Relay Discord predicate is shape-only: whether the connector auto-threaded our reply is
            # only knowable AFTER delivery, so register eagerly and let the rename lane look up the
            # cache at fire time — gating registration on the cache read meant it never registered.
            if runner._is_telegram_topic_lane(source):
                lane = "_schedule_telegram_topic_title_rename"
            elif runner._is_discord_auto_thread_lane(source) or runner._is_relay_discord_channel_lane(source):
                lane = "_schedule_discord_semantic_thread_rename"
            else:
                return
            agent._on_session_title = lambda title, title_source: (
                title_source == "llm" and getattr(runner, lane)(source, session_id, title)
            )
        except Exception:
            logger.debug("Failed to attach session title callback", exc_info=True)

    def _status_callback_sync(self, event_type: str, message: str) -> None:
        from gateway.run import _prepare_gateway_status_message, _redact_gateway_user_facing_secrets, _send_or_update_status_coro
        from gateway.run_status_filter import status_chat_type
        from gateway.warning_notifications import is_warning_status, render_notification
        ctx = self._ctx
        if ctx.mute_notification_reply or not self._status_live():
            return
        # Lifecycle diagnostics (including provider fallback notices) are UI affordances for a
        # human caller. Sending them to a known bot peer can create a new inbound turn and a loop.
        from gateway.bot_peer_notices import automatic_notices_allowed
        if not automatic_notices_allowed(ctx.source):
            logger.debug("status_callback suppressed for bot-authored message: %s", event_type)
            return
        prepared = _prepare_gateway_status_message(ctx.source.platform, event_type, message, status_chat_type(ctx.source))
        if prepared is None:
            logger.debug(
                "status_callback suppressed for %s/%s: %s",
                ctx.source.platform.value if ctx.source.platform else "unknown", event_type,
                _redact_gateway_user_facing_secrets(str(message or ""))[:160],
            )
            return
        # Session keys identify lanes; generations distinguish turns in each lane.
        status_key = event_type
        if ctx.session_key and ctx.run_generation is not None:
            status_key = f"{ctx.session_key}:run:{ctx.run_generation}:{event_type}"

        def present():
            if local_viewer_turn(self):
                from agent.compaction.conversation_compression import compaction_status_kind
                self._publish_execution("status.update", {"kind": compaction_status_kind(event_type, message),
                                                          "text": prepared})
                return
            fut = self._schedule(
                _send_or_update_status_coro(ctx._status_adapter, ctx._status_chat_id, status_key, prepared, ctx._status_thread_metadata),
                f"status_callback ({event_type}) scheduling error",
            )
            if fut is not None and ctx._cleanup_progress:
                fut.add_done_callback(self._track_future_cleanup_id)
        render_notification(present, platform=ctx.source.platform, user_config=ctx.user_config,
                            diagnostic=is_warning_status(event_type, message))


def local_viewer_turn(runner) -> bool:
    """A local route's viewers read the canonical event stream; ``LocalSessionAdapter.send``
    publishes nothing, so status and notices go to that stream instead. So does a conversation its
    chat moved past (gateway/session_detached.py): it delivers through that same adapter."""
    source = getattr(runner._ctx, "source", None) if getattr(runner, "_approval_owner", None) is not None else None
    from gateway.session_detached import detached_route_of
    return getattr(source, "platform", None) == Platform.LOCAL or detached_route_of(source) is not None
