"""Streamed tool-call delta assembly for the chat-completions stream (and Relay's accumulator)."""

import json
import logging
from types import SimpleNamespace
from typing import Optional

from agent.message_sanitization import _repair_tool_call_arguments
from agent.reasoning_carriers import field
from agent.repetition_guard import RepeatedToolCallWatch, is_repetition_dominated

logger = logging.getLogger(__name__)


class _ToolCallAccumulator:
    """Assemble streamed tool-call deltas into complete ``tool_calls`` entries
    (``acc``: slot index -> entry dict). Ollama-compatible endpoints reuse index 0
    for every call in a parallel batch, distinguishing them only by id, so a new
    id at an already-seen raw index is redirected to a fresh slot."""

    def __init__(self):
        self.acc: dict = {}
        self._notified: set = set()
        self._last_id_at_idx: dict = {}      # raw_index -> last seen non-empty id
        self._active_slot_by_idx: dict = {}  # raw_index -> current slot in acc
        # Argument deltas are collected per slot and joined once in ``materialize`` —
        # ``+=`` per chunk rebuilds the whole string every delta (quadratic on big args).
        self._argument_parts: dict[int, list[str]] = {}
        # slot -> (parts scanned, depth, in_string, escaped, started); see ``_arguments_closed``.
        self._arg_scan: dict[int, tuple] = {}
        self._repeat_watch = RepeatedToolCallWatch()
        # Slots of the call named last, the one ``loops`` is following, and the last one it counted.
        self._newest_slot: Optional[int] = None
        self._open_slot: Optional[int] = None
        self._counted_slot: Optional[int] = None
        self.looped = False

    def materialize(self) -> dict:
        """Join buffered argument deltas into each entry's ``arguments``; idempotent. Returns ``acc``."""
        for idx, parts in self._argument_parts.items():
            self.acc[idx]["function"]["arguments"] = "".join(parts)
        return self.acc

    def _starts_new_call(self, tc_delta, slot: int) -> bool:
        """Whether a fresh id at a reused raw index opens a new call (Ollama parallel batch) or
        continues the current one. LM Studio and Kimi send a fresh id on every argument fragment
        with no name, and some MiniMax routes resend the same name on each fragment too: only a
        named delta can start a call, and a same-name one only once the current call's arguments
        have closed (two parallel calls of one tool must still split)."""
        name = getattr(getattr(tc_delta, "function", None), "name", None)
        if not name:
            return False
        if name != self.acc.get(slot, {}).get("function", {}).get("name"):
            return True
        return self._arguments_closed(slot)

    def _arguments_closed(self, slot: int) -> bool:
        """Structural completion (brackets balanced outside strings), not strict JSON validity, so a
        repairable call with a trailing comma still ends its slot. Scans only fragments added since
        the last check: linear over the call, and free for providers that never reach here."""
        parts = self._argument_parts.get(slot, [])
        done, depth, in_string, escaped, started = self._arg_scan.get(slot, (0, 0, False, False, False))
        for ch in "".join(parts[done:]):
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            elif ch == '"':
                in_string = True
            elif ch in "{[":
                depth, started = depth + 1, True
            elif ch in "}]":
                depth -= 1
        self._arg_scan[slot] = (len(parts), depth, in_string, escaped, started)
        return started and depth == 0 and not in_string

    def loops(self) -> bool:
        """Call after ``feed``: True once the newest call is whole and is one identical call too many."""
        if self._newest_slot != self._open_slot:
            previous, self._open_slot = self._open_slot, self._newest_slot
            if previous is not None and previous != self._counted_slot:
                if not self._arguments_closed(previous):  # interleaved parallel calls: no order to compare
                    self._repeat_watch = RepeatedToolCallWatch()
                else:
                    self._count_call(previous)
        slot = self._open_slot
        # Scan a call's arguments while they stream only when it is the one that would complete the loop.
        if slot is not None and self._repeat_watch.one_short and self._arguments_closed(slot):
            self.looped = self._count_call(slot)
        return self.looped

    def _count_call(self, slot: int) -> bool:
        self._counted_slot = slot
        return self._repeat_watch.feed(self.acc[slot]["function"]["name"], "".join(self._argument_parts[slot]))

    def drop_unfinished_calls(self) -> None:
        """After a cut: forget every call whose arguments were still streaming, so each kept call is whole
        (argument repair would otherwise close the prefix of a call the model never finished)."""
        for slot in [slot for slot in self.acc if not self._arguments_closed(slot)]:
            self.acc.pop(slot)
            self._argument_parts.pop(slot)

    def feed(self, tc_delta) -> Optional[str]:
        """Merge one delta; return the tool name the first time it is complete."""
        raw_idx = getattr(tc_delta, "index", None)
        if raw_idx is None:
            raw_idx = 0
        tc_id = getattr(tc_delta, "id", None)
        delta_id = tc_id or ""
        if isinstance(tc_id, int):  # Poolside sends integer ids
            tc_id = str(tc_id)

        self._active_slot_by_idx.setdefault(raw_idx, raw_idx)
        if (
            delta_id and raw_idx in self._last_id_at_idx and delta_id != self._last_id_at_idx[raw_idx]
            and self._starts_new_call(tc_delta, self._active_slot_by_idx[raw_idx])
        ):
            self._active_slot_by_idx[raw_idx] = max(self.acc, default=-1) + 1
        if delta_id:
            self._last_id_at_idx[raw_idx] = delta_id
        idx = self._active_slot_by_idx[raw_idx]

        entry = self.acc.setdefault(
            idx, {"id": tc_id or "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        parts = self._argument_parts.setdefault(idx, [])
        if tc_id:
            entry["id"] = tc_id
        tc_function = getattr(tc_delta, "function", None)
        if tc_function:
            if getattr(tc_function, "name", None):
                # Assignment, not +=: names arrive complete and some providers (MiniMax via
                # NVIDIA NIM) resend the full name every chunk — += gives "read_fileread_file".
                entry["function"]["name"] = tc_function.name
            if getattr(tc_function, "arguments", None):
                parts.append(tc_function.arguments)
            # Some gateways sign Gemini 3 calls inside ``function``.
            if isinstance(fn_sig := field(tc_function, "thought_signature"), str) and fn_sig:
                entry["thought_signature"] = fn_sig
        extra = getattr(tc_delta, "extra_content", None)
        if extra is None and hasattr(tc_delta, "model_extra"):
            extra = (tc_delta.model_extra if isinstance(tc_delta.model_extra, dict) else {}).get("extra_content")
        if extra is not None:
            from agent.chat_completion_helpers import _dump_if_model
            entry["extra_content"] = _dump_if_model(extra)
        name = entry["function"]["name"]
        if name and idx not in self._notified:
            self._notified.add(idx)
            self._newest_slot = idx
            return name
        return None


def assemble_tool_calls(tool_calls_acc, finish_reason):
    """Materialize accumulated tool calls; flag truncated/unrepairable args."""
    mock_tool_calls = []
    has_truncated_tool_args = False
    for idx in sorted(tool_calls_acc):
        tc = tool_calls_acc[idx]
        arguments = tc["function"]["arguments"]
        if arguments and arguments.strip():
            try:
                json.loads(arguments)
            except json.JSONDecodeError:
                # A dropped stream is never repaired: closing its prefix yields valid
                # JSON that silently lacks every key and digit not yet streamed.
                if finish_reason is None:
                    has_truncated_tool_args = True
                else:
                    # Repair before flagging (GLM via Ollama); unrepairable = cutoff only if cut-shaped (router-rewritten "length"), else per-id validation judges it.
                    repaired = _repair_tool_call_arguments(arguments, tc["function"]["name"] or "?")
                    if repaired != "{}":
                        arguments = repaired
                    elif not arguments.rstrip().endswith(("}", "]")):
                        has_truncated_tool_args = True
            # Parseable JSON does not prove that a dropped stream completed its
            # action. Treat degenerate argument loops as partial calls too.
            # A provider-confirmed call may legitimately write repetitive data.
            if finish_reason is None and is_repetition_dominated(arguments):
                logger.warning(
                    "Tool call '%s' has repetition-dominated arguments without a "
                    "finish_reason; treating as a dropped tool call.", tc["function"]["name"] or "?")
                has_truncated_tool_args = True
        elif finish_reason is None:
            # Name arrived, zero arg bytes, no finish_reason: unflagged this
            # becomes a "stop" turn executing "{}" with no retry.
            has_truncated_tool_args = True
        mock_tool_calls.append(SimpleNamespace(
            id=tc["id"], type=tc["type"], extra_content=tc.get("extra_content"),
            function=SimpleNamespace(name=tc["function"]["name"], arguments=arguments,
                                     args_repaired=arguments != tc["function"]["arguments"],
                                     thought_signature=tc.get("thought_signature"))))
    return mock_tool_calls or None, has_truncated_tool_args
