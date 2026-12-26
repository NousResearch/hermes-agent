"""Streamed tool-call delta assembly for the chat-completions stream (and Relay's accumulator)."""

from dataclasses import dataclass, field as dataclass_field
import json
from typing import Any, Optional

from agent.reasoning_carriers import field


@dataclass
class _Provisional:
    fresh_id: str
    prev_id: str
    moved_indices: list[int] = dataclass_field(default_factory=list)
    prev_sig: Any = None
    prev_extra: Any = None
    moved_sig: Any = None
    moved_extra: Any = None
    orig_continued: bool = False
    orig_scan: Optional[tuple[list[str], bool, bool, int, bool, str]] = None
    orig_viable: bool = True
    moved_scan: Optional[tuple[list[str], bool, bool, int, bool, str]] = None


@dataclass
class _PendingRepeatHeader:
    """Deferred repeated-ID empty/whitespace header on a completed slot, preserving metadata ownership."""

    tc_id: str
    name: str
    from_indexless: bool = False
    prev_sig: Optional[str] = None
    prev_extra: Any = None
    moved_sig: Optional[str] = None
    moved_extra: Any = None


_JSON_WS = " \t\r\n"
_JSON_ESCAPES = ('"', "\\", "/", "b", "f", "n", "r", "t", "u")
_HEX_DIGITS = "0123456789abcdefABCDEF"
_DIGITS = "0123456789"
_VALUE_DELIMS = (",", "}", "]")
_JSON_LITERAL_NEXT: dict[str, tuple[str, str]] = {
    "t": ("r", "tr"),
    "tr": ("u", "tru"),
    "tru": ("e", "V"),
    "f": ("a", "fa"),
    "fa": ("l", "fal"),
    "fal": ("s", "fals"),
    "fals": ("e", "V"),
    "n": ("u", "nu"),
    "nu": ("l", "nul"),
    "nul": ("l", "V"),
}
_JSON_NUMBER_STATES = frozenset(("N-", "N0", "Nd", "N.", "Nf", "Ne", "Nes", "Ned"))
_JSON_COMPLETE_NUMBER_STATES = frozenset(("N0", "Nd", "Nf", "Ned"))


def _is_standalone_json_object(text: str) -> bool:
    stripped = text.lstrip(_JSON_WS)
    if not stripped.startswith("{"):
        return False
    try:
        return isinstance(json.loads(stripped), dict)
    except ValueError:
        return False


def _step_json_string(ch: str, escaped: bool, u_rem: int) -> tuple[bool, bool, bool, int]:
    """Advance JSON string state by one character; returns ``(valid, in_string, escaped, u_rem)``."""
    if u_rem:
        return (ch in _HEX_DIGITS), True, False, (u_rem - 1 if ch in _HEX_DIGITS else 0)
    if escaped:
        return (ch in _JSON_ESCAPES), True, False, (4 if ch == "u" else 0)
    if ch == "\\":
        return True, True, True, 0
    if ch == '"':
        return True, False, False, 0
    return (ord(ch) >= 0x20), True, False, 0


def _step_number_token(ch: str, last_sig: str) -> Optional[str]:
    """Advance an RFC 8259 number state on ``ch``, returning the next state or None if invalid."""
    if last_sig == "N-":
        return "N0" if ch == "0" else ("Nd" if ch in _DIGITS else None)
    if last_sig == "N0":
        return "N." if ch == "." else ("Ne" if ch in ("e", "E") else None)
    if last_sig == "Nd":
        return "Nd" if ch in _DIGITS else ("N." if ch == "." else ("Ne" if ch in ("e", "E") else None))
    if last_sig == "N.":
        return "Nf" if ch in _DIGITS else None
    if last_sig == "Nf":
        return "Nf" if ch in _DIGITS else ("Ne" if ch in ("e", "E") else None)
    if last_sig == "Ne":
        return "Nes" if ch in ("+", "-") else ("Ned" if ch in _DIGITS else None)
    if last_sig in ("Nes", "Ned"):
        return "Ned" if ch in _DIGITS else None
    return None


def _json_token_allowed(ch: str, last_sig: str, stack: list[str], started: bool) -> bool:
    """Whether non-whitespace JSON token ``ch`` outside a string can legally follow ``last_sig``."""
    if started and not stack:
        return False
    if last_sig == "K":
        return ch == ":"
    if ch == ":":
        return False
    if last_sig in ('"', "V", "}", "]") and ch not in _VALUE_DELIMS:
        return False
    if last_sig == "{" and ch not in ('"', "}"):
        return False
    if last_sig in (":", ",") and ch in (",", "}", "]", ":"):
        return False
    if last_sig == "[" and ch in (",", "}", ":"):
        return False
    if last_sig == "," and stack and stack[-1] == "{" and ch != '"':
        return False
    if ch in ("{", "[") and started:
        return last_sig in (":", "[") or (last_sig == "," and bool(stack) and stack[-1] == "[")
    return True


def _step_json_token(
    ch: str, last_sig: str, stack: list[str], started: bool, *, validate: bool,
) -> tuple[bool, bool, bool, str]:
    """Advance one non-whitespace JSON token outside a string (shared by committed & speculative scans)."""
    if last_sig in _JSON_LITERAL_NEXT:
        exp_ch, next_state = _JSON_LITERAL_NEXT[last_sig]
        if ch == exp_ch:
            return True, False, started, next_state
        if validate:
            return False, False, started, last_sig
    if last_sig in _JSON_NUMBER_STATES:
        if (next_num := _step_number_token(ch, last_sig)) is not None:
            return True, False, started, next_num
        if ch not in _VALUE_DELIMS:
            if validate:
                return False, False, started, last_sig
        elif validate and last_sig not in _JSON_COMPLETE_NUMBER_STATES:
            return False, False, started, last_sig
    if validate and not _json_token_allowed(ch, last_sig, stack, started):
        return False, False, started, last_sig
    if ch in ("{", "["):
        stack.append(ch)
        return True, False, True, ch
    if ch == '"':
        next_sig = "K" if (stack and stack[-1] == "{" and last_sig in ("{", ",")) else '"'
        return True, True, started, next_sig
    if ch in ("}", "]"):
        expected = "{" if ch == "}" else "["
        if validate and (not stack or stack[-1] != expected):
            return False, False, started, last_sig
        if stack:
            stack.pop()
        return True, False, started, ch
    if ch == "-":
        return True, False, started, "N-"
    if ch == "0":
        return True, False, started, "N0"
    if ch in _DIGITS:
        return True, False, started, "Nd"
    if ch in ("t", "f", "n", ",", ":"):
        return True, False, started, ch
    return (not validate), False, started, ch


def _step_json_ws(last_sig: str, *, validate: bool) -> tuple[bool, str]:
    """Handle RFC 8259 whitespace outside a string: terminate completed numbers, reject mid-token splits."""
    if last_sig in _JSON_COMPLETE_NUMBER_STATES:
        return True, "V"
    if validate and (last_sig in _JSON_LITERAL_NEXT or last_sig in _JSON_NUMBER_STATES):
        return False, last_sig
    return True, last_sig


def _scan_json_state(
    text: str,
    containers: list[str],
    in_string: bool = False,
    escaped: bool = False,
    u_rem: int = 0,
    started: bool = False,
    last_sig: str = "",
) -> tuple[bool, bool, int, bool, str]:
    """Scan ``text`` for structural JSON container/string state (mutates ``containers`` in O(1)/char)."""
    for ch in text:
        if in_string:
            _, in_string, escaped, u_rem = _step_json_string(ch, escaped, u_rem)
            if not in_string:
                last_sig = "K" if last_sig == "K" else '"'
            continue
        if ch in _JSON_WS:
            _, last_sig = _step_json_ws(last_sig, validate=False)
            continue
        _, in_string, started, last_sig = _step_json_token(ch, last_sig, containers, started, validate=False)
    return in_string, escaped, u_rem, started, last_sig


class _ToolCallAccumulator:
    """Assemble streamed tool-call deltas into complete ``tool_calls`` entries
    (``acc``: slot index -> entry dict). Ollama-compatible endpoints reuse index 0
    for every call in a parallel batch, distinguishing them only by id, so a new
    id at an already-seen raw index is redirected to a fresh slot."""

    def __init__(self):
        self.acc: dict = {}
        self._notified: set = set()
        self._active_slot_by_idx: dict = {}  # raw_index -> current slot in acc
        self._raw_idx_by_slot: dict[int, Any] = {}  # slot -> raw_index that created it
        self._slots_by_id: dict[str, set[int]] = {}  # non-empty id -> slots carrying it
        # Provisional fresh-ID object attachment on a lone nonzero slot so a later
        # contradicting name or slot fragment can unwind only its fragments back to slot 0.
        self._provisional: dict[int, _Provisional] = {}
        self._pending_repeat_header: dict[int, _PendingRepeatHeader] = {}
        self._repeat_slots_by_id: dict[str, list[int]] = {}
        # Argument deltas are collected per slot and joined once in ``materialize`` —
        # ``+=`` per chunk rebuilds the whole string every delta (quadratic on big args).
        self._argument_parts: dict[int, list[str]] = {}
        self._part_seqs: dict[int, list[int]] = {}
        self._seq: int = 0
        # slot -> (parts scanned, containers, in_string, escaped, u_rem, started, last_sig); see ``_scan_arguments``.
        self._arg_scan: dict[int, tuple[int, list[str], bool, bool, int, bool, str]] = {}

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

    def _scan_arguments(self, slot: int) -> tuple[list[str], bool, bool, int, bool, str]:
        """Incrementally scan argument fragments for structural balance (linear per call)."""
        parts = self._argument_parts.get(slot, [])
        state = self._arg_scan.get(slot)
        if state is None:
            done, containers, in_string, escaped, u_rem, started, last_sig = 0, [], False, False, 0, False, ""
        else:
            done, containers, in_string, escaped, u_rem, started, last_sig = state
        if done < len(parts):
            in_string, escaped, u_rem, started, last_sig = _scan_json_state(
                "".join(parts[done:]), containers, in_string, escaped, u_rem, started, last_sig,
            )
            self._arg_scan[slot] = (len(parts), containers, in_string, escaped, u_rem, started, last_sig)
        return containers, in_string, escaped, u_rem, started, last_sig

    def _arguments_closed(self, slot: int) -> bool:
        """Structural completion (brackets balanced outside strings), not strict JSON validity."""
        containers, in_string, _, _, started, _ = self._scan_arguments(slot)
        return started and not containers and not in_string

    def _arguments_open(self, slot: int) -> bool:
        """Whether argument JSON has started on ``slot`` and is still structurally open."""
        containers, in_string, _, _, started, _ = self._scan_arguments(slot)
        return started and (bool(containers) or in_string)

    @staticmethod
    def _can_continue_from_state(
        containers: list[str], in_string: bool, escaped: bool, u_rem: int, started: bool, last_sig: str,
        delta_args: str,
    ) -> bool:
        if not in_string and not delta_args.strip(_JSON_WS):
            return _step_json_ws(last_sig, validate=True)[0]
        if started and not containers and not in_string:
            return False
        stack = list(containers)
        for ch in delta_args:
            if in_string:
                valid, in_string, escaped, u_rem = _step_json_string(ch, escaped, u_rem)
                if not valid:
                    return False
                if not in_string:
                    last_sig = "K" if last_sig == "K" else '"'
                continue
            if ch in _JSON_WS:
                valid, last_sig = _step_json_ws(last_sig, validate=True)
                if not valid:
                    return False
                continue
            valid, in_string, started, last_sig = _step_json_token(ch, last_sig, stack, started, validate=True)
            if not valid:
                return False
        return True

    def _can_continue_arguments(self, slot: int, delta_args: str) -> bool:
        """Whether ``delta_args`` is structurally compatible with ``slot``'s accumulated JSON prefix."""
        return self._can_continue_from_state(*self._scan_arguments(slot), delta_args)

    def _continues_slot(self, tc_delta, slot: int, *, allow_completed_ws: bool = False) -> bool:
        """Whether ``tc_delta`` continues an existing slot rather than opening a new call."""
        tc_fn = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_fn, "name", None)
        delta_args = getattr(tc_fn, "arguments", None)
        if delta_args and not self._can_continue_arguments(slot, delta_args):
            return False
        if (
            allow_completed_ws
            and not (delta_args or "").strip(_JSON_WS)
            and delta_name == self.acc[slot]["function"]["name"]
            and self._arguments_closed(slot)
        ):
            return True
        return not self.acc[slot]["function"]["name"] or not self._starts_new_call(tc_delta, slot)

    def _indexless_slot(self, tc_delta, tc_id: Optional[str]) -> Optional[int]:
        """Resolve an indexless delta by active repeat-call ownership or unique ID first, then lone active nonzero stream."""
        if tc_id and (open_reps := self._open_repeat_slots(tc_id)):
            compat = [s for s in open_reps if self._continues_slot(tc_delta, s)]
            return compat[0] if len(compat) == 1 else None
        if not tc_id and self._repeat_slots_by_id:
            compat_repeats = [r_slot for r_slot in self._open_repeat_slots() if self._continues_slot(tc_delta, r_slot)]
            active0 = self._active_slot_by_idx.get(0)
            active0_continues = (
                active0 is not None
                and not self._arguments_closed(active0)
                and self._continues_slot(tc_delta, active0)
            )
            if len(compat_repeats) == 1 and not active0_continues:
                return compat_repeats[0]
        if tc_id and (matches := self._slots_by_id.get(tc_id)):
            # A duplicate or rejected historical ID match must never fall through
            # to lone-nonzero inference against an unrelated open slot.
            if len(matches) != 1:
                return None
            slot = next(iter(matches))
            return slot if self._continues_slot(tc_delta, slot, allow_completed_ws=True) else None
        if tc_id and self._provisional:
            for p_slot, prov in self._provisional.items():
                if tc_id in (prov.prev_id, prov.fresh_id) and self._continues_slot(tc_delta, p_slot):
                    return p_slot
        if len(self._active_slot_by_idx) != 1:
            return None
        only_index, slot = next(iter(self._active_slot_by_idx.items()))
        if only_index == 0:
            return None
        tc_fn = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_fn, "name", None)
        delta_args = getattr(tc_fn, "arguments", None)
        # Once a lone nonzero slot already has a name, an indexless delta without a matching
        # unique ID may only continue while that slot's arguments are structurally open —
        # never before arguments start or after they close.
        if self.acc[slot]["function"]["name"] and not self._arguments_open(slot):
            return None
        _, in_string, _, _, _, _ = self._scan_arguments(slot)
        stripped = (delta_args or "").lstrip(_JSON_WS)
        # Inside an open string, a bare '{' prefix (without escaped JSON quotes) or pure
        # whitespace is indistinguishable from a new call's JSON object and stays on slot 0.
        # Likewise, an ID-less empty/whitespace header carrying a tool name against an
        # already-named slot opens a new call instead of being swallowed into the existing slot.
        if (delta_name and self.acc[slot]["function"]["name"] and not stripped) or (
            in_string and delta_args and (
                not stripped or (stripped.startswith("{") and '\\"' not in stripped)
            )
        ):
            return None
        if tc_id:
            # Every truthy tc_id here is unseen: it may continue the lone nonzero slot
            # only as a non-whitespace, structurally compatible unnamed argument fragment
            # (LM Studio / Kimi rotating IDs) while that slot's arguments are open.
            if (
                delta_name
                or not delta_args
                or not stripped
                or not self._arguments_open(slot)
                or not self._can_continue_arguments(slot, delta_args)
            ):
                return None
            return slot
        # An ID-less delta may supply a late first name or continue structurally compatible open arguments.
        return slot if self._continues_slot(tc_delta, slot) else None

    def _slot_for_raw_idx(self, raw_idx: int) -> int:
        """Return the active slot for *raw_idx*, allocating a fresh slot if *raw_idx* collides with a synthetic slot."""
        if raw_idx in self._active_slot_by_idx:
            return self._active_slot_by_idx[raw_idx]
        slot = raw_idx if raw_idx not in self.acc else max(self.acc, default=-1) + 1
        self._active_slot_by_idx[raw_idx] = slot
        self._raw_idx_by_slot[slot] = raw_idx
        return slot

    def _add_repeat_slot(self, tc_id: str, slot: int) -> None:
        slots = self._repeat_slots_by_id.setdefault(tc_id, [])
        if slot not in slots:
            slots.append(slot)

    def _open_repeat_slots(self, tc_id: Optional[str] = None) -> list[int]:
        if tc_id is not None:
            raw = self._repeat_slots_by_id.get(tc_id)
            if not raw:
                return []
            alive = [s for s in raw if s in self.acc and not self._arguments_closed(s)]
            if alive:
                self._repeat_slots_by_id[tc_id] = alive
            else:
                self._repeat_slots_by_id.pop(tc_id, None)
            return alive
        return [s for tid in list(self._repeat_slots_by_id) for s in self._open_repeat_slots(tid)]

    def _allocate_repeat_slot(
        self, raw_idx: Any, tc_id: str, active_slot: Optional[int], pending_slot: Optional[int] = None,
    ) -> int:
        """Allocate a new slot for a repeated-ID call without stealing an unfinished call's raw-index slot."""
        new_slot = max(self.acc) + 1
        if active_slot is None or pending_slot == active_slot or self._arguments_closed(active_slot):
            self._active_slot_by_idx[raw_idx] = new_slot
        self._raw_idx_by_slot[new_slot] = raw_idx
        self._add_repeat_slot(tc_id, new_slot)
        return new_slot

    def _resolve_pending_repeat_header(
        self, tc_delta, tc_id: Optional[str], raw_idx: Any, is_indexless: bool,
    ) -> Optional[int]:
        """Materialize a deferred repeated-ID header into a new slot when substantive args arrive."""
        if not self._pending_repeat_header:
            return None
        active_slot = self._active_slot_by_idx.get(raw_idx)
        pending_slot: Optional[int] = None
        if active_slot is not None and active_slot in self._pending_repeat_header and tc_id in (None, self._pending_repeat_header[active_slot].tc_id):
            pending_slot = active_slot
        elif tc_id is not None:
            for p_slot, p_hdr in self._pending_repeat_header.items():
                if p_hdr.tc_id == tc_id and (
                    is_indexless
                    or (raw_idx == 0 and p_hdr.from_indexless)
                    or self._raw_idx_by_slot.get(p_slot) == raw_idx
                ):
                    pending_slot = p_slot
                    break
        else:
            candidates = [
                p_slot for p_slot, p_hdr in self._pending_repeat_header.items()
                if is_indexless
                or (raw_idx == 0 and p_hdr.from_indexless)
                or self._raw_idx_by_slot.get(p_slot) == raw_idx
            ]
            active_open = active_slot is not None and not self._arguments_closed(active_slot)
            repeat_continues = any(
                (is_indexless or self._raw_idx_by_slot.get(r) == raw_idx)
                and self._scan_arguments(r)[4]
                and self._continues_slot(tc_delta, r)
                for r in self._open_repeat_slots()
            )
            if (
                len(candidates) == 1
                and not repeat_continues
                and (not active_open or not self._continues_slot(tc_delta, active_slot))
            ):
                pending_slot = candidates[0]
        if (
            pending_slot is None
            or not self._arguments_closed(pending_slot)
            or self._continues_slot(tc_delta, pending_slot, allow_completed_ws=True)
        ):
            return None
        hdr = self._pending_repeat_header.pop(pending_slot)
        orig_entry = self.acc[pending_slot]
        if hdr.moved_sig is not None:
            if hdr.prev_sig is not None:
                orig_entry["thought_signature"] = hdr.prev_sig
            else:
                orig_entry.pop("thought_signature", None)
        if hdr.moved_extra is not None:
            orig_entry["extra_content"] = hdr.prev_extra
        new_slot = self._allocate_repeat_slot(raw_idx, hdr.tc_id, active_slot, pending_slot=pending_slot)
        new_entry: dict[str, Any] = {
            "id": "",
            "type": "function",
            "function": {"name": hdr.name, "arguments": ""},
            "extra_content": hdr.moved_extra,
        }
        if hdr.moved_sig is not None:
            new_entry["thought_signature"] = hdr.moved_sig
        self.acc[new_slot] = new_entry
        self._rebind_id(new_slot, hdr.tc_id)
        return new_slot

    def _continue_repeat_slot(
        self, tc_delta, tc_id: Optional[str], raw_idx: Any, is_indexless: bool,
    ) -> Optional[int]:
        """Continue an open repeat slot for ``tc_id`` on compatible raw indices."""
        if not self._repeat_slots_by_id:
            return None
        if not tc_id:
            if is_indexless:
                return None
            active = self._slot_for_raw_idx(raw_idx)
            if active in self.acc and not self._continues_slot(tc_delta, active):
                matches = [
                    r for r in self._open_repeat_slots()
                    if r != active and self._raw_idx_by_slot.get(r) == raw_idx and self._continues_slot(tc_delta, r)
                ]
                if len(matches) == 1:
                    return matches[0]
            return None
        open_reps = self._open_repeat_slots(tc_id)
        if not open_reps:
            return None
        direct = [
            s for s in open_reps
            if (is_indexless or self._raw_idx_by_slot.get(s) == raw_idx) and self._continues_slot(tc_delta, s)
        ]
        if direct:
            return direct[0] if len(direct) == 1 else None
        # Cross-index bridge applies only to nameless substantive argument continuations of a started repeat.
        tc_fn = getattr(tc_delta, "function", None)
        d_name = getattr(tc_fn, "name", None)
        d_args = getattr(tc_fn, "arguments", None)
        if not d_name and d_args and d_args.strip(_JSON_WS):
            orig_indices = {self._raw_idx_by_slot.get(s) for s in self._slots_by_id.get(tc_id, ())}
            bridged = [
                s for s in open_reps
                if self._scan_arguments(s)[4]
                and (
                    (raw_idx == 0 and raw_idx not in self._active_slot_by_idx)
                    or (self._raw_idx_by_slot.get(s) == 0 and raw_idx in orig_indices)
                )
                and self._continues_slot(tc_delta, s)
            ]
            if len(bridged) == 1:
                return bridged[0]
        return None

    def _slot_for_delta(self, tc_delta, tc_id: Optional[str]) -> int:
        raw_idx = getattr(tc_delta, "index", None)
        is_indexless = raw_idx is None
        if is_indexless:
            inferred = self._indexless_slot(tc_delta, tc_id)
            if inferred is not None:
                return inferred
            raw_idx = 0
        elif tc_id:
            active_at_idx = self._active_slot_by_idx.get(raw_idx)
            if (
                active_at_idx is not None
                and active_at_idx in self.acc
                and self.acc[active_at_idx]["id"] == tc_id
                and not self._arguments_closed(active_at_idx)
                and self._continues_slot(tc_delta, active_at_idx)
            ):
                return active_at_idx

        if (resolved := self._resolve_pending_repeat_header(tc_delta, tc_id, raw_idx, is_indexless)) is not None:
            return resolved

        if (continued := self._continue_repeat_slot(tc_delta, tc_id, raw_idx, is_indexless)) is not None:
            return continued

        slot = self._slot_for_raw_idx(raw_idx)
        slot_occupied = slot in self.acc
        previous_id = self.acc[slot]["id"] if slot_occupied else ""
        prior_all_closed = bool(
            tc_id
            and tc_id in self._slots_by_id
            and all(
                self._arguments_closed(s)
                for s in self._slots_by_id[tc_id]
                if is_indexless or self._raw_idx_by_slot.get(s) == raw_idx
            )
        )
        if not slot_occupied and prior_all_closed and tc_id:
            self._add_repeat_slot(tc_id, slot)
        if tc_id and slot_occupied and tc_id != previous_id:
            matches = self._slots_by_id.get(tc_id)
            if previous_id and matches and len(matches) == 1:
                match_slot = next(iter(matches))
                tc_fn = getattr(tc_delta, "function", None)
                d_name = getattr(tc_fn, "name", None)
                d_args = getattr(tc_fn, "arguments", None)
                if (
                    match_slot != slot
                    and self._raw_idx_by_slot.get(match_slot) == raw_idx
                    and self._continues_slot(tc_delta, match_slot)
                    and not (d_name and d_args and _is_standalone_json_object(d_args))
                ):
                    return match_slot
            tc_fn_chk = getattr(tc_delta, "function", None)
            d_name_chk = getattr(tc_fn_chk, "name", None)
            d_args_chk = getattr(tc_fn_chk, "arguments", None)
            if prior_all_closed and (bool(previous_id) or self._scan_arguments(slot)[4]):
                if d_args_chk and d_args_chk.lstrip(_JSON_WS).startswith("{"):
                    return self._allocate_repeat_slot(raw_idx, tc_id, slot)
                if not (d_args_chk and d_args_chk.strip(_JSON_WS)):
                    orig_slot = max(self._slots_by_id[tc_id])
                    orig_name = self.acc[orig_slot]["function"]["name"]
                    same_index_defer = is_indexless or self._raw_idx_by_slot.get(orig_slot) == raw_idx
                    if not d_name_chk or (orig_name and d_name_chk != orig_name) or not same_index_defer:
                        return self._allocate_repeat_slot(raw_idx, tc_id, slot)
                    return orig_slot
            if previous_id and self._starts_new_call(tc_delta, slot):
                if tc_id in self._slots_by_id:
                    return self._allocate_repeat_slot(raw_idx, tc_id, slot)
                slot = max(self.acc) + 1
                self._active_slot_by_idx[raw_idx] = slot
                self._raw_idx_by_slot[slot] = raw_idx
        elif (
            tc_id
            and previous_id
            and tc_id == previous_id
            and self._arguments_closed(slot)
            and not self._continues_slot(tc_delta, slot, allow_completed_ws=True)
        ):
            d_args_same = getattr(getattr(tc_delta, "function", None), "arguments", None)
            if self._starts_new_call(tc_delta, slot) or (d_args_same and d_args_same.lstrip(_JSON_WS).startswith("{")):
                self._pending_repeat_header.pop(slot, None)
                return self._allocate_repeat_slot(raw_idx, tc_id, slot, pending_slot=slot)
        return slot

    def _rebind_id(self, slot: int, new_id: str) -> None:
        entry = self.acc[slot]
        old_id = entry["id"]
        if new_id == old_id:
            return
        if old_id:
            old_slots = self._slots_by_id[old_id]
            old_slots.discard(slot)
            if not old_slots:
                del self._slots_by_id[old_id]
        entry["id"] = new_id
        if new_id:
            self._slots_by_id.setdefault(new_id, set()).add(slot)

    def _unwind_provisional(self, slot: int, target_raw_idx: int = 0) -> None:
        """Move a contradicted provisional fresh-ID object off ``slot`` onto ``target_raw_idx``."""
        prov = self._provisional.pop(slot)
        moved_set = set(prov.moved_indices)
        parts = self._argument_parts[slot]
        seqs = self._part_seqs[slot]
        moved_pairs = [(seqs[i], parts[i]) for i in range(len(parts)) if i in moved_set]
        kept_pairs = [(seqs[i], parts[i]) for i in range(len(parts)) if i not in moved_set]
        self._argument_parts[slot] = [p for _, p in kept_pairs]
        self._part_seqs[slot] = [s for s, _ in kept_pairs]
        self._arg_scan.pop(slot, None)
        self._rebind_id(slot, prov.prev_id)
        if prov.prev_sig is None:
            self.acc[slot].pop("thought_signature", None)
        else:
            self.acc[slot]["thought_signature"] = prov.prev_sig
        self.acc[slot]["extra_content"] = prov.prev_extra
        dest = self._slot_for_raw_idx(target_raw_idx)
        if dest == slot or (dest in self.acc and self.acc[dest]["id"] and self.acc[dest]["id"] != prov.fresh_id):
            dest = max(self.acc, default=-1) + 1
            self._active_slot_by_idx[target_raw_idx] = dest
            self._raw_idx_by_slot[dest] = target_raw_idx
        dest_entry = self.acc.setdefault(
            dest, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        self._rebind_id(dest, prov.fresh_id)
        dest_parts = self._argument_parts.setdefault(dest, [])
        dest_seqs = self._part_seqs.setdefault(dest, [])
        merged = sorted(list(zip(dest_seqs, dest_parts)) + moved_pairs, key=lambda item: item[0])
        self._part_seqs[dest] = [s for s, _ in merged]
        self._argument_parts[dest] = [p for _, p in merged]
        if prov.moved_sig is not None:
            dest_entry["thought_signature"] = prov.moved_sig
        if prov.moved_extra is not None:
            dest_entry["extra_content"] = prov.moved_extra
        self._arg_scan.pop(dest, None)

    def _maybe_unwind_provisional(
        self, raw_idx: Any, tc_id: Optional[str], delta_name: Optional[str], delta_args: Optional[str],
    ) -> None:
        if not self._provisional:
            return
        if tc_id:
            for p_slot, prov in list(self._provisional.items()):
                if tc_id == prov.fresh_id:
                    other_idx = raw_idx is not None and self._active_slot_by_idx.get(raw_idx) != p_slot
                    diff_name = bool(delta_name and delta_name != self.acc[p_slot]["function"]["name"])
                    sep_ok = bool(
                        delta_args
                        and delta_args.strip(_JSON_WS)
                        and (
                            prov.moved_scan is None
                            or self._can_continue_from_state(*prov.moved_scan, delta_args)
                        )
                    )
                    orig_closed = bool(
                        prov.orig_viable
                        and prov.orig_scan is not None
                        and prov.orig_scan[4]
                        and not prov.orig_scan[0]
                        and not prov.orig_scan[1]
                    )
                    if other_idx or diff_name or (orig_closed and prov.orig_continued and raw_idx is None and sep_ok):
                        self._unwind_provisional(p_slot, target_raw_idx=raw_idx if raw_idx is not None else 0)
                        return
                if raw_idx is None and tc_id == prov.prev_id and delta_args and delta_args.strip(_JSON_WS):
                    if not self._can_continue_arguments(p_slot, delta_args):
                        self._unwind_provisional(p_slot)
                        return
        if raw_idx is not None:
            p_slot = self._active_slot_by_idx.get(raw_idx)
            if (
                p_slot is not None
                and p_slot in self._provisional
                and delta_args
                and not self._can_continue_arguments(p_slot, delta_args)
            ):
                self._unwind_provisional(p_slot)

    def _track_provisional(
        self,
        idx: int,
        is_provisional: bool,
        tc_id: Optional[str],
        prev_id: str,
        part_start: int,
        part_end: int,
        prev_sig: Any,
        prev_extra: Any,
        moved_sig: Any,
        moved_extra: Any,
        delta_args: Optional[str],
        pre_scan: Optional[tuple[list[str], bool, bool, int, bool, str]] = None,
    ) -> None:
        if is_provisional and tc_id is not None:
            if not self._arguments_closed(idx):
                mc: list[str] = []
                m_in_s, m_esc, m_u_r, m_st, m_ls = _scan_json_state(delta_args or "", mc, False, False, 0, False, "")
                self._provisional[idx] = _Provisional(
                    fresh_id=tc_id,
                    prev_id=prev_id,
                    moved_indices=list(range(part_start, part_end)),
                    prev_sig=prev_sig,
                    prev_extra=prev_extra,
                    moved_sig=moved_sig,
                    moved_extra=moved_extra,
                    orig_scan=pre_scan,
                    moved_scan=(mc, m_in_s, m_esc, m_u_r, m_st, m_ls),
                )
        elif idx in self._provisional:
            prov = self._provisional[idx]
            if tc_id == prov.fresh_id:
                prov.moved_indices.extend(range(part_start, part_end))
                if delta_args and prov.moved_scan is not None:
                    mc, m_in_s, m_esc, m_u_r, m_st, m_ls = prov.moved_scan
                    m_in_s, m_esc, m_u_r, m_st, m_ls = _scan_json_state(delta_args, mc, m_in_s, m_esc, m_u_r, m_st, m_ls)
                    prov.moved_scan = (mc, m_in_s, m_esc, m_u_r, m_st, m_ls)
                if moved_sig is not None:
                    prov.moved_sig = moved_sig
                if moved_extra is not None:
                    prov.moved_extra = moved_extra
            else:
                if moved_sig is not None:
                    prov.prev_sig = moved_sig
                if moved_extra is not None:
                    prov.prev_extra = moved_extra
                if delta_args and prov.orig_viable and prov.orig_scan is not None:
                    if self._can_continue_from_state(*prov.orig_scan, delta_args):
                        c, in_s, esc, u_r, st, l_sig = prov.orig_scan
                        in_s, esc, u_r, st, l_sig = _scan_json_state(delta_args, c, in_s, esc, u_r, st, l_sig)
                        prov.orig_scan = (c, in_s, esc, u_r, st, l_sig)
                        if tc_id and tc_id == prov.prev_id and delta_args.strip(_JSON_WS):
                            prov.orig_continued = True
                    else:
                        prov.orig_viable = False
                        prov.orig_continued = False
            if self._arguments_closed(idx):
                orig_closed = bool(
                    prov.orig_viable
                    and prov.orig_scan is not None
                    and prov.orig_scan[4]
                    and not prov.orig_scan[0]
                    and not prov.orig_scan[1]
                )
                moved_closed = bool(
                    prov.moved_scan is not None
                    and prov.moved_scan[4]
                    and not prov.moved_scan[0]
                    and not prov.moved_scan[1]
                )
                if not (orig_closed and moved_closed):
                    self._provisional.pop(idx, None)

    def feed(self, tc_delta) -> Optional[str]:
        """Merge one delta; return the tool name the first time it is complete."""
        tc_id = getattr(tc_delta, "id", None)
        if isinstance(tc_id, int):  # Poolside sends integer ids
            tc_id = str(tc_id)
        tc_id = tc_id or None
        raw_idx = getattr(tc_delta, "index", None)
        tc_function = getattr(tc_delta, "function", None)
        delta_name = getattr(tc_function, "name", None)
        delta_args = getattr(tc_function, "arguments", None)

        self._maybe_unwind_provisional(raw_idx, tc_id, delta_name, delta_args)

        fresh_unseen = raw_idx is None and bool(tc_id) and tc_id not in self._slots_by_id
        idx = self._slot_for_delta(tc_delta, tc_id)

        entry = self.acc.setdefault(
            idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}, "extra_content": None},
        )
        parts = self._argument_parts.setdefault(idx, [])
        is_provisional = (
            fresh_unseen
            and idx not in self._provisional
            and idx != self._active_slot_by_idx.get(0)
            and idx in self._active_slot_by_idx.values()
            and not delta_name
            and bool(delta_args)
            and (delta_args or "").lstrip(_JSON_WS).startswith("{")
        )
        prev_id = entry["id"]
        prev_sig = entry.get("thought_signature")
        prev_extra = entry.get("extra_content")
        part_start = len(parts)
        pre_scan: Optional[tuple[list[str], bool, bool, int, bool, str]] = None
        if is_provisional:
            c, in_s, esc, u_r, st, l_sig = self._scan_arguments(idx)
            pre_scan = (list(c), in_s, esc, u_r, st, l_sig)
        if tc_id:
            self._rebind_id(idx, tc_id)
        moved_sig = None
        if tc_function:
            if delta_name:
                # Assignment, not +=: names arrive complete and some providers (MiniMax via
                # NVIDIA NIM) resend the full name every chunk — += gives "read_fileread_file".
                entry["function"]["name"] = delta_name
            if delta_args:
                self._seq += 1
                parts.append(delta_args)
                self._part_seqs.setdefault(idx, []).append(self._seq)
            # Some gateways sign Gemini 3 calls inside ``function``.
            if isinstance(fn_sig := field(tc_function, "thought_signature"), str) and fn_sig:
                entry["thought_signature"] = fn_sig
                moved_sig = fn_sig
        extra = getattr(tc_delta, "extra_content", None)
        if extra is None and hasattr(tc_delta, "model_extra"):
            extra = (tc_delta.model_extra if isinstance(tc_delta.model_extra, dict) else {}).get("extra_content")
        moved_extra = None
        if extra is not None:
            from agent.chat_completion_helpers import _dump_if_model
            moved_extra = _dump_if_model(extra)
            entry["extra_content"] = moved_extra
        self._track_provisional(
            idx, is_provisional, tc_id, prev_id, part_start, len(parts),
            prev_sig, prev_extra, moved_sig, moved_extra, delta_args, pre_scan,
        )
        if (
            tc_id
            and delta_name
            and not (delta_args and delta_args.strip(_JSON_WS))
            and self._arguments_closed(idx)
            and entry["id"] == tc_id
        ):
            existing_hdr = self._pending_repeat_header.get(idx)
            from_indexless = raw_idx is None
            if existing_hdr is not None and existing_hdr.tc_id == tc_id:
                existing_hdr.name = delta_name
                if from_indexless:
                    existing_hdr.from_indexless = True
                if moved_sig is not None:
                    existing_hdr.moved_sig = moved_sig
                if moved_extra is not None:
                    existing_hdr.moved_extra = moved_extra
            else:
                self._pending_repeat_header[idx] = _PendingRepeatHeader(
                    tc_id=tc_id,
                    name=delta_name,
                    from_indexless=from_indexless,
                    prev_sig=prev_sig,
                    prev_extra=prev_extra,
                    moved_sig=moved_sig,
                    moved_extra=moved_extra,
                )
        elif delta_args and delta_args.strip(_JSON_WS):
            self._pending_repeat_header.pop(idx, None)
        name = entry["function"]["name"]
        if name and idx not in self._notified:
            self._notified.add(idx)
            return name
        return None
