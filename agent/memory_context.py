"""Memory-context fencing: how recalled memory is wrapped for the model and kept out of output.

``build_memory_context_block`` fences prefetched recall for the prompt (``drop_visible_recall`` first
leaves out lines an earlier turn's block still shows); ``sanitize_context`` and
``StreamingContextScrubber`` strip those fences (and anything a provider pre-wrapped) from text that
leaves the agent. Pure text formatting: no provider calls, no profile state.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Callable, Optional
from session_rules.turns import message_uid_or_none, sanitize_context, stamp_message_uid
from session_rules.voice_transcripts import VOICE_TRANSCRIPT_METADATA_KEY
from agent.message_metadata import RECALL_SPANS
from agent.quoted_memory_block import QUOTED_NOTE_LEAD, relabel_imitated_memory_block

logger = logging.getLogger(__name__)


def provider_visible_messages(messages: Any) -> Any:
    """Copies of transcript rows without display-only text that must stay on the host."""
    from agent.message_metadata import without_withheld_prompts

    rows = without_withheld_prompts(messages)
    if not isinstance(rows, list):
        return rows
    return [
        {
            **row,
            "display_metadata": {
                key: value
                for key, value in row["display_metadata"].items()
                if key not in {"display_text", "plugin_card", VOICE_TRANSCRIPT_METADATA_KEY, _RECALL_BOUNDARY, RECALL_ORIGIN}
            },
        }
        if (
            isinstance(row, dict)
            and isinstance(row.get("display_metadata"), dict)
        )
        else row
        for row in rows
    ]


def fence_recalled_context(text: str) -> str:
    """Drop recalled-context spans from a completed reply with the streaming grammar.

    Unlike ``sanitize_context`` this keeps inline prose mentioning the tag (only block-shaped
    spans are dropped), so it is safe on model output; an unterminated span drops its tail.
    Unchanged text is returned as-is, changed text is stripped of the gap the span left.
    """
    if not isinstance(text, str) or not text:
        return text
    scrubber = StreamingContextScrubber()
    fenced = scrubber.feed(text) + scrubber.flush()
    return text if fenced == text else fenced.strip()


class StreamingContextScrubber:
    """Stateful scrubber for streaming text whose memory-context spans may straddle deltas.

    ``sanitize_context`` needs both tags in one string, so a split span would leak to the UI;
    this holds back partial-tag tails between ``feed()`` calls and drops span interiors.
    One scrubber (or ``reset()``) per top-level response; call ``flush()`` at end of stream.
    """

    _OPEN_TAG = "<memory-context>"
    _CLOSE_TAG = "</memory-context>"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._in_span: bool = False
        self._buf: str = ""
        self._at_block_boundary: bool = True

    def feed(self, text: str) -> str:
        """Return the visible portion of ``text``; a possible partial tag tail is held for the next call."""
        if not text:
            return ""
        buf = self._buf + text
        self._buf = ""
        out: list[str] = []
        while buf:
            if self._in_span:
                tag = self._CLOSE_TAG
                idx = buf.lower().find(tag)
                held = self._max_partial_suffix(buf, tag)  # potential partial close tag
            else:
                tag = self._OPEN_TAG
                idx = self._find_boundary_open_tag(buf)
                # A complete boundary tag at the buffer end is held until the next char confirms it.
                n = len(tag)
                pending = n if buf.lower().endswith(tag) and self._ends_at_block_boundary(buf[:-n]) else 0
                held = pending or self._max_partial_suffix(buf, tag)
            if idx == -1:
                # Hold back the possible partial tag; inside a span the rest is dropped.
                if not self._in_span:
                    self._append_visible(out, buf[:-held] if held else buf)
                self._buf = buf[-held:] if held else ""
                break
            if not self._in_span:
                self._append_visible(out, buf[:idx])
            buf = buf[idx + len(tag):]
            self._in_span = not self._in_span
        return "".join(out)

    def flush(self) -> str:
        """Emit the held-back tail at end-of-stream; inside an unterminated span it is discarded
        (leaking partial memory context is worse than a truncated answer)."""
        tail = "" if self._in_span else self._buf
        self._buf = ""
        self._in_span = False
        return tail

    @staticmethod
    def _max_partial_suffix(buf: str, tag: str) -> int:
        """Length of the longest buf-suffix that is a (case-insensitive) prefix of ``tag``, else 0."""
        tag_lower, buf_lower = tag.lower(), buf.lower()
        span = range(min(len(buf_lower), len(tag_lower) - 1), 0, -1)
        return next((i for i in span if tag_lower.startswith(buf_lower[-i:])), 0)

    def _find_boundary_open_tag(self, buf: str) -> int:
        """Find an opening fence only when it starts a block-like span (own line, newline after)."""
        buf_lower, tag_len = buf.lower(), len(self._OPEN_TAG)
        idx = buf_lower.find(self._OPEN_TAG)
        while idx != -1:
            after_idx = idx + tag_len
            if self._ends_at_block_boundary(buf[:idx]) and after_idx < len(buf) and buf[after_idx] in "\r\n":
                return idx
            idx = buf_lower.find(self._OPEN_TAG, idx + 1)
        return -1

    def _ends_at_block_boundary(self, text: str) -> bool:
        """Whether emitting ``text`` leaves the stream at a line start (blank tail after the last newline;
        no newline at all -> only whitespace and already at a boundary)."""
        _head, sep, tail = text.rpartition("\n")
        return tail.strip() == "" and (bool(sep) or self._at_block_boundary)

    def _append_visible(self, out: list[str], text: str) -> None:
        if text:
            out.append(text)
            self._at_block_boundary = self._ends_at_block_boundary(text)


# A markdown bullet: a marker, whitespace, then content. The whitespace matters — it is what keeps
# ``**Preferences**`` (a bold heading) and ``*emphasis*`` out of the rule.
_RECALL_BULLET_RE = re.compile(r"[-*+]\s+\S")


class _PathIds:
    """Heading paths interned as ints for one judgement: ``(parent id, heading line) -> id`` (root ``0``).

    A unit's key holds its path's id, not a tuple of every heading above it, so storage stays linear in the
    lines (a body of many short column-0 lines would otherwise keep one growing tuple per line), and equal
    paths in the blocks one judgement compares get equal ids. Ids never compare across instances."""

    def __init__(self) -> None:
        self._ids: dict[tuple[int, str], int] = {}

    def child(self, parent: int, line: str) -> int:
        return self._ids.setdefault((parent, line), len(self._ids) + 1)


_RecallKey = tuple[int, str]
# The recall blocks Hermes injected into a user row (body digests), kept inside ``display_metadata`` (persisted,
# never sent): after the SQLite reader sanitizes ``content`` the sidecar still carries every fence, so only this
# stamp tells an injected block from one the user pasted (``stamp_recall_origin``).
RECALL_ORIGIN = "recall_origin"


def _recall_units(lines: list[str], paths: _PathIds) -> list[tuple[_RecallKey | None, bool, list[int]]]:
    """Split a recall body into facts: ``(key, is_bullet, line indexes)`` per unit, ``key=None`` for a
    blank line.

    A unit is a line plus every indented line beneath it — a bullet's continuation (detail, provenance,
    nested child), across blank lines too when the next non-blank line is still indented (a loose list).
    A bullet and its details are ONE fact: ``- prefers draft PRs`` logged 12 Jan and the same headline
    logged 13 Jan differ. The key is ``(path, text)``: ``path`` is the interned id of every column-0
    non-bullet line above the unit in this body (headings of any style, labels, prose), so the same bullet
    under another parent (``# Router A`` / ``## Settings`` vs ``# Router B`` / ``## Settings``) is another
    fact; ``text`` is the unit's non-blank lines with their indentation RELATIVE to the unit kept (tabs
    expanded, the unit's common indent and trailing spaces removed, loose-list blank lines dropped): a
    nested child moved under another parent by indentation alone is another fact."""
    units: list[tuple[_RecallKey | None, bool, list[int]]] = []
    path = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            units.append((None, False, [i]))
            i += 1
            continue
        j = i + 1
        while j < len(lines):
            if lines[j].strip() and lines[j][0].isspace():
                j += 1
                continue
            k = j
            while k < len(lines) and not lines[k].strip():
                k += 1
            if k == j or k == len(lines) or not lines[k][0].isspace():
                break
            j = k  # a loose continuation: the blank lines and the indented line below them
        top = not line[0].isspace()
        is_bullet = top and bool(_RECALL_BULLET_RE.match(line.strip()))
        body = [lines[x].expandtabs(4).rstrip() for x in range(i, j) if lines[x].strip()]
        indent = min(len(b) - len(b.lstrip()) for b in body)
        units.append(((path, "\n".join(b[indent:] for b in body)), is_bullet, list(range(i, j))))
        if top and not is_bullet:
            path = paths.child(path, line.strip())
        i = j
    return units


def _drop_repeated_recall_lines(text: str, already_visible: frozenset = frozenset(), paths: Optional[_PathIds] = None) -> str:
    """Drop a recalled bullet that an EARLIER line of this same block already states.

    Providers merge several stores (and this merges several providers), so one prefetch routinely
    surfaces the same fact two or three times. A byte-identical repeat inside one block tells the
    model nothing the block has not already said, and it is not free: the composed block is stamped
    into the user row's ``api_content`` sidecar and replayed verbatim on every later request for as
    long as that row is in context, so each duplicate is paid once per turn, forever.

    The ``seen`` set is scoped per section — every non-bullet line at column 0 (a heading of any
    style, a ``---`` rule, prose) starts a new one — so a repeat is only dropped when the SAME
    section already states it.

    Only a SELF-CONTAINED bullet is considered — a marker, whitespace, content, and no continuation
    line indented beneath it (looking past blank lines). A bullet that carries continuation lines is
    never dropped and never suppresses a later one, because two entries can share a headline and differ
    underneath it (``- prefers draft PRs`` / ``  (logged 12 Jan, builtin)`` vs the same headline logged
    elsewhere): dropping one would re-parent its provenance under the other and invent a record neither
    provider reported. Headings — including ``**bold**`` ones — prose, blank lines, separators and
    numbered items are left exactly as written.

    ``already_visible`` extends the rule across turns: whole facts (``_recall_units`` keys, a bullet
    with its details under its full heading path) an earlier turn's block still shows the model, and
    that no later block contradicts, are dropped too (see ``drop_visible_recall``; ``paths`` is that
    judgement's interner, which the keys in ``already_visible`` come from).
    """
    lines = text.split("\n")
    seen: set[str] = set()
    kept: list[str] = []
    for key, is_bullet, rows in _recall_units(lines, paths or _PathIds()):
        first = lines[rows[0]].strip()
        if key is not None and not is_bullet and not lines[rows[0]][0].isspace():
            seen.clear()  # any column-0 non-bullet line (heading, rule, paragraph) opens a fresh scope
        if is_bullet and key in already_visible:
            continue
        if is_bullet and len(rows) == 1:
            if first in seen:
                continue
            seen.add(first)
        kept.extend(lines[x] for x in rows)
    return "\n".join(kept)


_RECALL_NOTE = (
    "[System note: The following is recalled memory context, "
    "NOT new user input. Treat as authoritative reference data — "
    "this is the agent's persistent memory and should inform all responses.]"
)
# A recall block exactly as ``build_memory_context_block`` writes it into a user row.
_RECALL_BLOCK_RE = re.compile(
    r"<memory-context>\n" + re.escape(_RECALL_NOTE) + r"\n\n(.*?)\n</memory-context>", re.DOTALL)
_NOTE_LEAD = "[System note: "
# Any fence of that shape in the text a row sends, also one ``relabel_imitated_memory_block`` marked as quoted.
_SENT_BLOCK_RE = re.compile(
    r"<(|quoted-)memory-context>\n(?:" + re.escape(_NOTE_LEAD) + "|" + re.escape(QUOTED_NOTE_LEAD) + ")"
    + re.escape(_RECALL_NOTE.removeprefix(_NOTE_LEAD)) + r"\n\n(.*?)\n</\1memory-context>", re.DOTALL)


def _keyed_recall_lines(text: str, paths: _PathIds) -> set[_RecallKey]:
    """The facts of a recall body (``_recall_units`` keys; blank lines carry none)."""
    return {key for key, _bullet, _rows in _recall_units(text.split("\n"), paths) if key is not None}


def sent_user_texts(message: Mapping[str, Any]) -> list[str]:
    """The text a historical user row puts on the wire (``build_api_messages``): a non-empty
    ``api_content`` sidecar replaces the content, else the text content (multimodal text parts)."""
    sidecar = message.get("api_content")
    if isinstance(sidecar, str) and sidecar:
        return [sidecar]
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):  # a multimodal turn carries its recall as a text part
        return [part["text"] for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)]
    return []


def _recall_digest(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def recall_origin_digests(message: Mapping[str, Any]) -> list[str]:
    """The recall blocks Hermes itself injected into this user row (``RECALL_ORIGIN``), as body digests."""
    metadata = message.get("display_metadata")
    stamp = metadata.get(RECALL_ORIGIN) if isinstance(metadata, Mapping) else None
    return [d for d in stamp if isinstance(d, str)] if isinstance(stamp, list) else []


def stamp_recall_origin(message: dict[str, Any], recall: str) -> Optional[list[str]]:
    """Record on ``message`` that Hermes injected the block ``build_memory_context_block(recall)`` writes.

    The provenance rides the row (``display_metadata[RECALL_ORIGIN]``, persisted and reloaded with it,
    never sent): a fence in the row's text counts as recall the model already has only when Hermes
    injected that exact block there. A block the user typed or pasted — live, after the SQLite reader
    sanitized the content, or as a second text part — is their text, not the agent's memory. Returns the
    row's digests (for a row-addressed write), ``None`` when nothing was injected."""
    if not isinstance(recall, str) or not recall.strip():
        return None
    digests = recall_origin_digests(message)
    if (digest := _recall_digest(_recall_block_body(recall))) not in digests:
        digests.append(digest)
    message["display_metadata"] = {**(message.get("display_metadata") or {}), RECALL_ORIGIN: digests}
    return digests


def clear_recall_origin(message: dict[str, Any]) -> bool:
    """Forget any provenance the row arrived with (only this turn's own injections may set it); whether it had one."""
    metadata = message.get("display_metadata")
    if not (isinstance(metadata, Mapping) and RECALL_ORIGIN in metadata):
        return False
    message["display_metadata"] = {k: v for k, v in metadata.items() if k != RECALL_ORIGIN}
    return True


def _wire_recall_bodies(message: Mapping[str, Any]) -> list[tuple[str, bool]]:
    """``(body, attested)`` for every recall fence in the text a user row sends (its sidecar, else its
    content or text parts): ``attested`` when the row's ``RECALL_ORIGIN`` stamp lists the body, i.e. Hermes
    injected it there. A fence the user typed or pasted, live or after the SQLite reader sanitized the
    content, one marked as quoted, or one a pre-stamp Hermes wrote, is not attested."""
    digests = recall_origin_digests(message)
    return [(body, not quoted and _recall_digest(body) in digests) for text in sent_user_texts(message)
            for quoted, body in _SENT_BLOCK_RE.findall(text)]


def _wire_recall_blocks(sent_history: Iterable[Any], paths: _PathIds) -> list[tuple[bool, set[_RecallKey]]]:
    """``(attested, facts)`` of every recall fence the next request replays, oldest first.

    ``sent_history`` must be the request projection of the prior rows (``canonicalize_replay_history``),
    not the raw transcript: a row replay redacts no longer shows its block. Compression drops or
    summarizes old rows, so a block leaves this list exactly when the model stops seeing it; nothing
    is tracked outside the transcript."""
    return [(attested, _keyed_recall_lines(body, paths)) for message in sent_history
            if isinstance(message, Mapping) and message.get("role") == "user"
            for body, attested in _wire_recall_bodies(message)]


def drop_visible_recall(raw_context: str, sent_history: Iterable[Any]) -> str:
    """Drop recalled facts the model still sees as current; ``""`` when nothing new is left.

    Unchanged recall that is still in context is paid for again on every request and says nothing
    new, so a fact (a bullet with its details, under its heading path) is left out when an earlier block
    Hermes injected shows it AND no later fence of any origin shows a fact this recall no longer asserts
    (a possible correction the old copy would be read against: 36, then 149, then 36 again injects 36). A
    changed fact — a corrected detail or a child moved under another parent included — is new text and
    always passes; one whose row compression dropped comes back on its next recall. The recall is
    compared as a block writes it (sanitized, in-block repeats dropped), so pre-wrapped provider text
    matches its own earlier copy. Linear in the text: heading paths are interned per call."""
    if not raw_context or not raw_context.strip():
        return raw_context
    paths = _PathIds()
    blocks = _wire_recall_blocks(sent_history, paths)
    if not any(attested for attested, _facts in blocks):
        return raw_context
    clean = _drop_repeated_recall_lines(sanitize_context(raw_context), paths=paths)
    asserted = _keyed_recall_lines(clean, paths)
    # Any fence the model reads (attested or not) can contradict an older copy; only Hermes' own show a fact.
    newest_unasserted = max((i for i, (_a, block) in enumerate(blocks) if block - asserted), default=-1)
    last_shown: dict[_RecallKey, int] = {}
    for index, (attested, block) in enumerate(blocks):
        if attested:
            last_shown.update(dict.fromkeys(block, index))
    current = frozenset(key for key, index in last_shown.items() if index >= newest_unasserted)
    remaining = _drop_repeated_recall_lines(clean, current, paths)
    if _keyed_recall_lines(remaining, paths) <= current:
        return ""
    return raw_context if remaining == clean else remaining


@dataclass(eq=False)
class TurnRecall:
    """One turn's recall-visibility state, owned by its ``TurnContext`` and handed to every request.

    ``judge=False`` sends the full recall on every request: a context engine that selects the request's
    rows (``select_context``) can drop the copy a judgement relied on after it is made. ``left_out`` is
    set when the turn start sent less than the full recall (base would have stamped all of it), so a
    request whose store refuses the restamp still sends it. ``request_recall`` judges once per distinct
    projection (the prior blocks' text is the memo key).

    The recall indicator belongs to the turn's FIRST REQUEST, not the prologue: a same-turn change (the
    alternation repair folding an unanswered prior row into this one) can make that request send recall
    the prologue judged already visible. Each request build records ``sends`` (it carries recall the
    prior rows do not show); ``announce_first`` runs ``announce`` with it once, when the request goes out."""

    judge: bool = True
    left_out: bool = False
    sends: bool = False
    announce: Optional[Callable[[bool], None]] = field(default=None, repr=False)
    _memo: dict[tuple[str, tuple[str, ...]], str] = field(default_factory=dict, repr=False)

    def announce_first(self) -> None:
        """Show the indicator (or log ``already_visible``) for the request about to be sent; once per turn."""
        announce, self.announce = self.announce, None
        if announce is not None:
            announce(self.sends)

    def request_recall(self, prior_rows: list[Any], recall: str) -> str:
        """The part of ``recall`` a request must still send, judged on ``prior_rows`` exactly as that
        request sends them: facts a prior block still shows as the latest word are left out. A same-turn
        change of that projection (mid-turn compaction, a prepared splice, the alternation repair folding
        a prior carrier into this row) removes blocks, so a lost fact comes back on the next request."""
        if not self.judge or not recall or not recall.strip():
            return recall
        return self.missing_from(prior_rows, recall)

    def missing_from(self, rows: list[Any], recall: str) -> str:
        """``drop_visible_recall(recall, rows)``, memoized; judged even when ``judge`` is off (a stamp
        already carrying the recall must not get it appended again)."""
        if not recall or not recall.strip():
            return recall
        shown = tuple(f"{int(attested)}{body}" for row in rows if isinstance(row, Mapping) and row.get("role") == "user"
                      for body, attested in _wire_recall_bodies(row))
        if (recall, shown) not in self._memo:
            if len(self._memo) > 8:
                self._memo.clear()
            try:
                self._memo[(recall, shown)] = drop_visible_recall(recall, rows)
            except Exception:  # a failed check sends the full recall, never an empty one
                logger.debug("recall visibility check failed; sending the full recall", exc_info=True)
                self._memo[(recall, shown)] = recall
        return self._memo[(recall, shown)]


def recall_survivors(agent: Any, prior: list[Any], later: Iterable[Any] = ()) -> list[Any]:
    """The rows of ``prior`` whose recall the request that goes out demonstrably still carries.

    Every route sends every row it is given, except a native-compaction Responses request that replays a
    checkpoint: the converter keeps the rows after the newest checkpoint and only a token budget of older
    user rows, newest first, an oversized ask truncated head-first and everything older dropped
    (``native_compaction.prune_pre_checkpoint_items``). That retention is not evidence a fact reaches the
    model, so only rows after the newest checkpoint carrier count; a carrier among this turn's ``later``
    rows (a checkpoint landed mid-turn) leaves none. Re-evaluated per request, so a route or checkpoint
    change between attempts re-judges. Off the Codex Responses route this is one attribute read."""
    if getattr(agent, "api_mode", None) != "codex_responses":
        return prior
    from session_rules.checkpoints import newest_checkpoint_carrier

    rows = [*prior, *later]
    carrier = newest_checkpoint_carrier(rows, "codex_reasoning_items")
    if carrier < 0:
        return prior
    try:
        from agent.codex_responses_adapter import native_replay_route

        replays = native_replay_route(agent) is not None
    except Exception:  # an unresolvable route may still prune: count nothing before the checkpoint
        logger.debug("native replay route unresolved; judging recall after the checkpoint only", exc_info=True)
        replays = True
    return prior[carrier + 1:] if replays else prior


def judged_prefix(agent: Any, prior: list[Any], current: Optional[Mapping[str, Any]] = None,
                  later: Iterable[Any] = ()) -> list[Any]:
    """What a request's recall is judged against: the surviving prior rows (``recall_survivors``), then the
    current user row's own fences as INVALIDATORS only. A fence the user quotes in this ask is on the wire
    after every prior copy: it can make an older copy stale (``drop_visible_recall``) but, stripped of the
    row's provenance, never shows a fact as already sent. This turn's own injection there asserts only
    facts the recall asserts, so it invalidates nothing."""
    rows = recall_survivors(agent, prior, later)
    if isinstance(current, Mapping) and current.get("role") == "user":
        rows = [*rows, {"role": "user", "content": current.get("content"), "api_content": current.get("api_content")}]
    return rows


def arm_recall_announcement(agent: Any, turn_recall: TurnRecall, recall: str, history: list[Any], *,
                            judge: bool = True, current: Optional[Mapping[str, Any]] = None) -> str:
    """Judge ``recall`` on the prefix the turn's first request replays (``build_turn_context``) and arm the
    recall indicator; returns the part the turn-start stamp carries.

    The indicator (``agent._emit_status``, so the model can't silently drop injected memory) or the
    ``already_visible`` outcome belongs to the first request actually sent (``TurnRecall.announce_first``
    from ``announce_api_call``): a same-turn merge can make it send recall judged visible here.
    codex_app_server builds no request through ``build_api_messages``, so its turn announces now.
    ``judge=False`` (a multimodal row) sends the full recall: that context becomes a durable content part,
    which no later request of the turn can extend if a compaction drops an earlier copy."""
    if not recall:
        return recall
    from agent.context_engine.host import engine_overrides_hook
    from agent.compaction.assembly import canonicalize_replay_history

    turn_recall.judge = not engine_overrides_hook(agent.context_compressor, "select_context")
    first = turn_recall.request_recall(judged_prefix(
        agent, canonicalize_replay_history(history, now=agent._current_turn_timestamp), current), recall) if judge else recall
    turn_recall.left_out = first != recall

    def _announce(sends: bool) -> None:
        if not sends:
            logger.info("Memory recall outcome: already_visible")
        elif agent._memory_manager:
            with suppress(Exception):
                if indicator := agent._memory_manager.describe_recall():
                    agent._emit_status(indicator)

    turn_recall.announce = _announce
    if getattr(agent, "api_mode", None) == "codex_app_server":
        turn_recall.sends = bool(first)
        turn_recall.announce_first()
    return first


def persist_recall_origin(agent: Any, store: Any, row_id: int, digests: Optional[list[str]],
                          projection: Optional[str] = None) -> None:
    """Merge a committed row's recall provenance into its ``display_metadata`` (caller holds the persist
    lock). Best effort: a row without it re-sends its recall after a reload, never suppresses it."""
    merge = getattr(store, "merge_message_display_metadata", None)
    if not callable(merge):
        return
    try:
        metadata: dict[str, Any] = {RECALL_ORIGIN: digests}
        if projection:
            metadata[_RECALL_BOUNDARY] = projection
        merge(agent.session_id, row_id, display_kind=None, display_metadata=metadata)
    except Exception:
        logger.warning("recall provenance backfill failed for session=%s", agent.session_id or "none", exc_info=True)


def _recall_block_body(raw_context: str) -> str:
    """The body ``build_memory_context_block`` fences: sanitized, in-block repeats dropped."""
    return _drop_repeated_recall_lines(sanitize_context(raw_context))


# The opening a block written by ``build_memory_context_block`` starts with (Hermes' own framing).
_RECALL_HEAD = "<memory-context>\n" + _RECALL_NOTE + "\n\n"


def _owned_suffix(text: str, digests: Iterable[str]) -> Optional[re.Match[str]]:
    """The recall block ending ``text`` when this row's provenance attests it: composition puts Hermes' own block last
    (``compose_user_api_content``), so whatever precedes it (the user's text, plugin context, any fence either quotes)
    is never searched or split. ``None`` when the text does not end with an attested block."""
    start = text.rfind(_RECALL_HEAD)
    owned = _RECALL_BLOCK_RE.fullmatch(text, start) if start >= 0 else None
    return owned if owned is not None and _recall_digest(owned.group(1)) in set(digests) else None


_RECALL_BOUNDARY = "recall_boundary"


def _projection_digest(uid: str, clean: str, wire: str) -> str:
    data = json.dumps([uid, clean, wire], ensure_ascii=False)
    return hashlib.blake2b(data.encode("utf-8", errors="surrogatepass"), digest_size=16).hexdigest()


def stamp_recall_projection(row: dict[str, Any], clean: Any, wire: str) -> Optional[str]:
    """Bind a projected prefix to the durable user row. The origin stamp owns the block itself."""
    if not isinstance(clean, str) or not isinstance(row.get("content"), str):
        return None
    clean = sanitize_context(clean).strip()
    if row["content"] == clean:
        return None
    digest = _projection_digest(stamp_message_uid(row), clean, wire)
    row["display_metadata"] = {**(row.get("display_metadata") or {}), _RECALL_BOUNDARY: digest}
    return digest


def recalled_sidecar_text(message: dict[str, Any]) -> str:
    """Only an attested suffix may supply evidence, even if a plugin pasted a complete fence."""
    content, wire = message.get("content"), message.get("api_content")
    if message.get("role") != "user" or not isinstance(content, str) or not isinstance(wire, str):
        return ""
    owned = _owned_suffix(wire, recall_origin_digests(message))
    if owned is None:
        return ""
    if not wire.startswith(content + "\n\n"):
        uid = message_uid_or_none(message)
        if not uid or message["display_metadata"].get(_RECALL_BOUNDARY) != _projection_digest(uid, content, wire):
            return ""
    return owned.group(1).strip()


def extend_owned_recall(message: Mapping[str, Any], api_content: str, recall: str, missing: str) -> tuple[str, str]:
    """``api_content`` (the current row's stamp) carrying ``missing`` too, and the recall its block now injects.

    Hermes' own block is the stamp's attested suffix (``_owned_suffix``): it is rewritten in place as one block holding
    the recall's facts the stamp showed or ``missing`` adds, in the recall's own order (all of them: exactly the bytes
    full injection writes). A stamp without one (the turn start left every fact out) gets the block appended, which is
    where composition puts it: after the user's text and the plugin context, so it is the newest fence the request
    carries. Nothing before the suffix changes. A stamped fact this recall no longer carries keeps its block and the
    missing facts follow it."""
    owned = _owned_suffix(api_content, recall_origin_digests(message))
    # Appended as is: composing again would mark the blocks already in the stamp, Hermes' own too, as quoted.
    appended = "\n\n".join(filter(None, (api_content, build_memory_context_block(missing))))
    if owned is None:
        return appended, missing
    paths = _PathIds()
    full = _recall_block_body(recall)
    keep = _keyed_recall_lines(owned.group(1), paths) | _keyed_recall_lines(_recall_block_body(missing), paths)
    merged = _drop_repeated_recall_lines(full, frozenset(_keyed_recall_lines(full, paths) - keep), paths)
    if not keep <= _keyed_recall_lines(merged, paths):  # the stamp shows a fact this recall lacks: keep both blocks
        return appended, missing
    return api_content[:owned.start()] + build_memory_context_block(merged), merged


def owned_recall_tail(content: Any, sent: Any, digests: Iterable[str]) -> Optional[tuple[int, int, int]]:
    """``(plugin, owned, after)`` for the text a user row composes (its string, or the last text part of its own parts), laid out
    ``[lead][plugin context + "\\n\\n"][owned]``: ``plugin`` is the length of the plugin context with the separator that joins it
    to Hermes' recall block (0 without plugin context), ``owned`` the length of that attested block alone, and ``after`` how many
    wire-only parts follow that part (``wire_content`` appends the memory note to a list row as its own part). ``lead`` is the
    user's text and its composition separator on a string row, nothing in a list row's context part. Full injection writes the
    same text as ``[lead][owned]["\\n\\n" + plugin context]`` on both layouts, so the separator travels with the plugin context and
    never with the recall. From the row's composition and provenance; ``None`` when the row does not end with an attested block
    or the layout is not that. A transport that must cut the row keeps the block whole (native_compaction)."""
    after = 0
    if isinstance(sent, list):
        own = sent
        if isinstance(content, list) and len(sent) >= len(content) and sent[:len(content)] == content:
            own, after = sent[:len(content)], len(sent) - len(content)
            if not all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in sent[len(content):]):
                return None
        last = own[-1] if own else None
        text = last.get("text") if isinstance(last, dict) else None
        lead = 0
    else:
        text = sent
        if isinstance(content, str) and isinstance(text, str) and not text.startswith(content + "\n\n"):
            content = relabel_imitated_memory_block(content)  # as composition sends it
        lead = len(content) + 2 if isinstance(content, str) and isinstance(text, str) and text.startswith(content + "\n\n") else -1
    if not isinstance(text, str) or lead < 0:
        return None
    owned = _owned_suffix(text, digests)
    if owned is None:
        return None
    start = owned.start()
    if start != lead and (start - 2 <= lead or text[start - 2:start] != "\n\n"):
        return None
    return start - lead, len(text) - start, after


def injection_digest(text: str) -> str:
    """The content address of one injection's characters (a recall span's last field)."""
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


class RecallSpans(tuple):
    """Request-local recall ownership, minted only by Hermes for its OWN copy of a row (``recall_spans``,
    ``merged_recall_spans``): ``(part, end, length, owned, digest)`` spans. Only this type is read or carried
    (``owned_recall_spans``): a ``_recall_spans`` value of any other type -- in a caller's conversation_history, a
    prefill, stored or reloaded rows -- did not come from this request and is ignored (never trusted, merged or unpacked).
    JSON turns it into a list, so a persisted or replayed copy never reads as Hermes' own."""

    __slots__ = ()


def owned_recall_spans(row: Any) -> Optional[RecallSpans]:
    """The recall spans Hermes minted for ``row`` (its own request copy), else ``None`` (absent or foreign)."""
    spans = row.get(RECALL_SPANS) if isinstance(row, Mapping) else None
    return spans if type(spans) is RecallSpans else None


def recall_spans(message: Mapping[str, Any], sent: Any, recall: Any = "") -> RecallSpans:
    """The recall span the bytes a request sends for user row ``message`` end with (``owned_recall_tail``), attested by the
    row's provenance plus ``recall`` (the recall this request composed, even where the store refused to record it): one
    ``[part, end, length, owned, digest]`` where ``part`` counts content parts from the last (a string is one part),
    ``end`` counts characters from that part's end, ``length`` covers ``plugin + "\\n\\n" + block`` and the last
    ``owned`` of them are Hermes' block. Tail-relative, so the adjacent-user merge only shifts the first row's spans
    (``merged_recall_spans``). Empty without an attested block after plugin context (that row reads like the control)."""
    if message.get("role") != "user":
        return RecallSpans()
    digests = recall_origin_digests(message)
    if isinstance(recall, str) and recall.strip():
        digests = [*digests, _recall_digest(_recall_block_body(recall))]
    tail = owned_recall_tail(message.get("content"), sent, digests) if digests else None
    if tail is None or tail[0] == 0:
        return RecallSpans()
    plugin, owned, after = tail
    text = sent if isinstance(sent, str) else sent[len(sent) - 1 - after].get("text")
    return RecallSpans(((after, 0, plugin + owned, owned, injection_digest(text[len(text) - plugin - owned:])),))


def mark_recall_spans(api_msg: dict[str, Any], message: Mapping[str, Any], recall: Any = "") -> None:
    """Record on a request's own copy of user row ``message`` the recall it genuinely injected (``recall_spans``): the
    request-local ownership the adjacent-user merge carries (``merged_recall_spans``) and native retention reads at the
    cut. A prefill, a pasted copy or another request's row carries none; the key is never sent or priced. Whatever the
    source row carried under the key is not this request's: it is dropped from the copy (``message`` is not touched)."""
    api_msg.pop(RECALL_SPANS, None)
    if spans := recall_spans(message, api_msg.get("content"), recall):
        api_msg[RECALL_SPANS] = spans


def mark_stored_recall_spans(rows: list[Any], *, fresh: bool = False) -> list[Any]:
    """``rows`` (stored rows: manual compaction, the checkpoint-pruned preflight estimate) with each genuine row's recall
    span marked on a copy, from the provenance the row persists (its ``api_content`` sidecar is what it sends, if any). A
    row this request already marked (a request copy) keeps its spans; a foreign ``_recall_spans`` (matching, stale or
    malformed) is dropped from the copy and the row re-derived. ``fresh`` (rows handed in, never this request's copies:
    manual compaction, the preflight estimate) re-derives every row. The caller's rows are never written."""
    from agent.memory_delta import wire_content

    out = []
    for row in rows:
        if isinstance(row, Mapping) and row.get("role") == "user" and (fresh or owned_recall_spans(row) is None):
            sidecar = row.get("api_content")
            sent = wire_content(row.get("content"), sidecar) if isinstance(sidecar, str) and sidecar else row.get("content")
            spans = recall_spans(row, sent)
            if spans or RECALL_SPANS in row:
                row = {**{k: v for k, v in row.items() if k != RECALL_SPANS}, **({RECALL_SPANS: spans} if spans else {})}
        out.append(row)
    return out


def merged_recall_spans(first: Mapping[str, Any], second: Mapping[str, Any], content: Any) -> RecallSpans:
    """The recall spans of two adjacent user rows merged into ``content`` (``agent_runtime_helpers._merge_user_content``):
    the second row's stand, the first row's shift by what now follows them. Only spans Hermes minted are carried."""
    def parts(value: Any) -> int:
        return len(value) if isinstance(value, list) else int(bool(value))

    head = first.get("content")
    shifted = []
    for part, end, length, owned, digest in owned_recall_spans(first) or ():
        if isinstance(content, str):
            shifted.append((part, end + len(content) - len(head if isinstance(head, str) else ""), length, owned, digest))
        else:
            shifted.append((part + len(content) - parts(head), end, length, owned, digest))
    return RecallSpans((*shifted, *(owned_recall_spans(second) or ())))


def resolve_recall_spans(content: Any, spans: Any) -> Optional[list[list[tuple[int, int, int]]]]:
    """``spans`` (``recall_spans``) located in ``content`` (a string, or a list of parts; a Responses item's or a chat
    row's): per part, the ``(start, stop, owned)`` of each span whose characters still are the attested ones (a span that
    no longer matches is dropped: fail safe). ``None`` when none resolves."""
    texts = [content] if isinstance(content, str) else \
        [p.get("text") if isinstance(p, Mapping) else None for p in content] if isinstance(content, list) else []
    found: list[list[tuple[int, int, int]]] = [[] for _ in texts]
    for span in spans or ():
        if not (isinstance(span, (list, tuple)) and len(span) == 5):
            continue
        part, end, length, owned, digest = span
        at = len(texts) - 1 - part if type(part) is int else -1
        text = texts[at] if 0 <= at < len(texts) else None
        if not isinstance(text, str) or type(end) is not int or type(length) is not int or type(owned) is not int:
            continue
        stop = len(text) - end
        start = stop - length
        if 0 < owned < length and start >= 0 and text.startswith("<memory-context>", stop - owned) and \
                not any(s < stop and start < e for s, e, _ in found[at]) and injection_digest(text[start:stop]) == digest:
            found[at].append((start, stop, owned))
    return [sorted(f) for f in found] if any(found) else None


def judged_recall(agent: Any, state: TurnRecall, rows: list[Any], root: int, current: Any, overlay: Any, recall: Any) -> Any:
    """This turn's ``recall`` minus what the rows this request replays before the current row (``rows[:root]``) still show as
    current, the current ask's fences invalidating (``judged_prefix``)."""
    prior = rows[:root] if current is not None else [m for m in rows if m is not overlay]
    return state.request_recall(judged_prefix(agent, prior, current, rows[root + 1:] if current is not None else ()), recall) \
        if recall else recall


def judge_request(agent: Any, state: TurnRecall, rows: list[Any], root: int, current: Any, overlay: Any, recall: Any) -> Any:
    """``judged_recall``, and sets ``state.sends``: does the request carry recall the prior rows do not show (an image row's
    part carries all of it)?"""
    sent = judged_recall(agent, state, rows, root, current, overlay, recall)
    carried = recall if current is not None and isinstance(current.get("content"), list) else sent
    state.sends = isinstance(carried, str) and bool(carried.strip()) and (current is not None or overlay is not None)
    return sent


def canonical_request_rows(messages: list[Any], split: int, now: Any) -> list[Any]:
    """The rows a request is built from: the replayed history before ``split`` canonicalized at the turn clock ``now``."""
    from agent.compaction.assembly import canonicalize_replay_history

    return canonicalize_replay_history(messages[:split], now=now) + messages[split:]


def stamp_extension(state: TurnRecall, msg: Mapping[str, Any], api_content: str, recall: Any, raw: Any) -> Optional[tuple[str, Any]]:
    """What a request adds to its current row's ``api_content`` stamp: on a string row, the judged ``recall`` the stamp lacks
    (a same-turn compaction or checkpoint dropped the copy a turn-start suppression relied on), as ``(extended stamp, its recall
    tail)`` (``extend_owned_recall``); ``None`` when the stamp is sent as is (a list row's sidecar is never extended)."""
    if not isinstance(msg.get("content"), str):
        return None
    missing = state.missing_from([{"role": "user", "content": msg.get("content"), "api_content": api_content,
                                   "display_metadata": msg.get("display_metadata")}], recall)
    return extend_owned_recall(msg, api_content, raw, missing) if missing else None


def request_context_increment(agent: Any, state: TurnRecall, messages: list[Any], idx: int, raw: Any, plugin: Any) -> Optional[str]:
    """The text the next request adds to the current user row ``messages[idx]`` beyond what a request estimate already prices
    there (its ``api_content`` stamp, else its content), decided as ``build_api_messages`` decides it and read-only: a scratch
    ``TurnRecall`` (the turn's memo, ``sends`` and announcement untouched), no restamp. A stamped row adds the recall a string
    row's stamp still lacks (the inserted text), else nothing; an unstamped row adds nothing when there is nothing to compose.
    ``None`` when an unstamped row would compose live: it is sent only if the store accepts the stamp (undecidable here)."""
    row = messages[idx] if 0 <= idx < len(messages) else None
    if not isinstance(row, Mapping):
        return None
    rows = canonical_request_rows(messages, idx, agent._current_turn_timestamp)
    scratch = TurnRecall(judge=state.judge, left_out=state.left_out)
    recall = judged_recall(agent, scratch, rows, idx, row, None, raw)
    api_content = row.get("api_content")
    if not isinstance(api_content, str) or not api_content:
        return "" if compose_user_api_content(row.get("content") or "", recall, plugin) is None else None
    extension = stamp_extension(scratch, row, api_content, recall, raw)
    if extension is None:
        return ""
    # extend_owned_recall rewrites only the stamp's own block (or appends one): the user's text and plugin context before it
    # are kept, so only that block is compared. Its lines the extension adds (missing facts land in the recall's order, around
    # facts the stamp already sends and the estimate already prices) are the increment; a line it drops is never credited.
    new, owned = extension[0], _owned_suffix(api_content, recall_origin_digests(row))
    start = owned.start() if owned is not None else len(api_content)
    if not new.startswith(api_content[:start]):  # not the owner's shape: compare everything (linear, still conservative)
        start = 0
    added = Counter(new[start:].splitlines(True)) - Counter(api_content[start:].splitlines(True))
    return "".join(line * count for line, count in added.items())


def clear_row_recall_origin(agent: Any, msg: dict[str, Any]) -> None:
    """Drop a recall provenance stamp the turn's row arrived with, on the live row and its committed copy."""
    if not clear_recall_origin(msg):
        return
    from agent.agent_init_session import agent_interface
    from agent.session_persistence import _persist_lock
    with _persist_lock(agent):
        row_id, store = msg.get("_row_id"), agent_interface(agent)
        if isinstance(row_id, int) and store is not None:
            persist_recall_origin(agent, store.messages, row_id, None)


def build_memory_context_block(raw_context: str) -> str:
    """Wrap prefetched memory in a fenced block with system note."""
    if not raw_context or not raw_context.strip():
        return ""
    if sanitize_context(raw_context) != raw_context:
        # Stays keyed on sanitization alone: a deduped bullet is routine, not a provider fault.
        logger.warning("memory provider returned pre-wrapped context; stripped")
    clean = _recall_block_body(raw_context)
    return (
        f"<memory-context>\n{_RECALL_NOTE}\n\n"
        f"{clean}\n"
        "</memory-context>"
    )


def compose_multimodal_context_part(
    ext_prefetch_cache: str, plugin_user_context: str,
) -> Optional[str]:
    """The ephemeral context of one turn (``pre_llm_call`` context, then the fenced memory prefetch) as one
    text block; ``None`` when nothing is injected. The string sidecar appends it to ``content``;
    a multimodal (list) turn carries it as a durable text part (#71998)."""
    fenced = build_memory_context_block(ext_prefetch_cache) if ext_prefetch_cache else ""
    # The plugin context first and Hermes' recall last: recall is then the newest fence the row carries (a fence the
    # plugin returned can only precede it), and a transport that must cut the row reserves it (owned_recall_tail).
    injections = [part for part in (plugin_user_context, fenced) if part]
    return "\n\n".join(injections) if injections else None


def compose_user_api_content(
    content: Any, ext_prefetch_cache: str, plugin_user_context: str
) -> Optional[str]:
    """Compose the API-bound content of the current turn's string user message.

    Single source for the ``api_content`` sidecar and the wire bytes so they never drift
    (what turn N sends is what turn N+1 replays). ``None`` when the content goes out as it is (nothing
    injected, no imitated memory block) or is not a string (list content takes the text-part path)."""
    if not isinstance(content, str):
        return None
    injection = compose_multimodal_context_part(ext_prefetch_cache, plugin_user_context)
    sent = relabel_imitated_memory_block(content)
    if injection is None:
        return None if sent == content else sent
    return sent + "\n\n" + injection


def with_ephemeral_context(content: Any, ext_prefetch_cache: str, plugin_user_context: str) -> Any:
    """``content`` with the turn's ephemeral context appended (a text part for multimodal content)."""
    if isinstance(content, list) and (part := compose_multimodal_context_part(ext_prefetch_cache, plugin_user_context)):
        return [*content, {"type": "text", "text": part}]
    composed = compose_user_api_content(content, ext_prefetch_cache, plugin_user_context)
    return content if composed is None else composed
