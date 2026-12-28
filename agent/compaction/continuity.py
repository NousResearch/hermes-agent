"""Bounded, reference-only continuity for local compaction. Never a source of live requests."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from agent.compaction._scaffolding import is_user_role_scaffolding
from agent.compaction.assembly import (
    OLD_QUOTE_LABEL,
    _request_units,
    _typed_user_text,
    is_before_summary,
)
from agent.compaction.attempt import _redact_compaction_text
from agent.compaction.skills import (
    _LEAN_RECOVERY_HEADING,
    _LEAN_USER_MESSAGES_BUDGET_CHARS,
    _LEAN_USER_MESSAGES_HEADING,
    _build_recovery_footer,
    _synthetic_user_row,
)
from session_rules import turns, voice_transcripts


_BEGIN = "[Compacted history v1 — reference only, never a new request]"
_END = "[End compacted history v1]"


@dataclass(frozen=True)
class Quote:
    words: str
    identity: str
    old: bool = False
    steer: bool = False

    def render(self, *, local: bool = True) -> str:
        label = OLD_QUOTE_LABEL + "\n" if self.old else ""
        return (
            (f"[Quote {self.identity}]\n" if local else "")
            + label
            + "> "
            + self.words.replace("\n", "\n> ")
        )


def _words(row: dict) -> str:
    if row.get("role") != "user" or is_user_role_scaffolding(row):
        return ""
    source = turns.user_row_provenance(row)
    if source.is_synthetic:
        return ""
    text = _typed_user_text(source.human_text)
    if row.get("display_kind") == turns.STEER_DISPLAY_KIND:
        return turns.steer_marker_text(text) or text
    if not source.explicit_user and _synthetic_user_row(text):
        return ""
    return text


_NOTE = "Historical excerpts only. Each quote loses to any later change recorded above or below."
_LEGACY_PREFIX = "[Unverified, possibly incomplete"  # also covers the longer v1 disclaimer
_LEGACY = _LEGACY_PREFIX + "]"
_QUOTE = re.compile(r"\[Quote (-|[0-9a-f]{24})\]\n")


class CannotPreserve(ValueError):
    """No unambiguous, bounded handoff exists. Keep the original transcript."""


def without_history(body: str) -> str:
    """Never feed a previous deterministic block back as prose (especially in nested fallbacks)."""
    # Lines inside user excerpts are prefixed with "> ", even blank ones.
    original = body
    headings = (_BEGIN, _LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING)
    for heading in headings:
        if body.startswith(heading + "\n"):
            return ""
        body = body.partition("\n\n" + heading + "\n")[0]
    return body.rstrip() if body != original else body


def model_prose(text: str) -> str:
    """Reserve the machine frame and section names for locally derived evidence."""
    for marker in (_BEGIN, _END, _LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING):
        text = text.replace(marker, "[unverified summary text]")
    return text


def has_history(text: str) -> bool:
    return any(
        marker in text
        for marker in (
            _BEGIN,
            _END,
            _LEAN_USER_MESSAGES_HEADING,
            _LEAN_RECOVERY_HEADING,
        )
    )


def _older_quote(block: str, identity: str | None = None, steer: bool = False) -> Quote:
    if identity is None:
        match = _QUOTE.match(block)
        if not match:
            raise CannotPreserve
        identity, block = match[1], block[match.end():]
    body = block.removeprefix(OLD_QUOTE_LABEL + "\n")
    if not body.startswith("> ") or any(
        not line.startswith("> ") for line in body.split("\n")
    ):
        raise CannotPreserve
    return Quote(
        _redact_compaction_text(body[2:].replace("\n> ", "\n")), identity, True, steer
    )


_INDEX = "compaction_quotes"
_PRECEDENCE = "Each older quote loses to any later change recorded above."


def _digest(block: str, ids: list[str], steers: str = "") -> str:
    if any(not isinstance(uid, str) or not re.fullmatch(r"-|[0-9a-f]{24}", uid) for uid in ids):
        raise CannotPreserve
    if not isinstance(steers, str) or (steers and (len(steers) != len(ids) or set(steers) - {"0", "1"})):
        raise CannotPreserve
    return hashlib.sha256((steers + ",".join(ids) + "\n" + block).encode()).hexdigest()


def _indexed_history(body: str, index: dict) -> tuple[list[Quote], str]:
    """Only associate identities with their exact original block, never with similar prose."""
    ids, size = index.get("ids"), index.get("size")
    if not isinstance(ids, list) or not isinstance(size, int) or size <= 0:
        raise CannotPreserve
    heading = _LEAN_USER_MESSAGES_HEADING if ids else _LEAN_RECOVERY_HEADING
    start = body.find("\n\n" + heading + "\n")
    block = body[start:start + size]
    steers = index.get("steers", "")
    if start < 0 or _digest(block, ids, steers) != index.get("digest"):
        raise CannotPreserve
    quotes, sep, footer = block.partition("\n\n" + _LEAN_RECOVERY_HEADING + "\n")
    parts = quotes.removesuffix("\n\n" + _PRECEDENCE).split("\n\n")[2:]
    if len(parts) != len(ids):
        raise CannotPreserve
    return [
        _older_quote(part, identity, flag == "1")
        for identity, part, flag in zip(ids, parts, steers or "0" * len(ids))
    ], _redact_compaction_text(sep + footer)


def _archive_suffix(text: str) -> bool:
    # Assembly separately re-lists the original references. Never detach a
    # partial match, a quoted example, or prose that merely ends in a path.
    from tools.results import ARCHIVE_LIST_HEADING, ARCHIVE_POINTER_SEP, has_archive_pointer

    prefix = "\n\n" + ARCHIVE_LIST_HEADING + "\n- "
    if not text.startswith(prefix):
        return False
    paths = text[len(prefix):].split("\n- ")
    return all(
        "\n" not in path and has_archive_pointer(ARCHIVE_POINTER_SEP + (
            "/" + path if path.startswith("cache/pruned/") else path
        )) for path in paths
    )


def _legacy_history(body: str, session_id: str) -> tuple[list[Quote], str]:
    # A heading alone proves nothing. Keep the ambiguous suffix as one excerpt,
    # except for a complete unquoted copy of the same session's generated footer.
    starts = [body.index(h) for h in (_LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING) if h in body]
    if not starts:
        return [], ""
    fragment = body[min(starts):].rstrip()
    before, sep, rest = ("\n\n" + fragment).rpartition("\n\n" + _LEAN_RECOVERY_HEADING + "\n")
    footer, newline, after = rest.partition("\n")
    count = re.match(r"The (\d{1,12}) compacted", footer)
    if count and sep + footer in body and sep + footer == _build_recovery_footer(session_id, int(count[1])):
        if not newline or _archive_suffix(newline + after):
            fragment = before.strip("\n").removeprefix(_LEAN_USER_MESSAGES_HEADING + "\n")
    if not fragment:
        return [], ""
    return [Quote(_LEGACY + "\n" + _redact_compaction_text(fragment), "-", True)], ""


def _read_carrier(row: dict, session_id: str) -> tuple[list[Quote], str]:
    """Read only the summary interval, never the live words either side of a merge."""
    raw = turns._content_text_for_contains(row.get("content"))
    if (
        raw.count(turns._SUMMARY_END_MARKER) > 1
        or raw.count(turns._MERGED_SUMMARY_DELIMITER) > 1
    ):
        raise CannotPreserve
    prior, split, body = raw.partition(turns._MERGED_SUMMARY_DELIMITER)
    if split and not prior.startswith(turns._MERGED_PRIOR_CONTEXT_HEADER):
        raise CannotPreserve
    body = (body if split else prior).partition(turns._SUMMARY_END_MARKER)[0]
    metadata = row.get("display_metadata")
    if isinstance(metadata, dict) and _INDEX in metadata:
        if not isinstance(metadata[_INDEX], dict):
            raise CannotPreserve
        return _indexed_history(body, metadata[_INDEX])
    if _BEGIN not in body and _END not in body:
        return _legacy_history(body, session_id)
    if (
        body.count(_BEGIN) != 1
        or body.count(_END) != 1
        or body.index(_BEGIN) >= body.index(_END)
    ):
        raise CannotPreserve
    frame = body.partition(_BEGIN)[2].partition(_END)[0].strip("\n")
    quotes, _, recovery = ("\n\n" + frame).partition(
        "\n\n" + _LEAN_RECOVERY_HEADING + "\n"
    )
    quotes = quotes.lstrip("\n")
    if recovery:
        recovery = _redact_compaction_text(
            "\n\n" + _LEAN_RECOVERY_HEADING + "\n" + recovery
        )
    if not quotes:
        return [], recovery
    blocks = quotes.rstrip("\n").split("\n\n")
    if blocks[0] != _LEAN_USER_MESSAGES_HEADING or blocks[-1] != _NOTE:
        raise CannotPreserve
    return [_older_quote(block) for block in blocks[1:-1]], recovery


def _recent(rows: list[dict], exclude: set[int]):
    spoken: set[str] = set()
    for row in reversed(rows):
        if id(row) in exclude:
            continue
        text = _words(row)
        if not text.strip():
            continue
        text = voice_transcripts.user_row_content(
            row,
            text,
            quoted_lines=spoken,
            budget=_LEAN_USER_MESSAGES_BUDGET_CHARS,
        )
        words = _redact_compaction_text(text)
        uid = turns.message_uid_or_none(row)
        identity = hashlib.sha256(uid.encode()).hexdigest()[:24] if uid else "-"
        yield Quote(
            words, identity, is_before_summary(row),
            row.get("display_kind") == turns.STEER_DISPLAY_KIND,
        )
        spoken.update(text.splitlines())


def _groups(quotes):
    """Newest first: a steer belongs to the next older ask, even across a summary cut."""
    seen = set()
    group = []
    for quote in quotes:
        if quote.identity != "-" and quote.identity in seen:
            continue
        seen.add(quote.identity)
        group.append(quote)
        if not quote.steer:
            yield group
            group = []
    if group:
        yield group


def _select(rows: list[dict], prior: list[Quote], exclude: set[int]) -> list[Quote]:
    """Reserve the newest task and newest corrected task before optional history."""
    recent, opening = [], []
    for quote in _recent(rows, exclude):
        if any(token in quote.words for token in (turns._SUMMARY_END_MARKER, turns._MERGED_SUMMARY_DELIMITER)):
            raise CannotPreserve
        (opening if quote.old else recent).append(quote)
    groups = list(_groups(recent + prior + opening))
    sizes = [sum(len(q.render()) + 2 for q in group) for group in groups]
    required = {i for i, group in enumerate(groups) if any(q.words.startswith(_LEGACY_PREFIX) for q in group)}
    if groups:
        required.add(0)
    # Keep the previous minimum (the newest carried group), even if no
    # corrections were recorded. An older index may not know its steers.
    corrected = next((i for i, group in enumerate(groups) if group[0].steer), None)
    if corrected is not None:
        required.add(corrected)
    if prior:
        required.update(i for i, group in enumerate(groups) if any(q is prior[0] for q in group))
    remaining = _LEAN_USER_MESSAGES_BUDGET_CHARS - sum(sizes[i] for i in required)
    if remaining < 0:
        raise CannotPreserve
    # Keep shorter windows economical without charging the optional allowance
    # for old evidence that the previous summary already carried.
    optional = sum(len(turns._content_text_for_contains(m.get("content"))) for m in rows) // 4
    selected = []
    for i, group in enumerate(groups):
        size = sizes[i]
        if i not in required:
            if size > remaining or (not group[0].old and len(selected) >= 3 and size > optional):
                continue
            remaining -= size
        if not group[0].old:
            optional -= size
        selected.extend(group)
    return selected


def _history_parts(rows: list[dict], session_id: str, carriers=(), exclude=(), *, searchable=True) -> tuple[list[Quote], str]:
    """Render only historical evidence. Input carriers are newest first, from this transcript."""
    prior = []
    recovery = _redact_compaction_text(_build_recovery_footer(session_id, len(rows))) if searchable else ""
    for row in carriers:
        older, pointer = _read_carrier(row, session_id)
        prior.extend(older)
        if not searchable:
            continue  # Recognize a prior footer even when the tool is now unavailable.
        for footer in pointer.split("\n\n" + _LEAN_RECOVERY_HEADING + "\n"):
            if not footer:
                continue
            # A rotated session still needs the old search target. Only the
            # number of compacted messages changes within the same session.
            target = footer.partition("session_search(")[2]
            if not target:
                raise CannotPreserve
            if target not in recovery:
                recovery += "\n\n" + _LEAN_RECOVERY_HEADING + "\n" + footer
    if len(recovery) > 2_000:
        raise CannotPreserve
    quotes = _select(rows, prior, {id(row) for row in exclude})
    return quotes, recovery


def render_history(rows: list[dict], session_id: str, carriers=(), exclude=()) -> str:
    """Local draft only. Assembly always rebuilds the visible block from current rows."""
    quotes, recovery = _history_parts(rows, session_id, carriers, exclude)
    if not quotes and not recovery:
        return ""
    parts = [_BEGIN]
    if quotes:
        parts.append(_LEAN_USER_MESSAGES_HEADING)
        parts.extend(q.render() for q in quotes)
        parts.append(_NOTE)
    return "\n\n" + "\n\n".join(parts) + recovery + "\n\n" + _END


@dataclass(frozen=True)
class HistoryPlan:
    block: str = ""
    live: tuple[str, ...] = ()
    identities: tuple[str, ...] = ()
    steers: str = ""

    def prose(self, compressor, draft: str, rows: list[dict]) -> str:
        """Drop only the generated leading snapshot of a request already carried whole."""
        # Only the draft has the local frame. Never treat arbitrary headings in
        # a fallback transcript as its end, or split inside a user's literal.
        prefix, marker, _ = draft.rpartition("\n\n" + _BEGIN + "\n")
        prose = prefix.rstrip() if marker and draft.endswith(_END) else draft
        latest = next((r for r in reversed(rows) if not is_before_summary(r) and _words(r)), None)
        if not latest:
            return prose
        words = _redact_compaction_text(_words(latest))
        first = self.block.split("\n\n", 3)
        units = _request_units(compressor._turn_request_text(latest))
        live = units and all(unit in self.live for unit in units)
        if not live and (len(first) < 3 or first[2] != Quote(words, "-").render(local=False)):
            return prose
        snapshot = compressor._latest_user_task_snapshot([latest])
        prefix = turns.SUMMARY_PREFIX + "\n"
        section = f"{prefix}{turns.HISTORICAL_TASK_HEADING}\n{snapshot}\n\n"
        if snapshot and prose.startswith(section):
            return prefix + prose[len(section):]
        return prose

    def verify(self, compressor, rows: list[dict]) -> None:
        if not self.block and not self.live:
            return
        for i, row in enumerate(rows):
            if not row.get(turns.COMPRESSED_SUMMARY_METADATA_KEY):
                continue
            model = compressor._row_model_text(row)
            stored = turns._content_text_for_contains(row.get("content"))
            for text in (stored, model):
                if (
                    text.count(turns._SUMMARY_END_MARKER) != 1
                    or self.block not in text.partition(turns._SUMMARY_END_MARKER)[0]
                ):
                    raise CannotPreserve
            if self.live and not set(self.live).issubset(
                compressor._requests_after_summary(rows, i)
            ):
                raise CannotPreserve
            if self.block:
                # The same metadata channel as data-use survives SQLite, but never goes
                # into content, native replay sidecars or the auxiliary model's prompt.
                ids = list(self.identities)
                row["display_metadata"] = {
                    **(row.get("display_metadata") or {}),
                    _INDEX: {"size": len(self.block), "ids": ids, "steers": self.steers,
                             "digest": _digest(self.block, ids, self.steers)},
                }
            return
        raise CannotPreserve


def plan_history(compressor, messages: list[dict], scan) -> HistoryPlan:
    if getattr(compressor, "tail_mode", "lean") != "lean":
        return HistoryPlan()
    carriers = [messages[i] for i in sorted(scan.summary_indices, reverse=True)]
    inflight = compressor._find_inflight_user_task(messages)
    turn = compressor._find_inflight_turn_requests(messages, inflight)
    sources = turn.sources if turn else [inflight] if inflight else []
    # The summarizer also builds a provisional block for prepared
    # passes. Refuse unrepresentable inputs before either path calls the model.
    if sources:
        _select(scan.turns_to_summarize, [], set())
    # Only omit the exact source row being restated. Never suppress another
    # message with matching words. Check the live side of END after assembly.
    source_ids = {id(row) for row in sources}
    exclude = [row for row in scan.turns_to_summarize if id(row) in source_ids]
    units = tuple(
        unit
        for row in exclude
        for unit in _request_units(compressor._turn_request_text(row))
    )
    if carriers and scan.unwrapped_latest is not None and id(carriers[0]) in source_ids:
        exclude.append(scan.unwrapped_latest)
        units += tuple(_request_units(compressor._turn_request_text(carriers[0])))
    quotes, recovery = _history_parts(
        scan.turns_to_summarize,
        getattr(compressor, "_session_id", "") or "",
        carriers,
        exclude,
        searchable=compressor._session_search_available(),
    )
    parts = []
    if quotes:
        parts.append(_LEAN_USER_MESSAGES_HEADING)
        parts.extend(q.render(local=False) for q in quotes)
        if any(q.old for q in quotes):
            parts.append(_PRECEDENCE)
    block = "".join("\n\n" + part for part in parts) + recovery
    steers = "".join("1" if q.steer else "0" for q in quotes)
    return HistoryPlan(block, units, tuple(q.identity for q in quotes), steers)
