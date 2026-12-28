"""Loss-aware projection of local handoffs across a Responses checkpoint."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from session_rules import turns
from session_rules.checkpoints import newest_checkpoint_carrier
from session_rules.display_kinds import PRODUCER_NOTICE_DISPLAY_KINDS
from session_rules.user_provenance import row_provenance_tag


class ReplayBlocked(ValueError):
    """Stop before I/O. Rebuild from canonical rows and reprice before retrying."""


class ReplayOverflow(ReplayBlocked):
    """Re-evaluate the original transcript for local compression under its lease."""


_CHRONICLE = frozenset({
    "## Detailed Session Log (oldest first)", "## Completed Actions", "## Last Dropped Turns",
    "## Resolved Questions", "## Previous Summary Snapshot",
})
_HEADING = re.compile(r"(?m)^## [^\n]*")


def _regions(text: str) -> list[tuple[int, str]]:
    """Only reduce prose *inside* an unambiguous handoff. Zero means indivisible.

    Markdown is not evidence of a request. A possible history heading only ever
    increases protection: keep everything from there, including archive links,
    the end boundary and any live suffix. Never parse headings inside a quote.
    """
    from tools.results import ARCHIVE_LIST_HEADING
    from agent.compaction.continuity import _BEGIN, _END
    from agent.compaction.skills import _LEAN_RECOVERY_HEADING, _LEAN_USER_MESSAGES_HEADING

    delimiter = turns._MERGED_SUMMARY_DELIMITER
    end = turns._SUMMARY_END_MARKER
    if text.count(end) != 1 or text.count(delimiter) > 1:
        raise ReplayBlocked("ambiguous handoff boundary")
    prior, split, rest = text.partition(delimiter)
    if split and not prior.lstrip().startswith(turns._MERGED_PRIOR_CONTEXT_HEADER):
        raise ReplayBlocked("ambiguous prior context")
    summary = (rest if split else prior).lstrip()
    prefixes = (turns.SUMMARY_PREFIX, *turns._HISTORICAL_SUMMARY_PREFIXES, turns.LEGACY_SUMMARY_PREFIX)
    prefix = next((p for p in prefixes if summary.startswith(p)), None)
    if prefix is None or end not in summary:
        raise ReplayBlocked("unknown handoff frame")
    start = len(text) - len(summary) + len(prefix)
    markers = (ARCHIVE_LIST_HEADING, _BEGIN, _END, _LEAN_USER_MESSAGES_HEADING, _LEAN_RECOVERY_HEADING,
               "## Skill Safety Rule", "## Pruned Skills", "[SKILL_PRUNED", end)
    stop = min(text.index(m, start) for m in markers if m in text[start:])
    regions = [(0, text[:start])]
    level = 2
    for match in _HEADING.finditer(text, start, stop):
        regions.append((level, text[start:match.start()]))
        heading = match.group()
        regions.append((0, heading))
        level = 1 if heading.strip() in _CHRONICLE else 0
        start = match.end()
    return [*regions, (level, text[start:stop]), (0, text[stop:])]


def _shorten(chunk: str, fraction: int) -> str:
    # Keep both ends of ordinary prose; a chronology favours recent entries.
    keep = len(chunk) * fraction // 1024
    omitted = len(chunk) - keep
    if omitted < 64:
        return chunk
    left = keep // 4
    return chunk[:left] + f"\n[... {omitted} chars omitted here ...]\n" + chunk[left + omitted:]


def fit_handoff(text: str, budget: int, *, wire_fits: Callable[[str], bool] | None = None) -> str:
    """Spend remaining room on prose, then history logs, never on a cut quote."""
    from agent.model_metadata import estimate_tokens_rough

    def fits(value: str) -> bool:
        return estimate_tokens_rough(value) <= budget and (wire_fits is None or wire_fits(value))

    if fits(text):
        return text
    regions = _regions(text)
    for priority in (1, 2):
        def render(fraction: int) -> str:
            return "".join(_shorten(value, fraction) if rank == priority else value
                           for rank, value in regions)

        best = render(0)
        if not fits(best):
            regions = [(0, _shorten(value, 0)) if rank == priority else (rank, value)
                       for rank, value in regions]
            continue
        low, high = 0, 1024
        while low + 1 < high:
            mid = (low + high) // 2
            candidate = render(mid)
            if fits(candidate):
                low, best = mid, candidate
            else:
                high = mid
        return best
    raise ReplayOverflow("protected handoff exceeds replay budget")


class ReferenceOnly(ReplayBlocked):
    """No actionable turn survives. Skip, rather than activate a historical question."""


@dataclass(frozen=True)
class ReplayBudget:
    """Input allowance after fixed instructions, schemas, output and opaque-state reserve."""

    available: int
    summary: int
    users: int
    typed: bool = False
    borrow: bool = False

    @classmethod
    def for_request(cls, params: dict, instructions: str, tools: list | None) -> ReplayBudget:
        from agent.compaction.modes.native import RETAINED_SUMMARY_TOKEN_BUDGET, RETAINED_USER_MESSAGE_TOKEN_BUDGET
        from agent.model_metadata import estimate_tokens_rough

        overrides = params.get("request_overrides") or {}
        schemas = overrides.get("tools", tools)
        fixed = estimate_tokens_rough(overrides.get("instructions", instructions))
        if schemas:
            fixed += estimate_tokens_rough(json.dumps(schemas, ensure_ascii=False, default=str))
        window = params.get("context_length")
        known = type(window) is int and window > 0
        if not known:
            window = 128_000
        output = max([4096] + [v for v in (params.get("max_tokens"), overrides.get("max_output_tokens"))
                               if type(v) is int])
        # Transcript anchors do not identify a route + replay projection. Never
        # expand on their strength or price opaque checkpoint bytes as tokens.
        available = max(0, window - window // 4 - 1024 - output - fixed)
        return cls(available, min(RETAINED_SUMMARY_TOKEN_BUDGET,
                                  params.get("retained_summary_token_budget", RETAINED_SUMMARY_TOKEN_BUDGET)),
                   min(RETAINED_USER_MESSAGE_TOKEN_BUDGET,
                       params.get("retained_user_token_budget", RETAINED_USER_MESSAGE_TOKEN_BUDGET)),
                   params.get("is_codex_backend") is True,
                   known and available >= RETAINED_USER_MESSAGE_TOKEN_BUDGET
                   and "retained_summary_token_budget" not in params)


def request_budget(active: bool, rows: list[dict], params: dict, instructions: str, tools: list | None) -> ReplayBudget | None:
    if not active or not has_checkpoint(rows):
        return None
    return ReplayBudget.for_request(params, instructions, tools)


def has_checkpoint(rows: list[dict]) -> bool:
    return newest_checkpoint_carrier(rows, "codex_reasoning_items") >= 0


def resumes_parent(row: dict) -> bool:
    metadata = row.get("display_metadata") or {}
    if not isinstance(metadata, dict) or metadata.get("notification_category") == "diagnostic":
        return False
    return row.get("display_kind") in PRODUCER_NOTICE_DISPLAY_KINDS or metadata.get("completion_resumes_parent") is True


def mark_replay_source(copy: dict, source: dict, index: int, root: int, replay: bool) -> None:
    """Local conversion only: neither the Responses items nor stored rows carry this tag."""
    from agent.compaction._scaffolding import is_user_role_scaffolding

    if index > root:
        copy["_turn_continuation"] = True
    if not replay:
        return
    if carrier(source):
        copy["_replay_source"] = "live_carrier" if index == root and _live_suffix(source) else "carrier"
    elif index < root or (index > root and source.get("display_kind") != turns.STEER_DISPLAY_KIND):
        copy["_replay_source"] = "history"
    elif index == root and resumes_parent(source):
        copy["_replay_source"] = "continuation"
    elif row_provenance_tag(source) == "user":
        copy["_replay_source"] = "current"
    else:
        provenance = turns.user_row_provenance(source, for_task=True)
        synthetic = provenance.is_synthetic or is_user_role_scaffolding(source)
        copy["_replay_source"] = "notice" if synthetic else "current"


def _live_suffix(source: dict) -> bool:
    if not source.get(turns.COMPRESSED_SUMMARY_METADATA_KEY) or row_provenance_tag(source) == "notice":
        return False
    text = turns._content_text_for_contains(source.get("content"))
    if text.count(turns._SUMMARY_END_MARKER) != 1:
        return False
    tail = text.partition(turns._SUMMARY_END_MARKER)[2].strip()
    return bool(tail) and not turns.user_row_provenance({"role": "user", "content": tail}, for_task=True).is_synthetic


def carrier(row: dict) -> bool:
    if not isinstance(row, dict):
        return False
    if "_replay_source" in row:
        return row["_replay_source"] in ("carrier", "live_carrier")
    if row.get(turns.COMPRESSED_SUMMARY_METADATA_KEY):
        return True
    if row.get("role") == "user" and row_provenance_tag(row) != "legacy":
        return False
    return turns.is_compaction_summary_message(row)


def _has_action(rows: list[dict], last: int) -> bool:
    from agent.compaction._scaffolding import is_user_role_scaffolding
    from agent.compaction.assembly import _closes_turn

    for index in reversed(range(len(rows))):
        row = rows[index]
        role = row.get("role")
        if carrier(row):
            if "_replay_source" in row:
                return row["_replay_source"] == "live_carrier" and _live_suffix(row)
            return role == "user" and turns.carrier_restates_inflight_request(row)
        if role == "tool" or row.get("tool_calls"):
            # A tool result before the checkpoint disappears from the wire.
            return index > last
        if role == "assistant" and _closes_turn(row):
            return False
        if role == "user" and "_replay_source" in row:
            if row["_replay_source"] in ("current", "continuation"):
                return bool(row.get("content"))
            continue
        if role != "user" or row.get("_turn_continuation"):
            continue
        if row_provenance_tag(row) == "user" or resumes_parent(row):
            return bool(row.get("content"))
        if is_user_role_scaffolding(row):
            continue
        source = turns.user_row_provenance(row, for_task=True)
        if not source.is_synthetic and (source.human_text.strip() or isinstance(row.get("content"), list)):
            return True
    return False


def _handoff_message(source: dict) -> dict:
    content = source.get("content")
    if isinstance(content, list):
        if len(content) != 1 or not isinstance(content[0], dict) or not isinstance(content[0].get("text"), str):
            raise ReplayBlocked("multipart handoff requires local recovery")
        content = content[0]["text"]
    if not isinstance(content, str) or not content.strip():
        raise ReplayBlocked("missing handoff")
    return {"type": "message", "role": "user" if source.get("role") == "user" else "assistant", "content": content}


def _partition(items: list[dict], sources: list[dict], first: int, last: int):
    """A single assistant source may emit items before, inside and after the run."""
    prefix, post = [], []
    seen = set()
    carriers = {id(row) for row in sources[:last + 1] if carrier(row)}
    for i, (item, row) in enumerate(zip(items, sources)):
        if id(row) in carriers:
            if id(row) not in seen:
                prefix.append((_handoff_message(row), row))
                seen.add(id(row))
            if item.get("type") == "message":
                continue  # exact replay can be stale even when it contains an END marker
        elif i < first and item.get("role") == "user":
            prefix.append((item, row))
        if i > last:
            post.append(item)
    return prefix, post


def _check_pairs(items: list[dict], first: int, last: int) -> None:
    before = {item.get("call_id") for item in items[:first] if item.get("type") == "function_call"}
    if any(i.get("type") == "function_call_output" and i.get("call_id") in before for i in items[last + 1:]):
        raise ReplayBlocked("checkpoint splits a tool exchange")


def _fit_item(item: dict, row: dict, budget: int, room: int, *, direct: bool, typed: bool) -> dict:
    from agent.model_metadata import estimate_messages_tokens_rough

    def render(value: str) -> dict:
        if direct:
            original = row["content"]
            content = [{**original[0], "text": value}] if isinstance(original, list) else value
            return {**row, "content": content}
        if typed:
            kind = "input_text" if item["role"] == "user" else "output_text"
            return {**item, "content": [{"type": kind, "text": value}]}
        return {**item, "content": value}

    def fits(value: str) -> bool:
        return estimate_messages_tokens_rough([render(value)]) <= room

    return render(fit_handoff(item["content"], budget, wire_fits=fits))


def _handoffs(prefix: list, latest: int, budget: ReplayBudget, room: int, *, direct: bool) -> dict[int, dict]:
    """Reserve older protected evidence first; never use it instead of the latest handoff."""
    from agent.model_metadata import estimate_messages_tokens_rough as price, estimate_tokens_rough

    remaining = budget.summary
    seen = set()
    indices = []
    for i in range(latest, -1, -1):
        item, row = prefix[i]
        if carrier(row) and item["content"] not in seen:
            text = item["content"]
            if not seen or _protected_older(text):
                indices.append(i)
                seen.add(text)
    keep = {}
    for i in reversed(indices):
        item, row = prefix[i]
        if i != latest:
            # A previous history frame may have its own log. Only carry its
            # mandatory regions; the latest account owns the narrative budget.
            text = "".join(_shorten(value, 0) if rank else value for rank, value in _regions(item["content"]))
            item = {**item, "content": text}
        try:
            keep[i] = _fit_item(item, row, remaining, room, direct=direct, typed=budget.typed)
        except ReplayOverflow:
            if not budget.borrow:
                raise
            # Borrow only for indivisible evidence, never to enlarge a log.
            minimum = "".join(_shorten(value, 0) if rank else value
                              for rank, value in _regions(item["content"]))
            keep[i] = _fit_item({**item, "content": minimum}, row, room, room,
                                direct=direct, typed=budget.typed)
        content = keep[i]["content"]
        remaining -= estimate_tokens_rough(content[0]["text"] if isinstance(content, list) else content)
        room -= price([keep[i]])
    return keep


def _required_start(prefix: list, latest: int, sources: list[dict], last: int) -> int:
    marked = [i for i, (_, row) in enumerate(prefix) if row.get("_replay_source") in ("current", "continuation")]
    if latest >= 0:
        return min(latest + 1, marked[0]) if marked else latest + 1
    if marked:
        return marked[0]
    # Without a handoff, keep the current request and its steers together.
    # A completed turn must not make a new request exceed the window.
    if any(row.get("role") == "user" and not turns.user_row_provenance(row, for_task=True).is_synthetic
           for row in sources[last + 1:]):
        return len(prefix)
    for i in reversed(range(len(prefix))):
        _, row = prefix[i]
        if row.get("display_kind") != turns.STEER_DISPLAY_KIND and not turns.user_row_provenance(row, for_task=True).is_synthetic:
            return i
    return 0


def project(items: list[dict], sources: list[dict], first: int, last: int, budget: ReplayBudget,
            *, check_action: bool) -> list[dict]:
    """Reserve the tail and live rows before fitting history. Never partially admit a user row."""
    from agent.model_metadata import estimate_messages_tokens_rough as price

    _check_pairs(items, first, last)
    prefix, post = _partition(items, sources, first, last)
    checkpoint = items[first:last + 1]
    room = min(64_000, budget.available - price(checkpoint + post))
    latest = max((i for i, (_, row) in enumerate(prefix) if carrier(row)), default=-1)
    if check_action and (latest >= 0 or any(row.get("role") == "user" for row in sources[last + 1:])):
        if not _has_action(sources, last):
            raise ReferenceOnly("reference-only checkpoint replay")
    keep = {}
    users = budget.users
    start = _required_start(prefix, latest, sources, last)
    for i in range(start, len(prefix)):
        item, row = prefix[i]
        if carrier(row):
            continue  # priced by _handoffs, not twice against the user budget
        cost = price([item])
        if cost > min(room, users):
            raise ReplayOverflow("user turn exceeds replay budget")
        keep[i] = item
        room -= cost
        users -= cost
    try:
        summaries = _handoffs(prefix, latest, budget, room, direct=sources is items)
    except ReplayOverflow:
        # Preserve the standalone helper's whole-or-drop contract for an
        # isolated prose note only. Production always supplies source rows.
        if sources is items and len(prefix) == 1 and not _protected_older(prefix[0][0]["content"]) and post:
            return checkpoint + post
        raise
    room -= price(list(summaries.values()))
    keep.update(summaries)
    for i in reversed(range(start)):
        item, row = prefix[i]
        if carrier(row):
            continue
        cost = price([item])
        if cost > min(users, room):
            break
        keep[i] = item
        users -= cost
        room -= cost
    result = checkpoint + [keep[i] for i in sorted(keep)] + post
    if room < 0 or price(result) > budget.available:
        raise ReplayOverflow("checkpoint exceeds request budget")
    return result


def _protected_older(text: str) -> bool:
    from agent.compaction.continuity import has_history
    from tools.results import ARCHIVE_LIST_HEADING

    return (has_history(text) or ARCHIVE_LIST_HEADING in text or "[SKILL_PRUNED" in text
            or turns._MERGED_SUMMARY_DELIMITER in text or bool(text.partition(turns._SUMMARY_END_MARKER)[2].strip()))
