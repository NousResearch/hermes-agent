"""Ledger primitives for the grounded-citations skill.

Storage (atomic JSON file under an OS-held lock), source identity, the
Sources block renderer and draft verification.  ``sources.py`` is the CLI over
these; ``citation_reports.py`` builds report-scoped ledgers on top of them.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import citation_provenance as provenance

if os.name == "nt":
    import msvcrt
else:
    import fcntl

SCHEMA_VERSION = 1

# A citation marker in prose: [12].  Markdown links ([text](url)) and
# reference-style labels are excluded by requiring digits only and no
# following "(" or ":".
CITE_RE = re.compile(r"\[(\d{1,4})\](?![(:])")
_SOURCES_HEADER_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:\*\*)?sources:?(?:\*\*)?\s*$", re.IGNORECASE)
_SOURCE_LINE_RE = re.compile(r"^\s*\[(\d{1,4})\]\s*[-–:]?\s*(\S+)")
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>)\]}]+")
_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
# Explicit declaration that a claim comes from model knowledge, not a source.
_UNVERIFIED_RE = re.compile(r"\[unverified\]", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Ledger I/O
# ---------------------------------------------------------------------------


def normalize_url(url: str) -> str:
    """Canonicalize a URL for ledger identity.

    Strips the fragment and a trailing slash so ``/page``, ``/page/`` and
    ``/page#section`` are one source.  Query strings are significant and are
    kept — they usually select different content.
    """
    u = (url or "").strip()
    if "#" in u:
        u = u.split("#", 1)[0]
    stripped = u.rstrip("/")
    return stripped or u


def load_ledger(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": SCHEMA_VERSION, "sources": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise SystemExit(f"error: ledger at {path} is unreadable ({exc}); run `reset` to start over")
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise SystemExit(f"error: ledger at {path} has an unexpected shape; run `reset`")
    return data


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` with ``text`` in one step; a failure leaves it untouched."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_ledger(path: Path, data: dict[str, Any]) -> None:
    write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


class LedgerLock:
    """Lock a stable sibling, not the JSON inode replaced by atomic writes.

    The kernel releases the lock on close or process death. Never unlink the
    sibling: a waiter may already have it open, and a time limit cannot prove
    a slow writer is dead.
    """

    def __init__(self, path: Path) -> None:
        self.lock_path = path.with_suffix(path.suffix + ".lock")

    def __enter__(self) -> LedgerLock:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(self.lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == "nt":
                # Lock the first byte, even beyond EOF. On contention Windows
                # retries for ten seconds and then fails closed.
                msvcrt.locking(self.fd, msvcrt.LK_LOCK, 1)
            else:
                fcntl.flock(self.fd, fcntl.LOCK_EX)
        except BaseException:
            os.close(self.fd)
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        os.close(self.fd)


def by_url(sources: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {s["url"]: s for s in sources}


def add_sources(
    path: Path,
    urls: Iterable[str],
    title: str | None = None,
    accessed: str | None = None,
) -> list[dict[str, Any]]:
    """Register urls, returning their ledger entries (existing or new)."""
    urls = [u for u in (str(u).strip() for u in urls) if u]
    if not urls:
        return []
    with LedgerLock(path):
        data = load_ledger(path)
        sources = data["sources"]
        index = by_url(sources)
        out: list[dict[str, Any]] = []
        changed = False
        for raw in urls:
            key = normalize_url(raw)
            existing = index.get(key)
            if existing is not None:
                if title and not existing.get("title"):
                    existing["title"] = title
                    changed = True
                out.append(existing)
                continue
            entry = {
                "id": len(sources) + 1,
                "url": key,
                "title": (title or "").strip(),
                "accessed": accessed or time.strftime("%Y-%m-%d"),
            }
            sources.append(entry)
            index[key] = entry
            out.append(entry)
            changed = True
        if changed:
            save_ledger(path, data)
    return out


def update_entries(path: Path, mutate: Callable[[dict[str, Any]], Any]) -> Any:
    """Load, mutate and save the ledger under its lock; returns mutate's value."""
    with LedgerLock(path):
        data = load_ledger(path)
        result = mutate(data)
        save_ledger(path, data)
    return result


def entry_by_id(data: dict[str, Any], sid: int) -> dict[str, Any]:
    entry = next((s for s in data["sources"] if s["id"] == sid), None)
    if entry is None:
        raise SystemExit(f"error: no source [{sid}] in the ledger")
    return entry


def record_reads(path: Path, events: Iterable[tuple[str, str, str]], via: str) -> None:
    def mutate(data: dict[str, Any]) -> None:
        index = by_url(data["sources"])
        for url, state, note in events:
            entry = index.get(normalize_url(url))
            if entry is not None:
                provenance.record_read(entry, state, via=via, note=note, note_kind="tool")

    update_entries(path, mutate)


# ---------------------------------------------------------------------------
# Verbatim matching
# ---------------------------------------------------------------------------


def normalize_ws(text: str) -> str:
    """Collapse all whitespace runs to single spaces for verbatim matching."""
    return " ".join((text or "").split())


# Markdown artifacts that retrieval tools inject into otherwise-identical prose.
# ``web_extract`` returns markdown, so the most citation-worthy sentences are
# exactly the ones carrying inline links and emphasis around terms:
#   "including _[ERAP1](https://…/erap1/)_, _[IL1A](…)_, have also been…"
# reads identically to the page a human sees.  Matching has to see through that
# markup, or the skill pushes the agent toward weaker evidence fragments.
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:[^()\s]|\([^()]*\))*\)")
_MD_NOISE_RE = re.compile(r"[*_`~]|\\(?=[^\w\s])")


def match_key(text: str) -> str:
    """Canonicalize text for verbatim comparison.

    Whitespace-, case-, and markdown-insensitive: inline links collapse to
    their label, emphasis/code markers and backslash escapes are dropped.  The
    stored quote keeps whatever the caller passed, so the rendered evidence
    block shows clean prose rather than extractor artifacts.
    """
    collapsed = _MD_LINK_RE.sub(r"\1", text or "")
    return normalize_ws(_MD_NOISE_RE.sub("", collapsed)).casefold()


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_sources(
    sources: list[dict[str, Any]],
    style: str = "markdown",
    only: set[int] | None = None,
) -> str:
    picked = [s for s in sources if only is None or s["id"] in only]
    picked.sort(key=lambda s: s["id"])
    if not picked:
        return ""
    lines: list[str] = []
    if style == "bibtex":
        for s in picked:
            key = f"source{s['id']}"
            title = s.get("title") or s["url"]
            lines.append(
                "@misc{{{},\n  title = {{{}}},\n  howpublished = {{\\url{{{}}}}},\n  note = {{Accessed {}}}\n}}".format(key, title, s["url"], s.get("accessed", ""))
            )
        return "\n".join(lines)
    if style == "footnotes":
        for s in picked:
            title = s.get("title")
            suffix = f" — {title}" if title else ""
            lines.append(f"[^{s['id']}]: {s['url']}{suffix}")
        return "\n".join(lines)
    header = "Sources:" if style == "plain" else "## Sources"
    lines.append(header)
    if style != "plain":
        lines.append("")
    for s in picked:
        title = s.get("title")
        suffix = f" — {title}" if title else ""
        if s.get("kind") == "private":
            suffix += " (private input)"
        lines.append(f"[{s['id']}] {s['url']}{suffix}")
        if style == "evidence":
            for q in s.get("quotes", []):
                # Keep the boundary independent of both the count and quoted
                # punctuation. The markers are invisible in rendered Markdown.
                excerpt = str(q.get("text", "")).splitlines() or [""]
                framed = "\n    <!--hermes-evidence-line-->".join(excerpt)
                lines.append(f'    <!--hermes-evidence:{len(excerpt)}--> > "{framed}"')
                lines.append("    <!--/hermes-evidence-->")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Drafts and verification
# ---------------------------------------------------------------------------


def _sources_header_index(lines: list[str]) -> int:
    header_idx = -1
    for i, (line, visible) in enumerate(draft_lines(lines)):
        if visible and _SOURCES_HEADER_RE.match(line):
            header_idx = i
    return header_idx


_QUOTE_PREFIX_RE = re.compile(r"^(?:[ \t]*>)+")


def draft_lines(lines: Iterable[str]) -> Iterable[tuple[str, bool]]:
    """Pair each line with whether it can contain citations, preserving line endings."""
    fence = ""
    fence_depth = 0
    for line in lines:
        prefix = _QUOTE_PREFIX_RE.match(line)
        depth = prefix[0].count(">") if prefix else 0
        if depth < fence_depth:
            fence = ""  # Leaving a blockquote ends even an unclosed fenced block.
        content = line[prefix.end():] if prefix else line
        marker = _FENCE_RE.match(content)
        if fence:
            if (
                depth == fence_depth and marker and marker[1].startswith(fence)
                and not content[marker.end():].strip(" \t\r\n")
            ):
                fence = ""
            yield line, False
        elif marker and (marker[1][0] == "~" or "`" not in content[marker.end():]):
            fence, fence_depth = marker[1], depth
            yield line, False
        else:
            yield line, True


def draft_parts(lines: Iterable[str], *, include_code: bool = True) -> Iterable[tuple[str, str]]:
    """Yield citation-bearing prose followed by literal URL or fenced code."""
    for line, visible in draft_lines(lines):
        if visible:
            yield from provenance.annotation_parts(line)
        elif include_code:
            yield "", line


def split_draft(text: str) -> tuple[str, dict[int, str]]:
    """Split a draft into (prose, sources_block_map).

    The sources block is everything after the last ``Sources`` header; its
    ``[n] url`` lines are parsed out so they aren't counted as prose citations.
    Fenced code blocks are dropped from prose.
    """
    lines = text.splitlines()
    header_idx = _sources_header_index(lines)
    listed: dict[int, str] = {}
    if header_idx >= 0:
        for line in lines[header_idx + 1:]:
            m = _SOURCE_LINE_RE.match(line)
            if m:
                url_match = _URL_IN_TEXT_RE.search(line)
                listed[int(m.group(1))] = url_match.group(0) if url_match else m.group(2)
        body_lines = lines[:header_idx]
    else:
        body_lines = lines
    # Keep URL tokens for sentence coverage, but not their bracketed array keys.
    prose = "".join(
        part + url.replace("[", "%5B")
        for part, url in draft_parts((line + "\n" for line in body_lines), include_code=False)
    )
    return prose.removesuffix("\n"), listed


def strip_sources_block(text: str) -> str:
    """Return the draft with its trailing Sources block removed.

    Everything from the last Sources header onward goes; a draft with no such
    header is returned unchanged.  This is what makes ``render --replace-in``
    idempotent instead of stacking duplicate blocks.
    """
    lines = text.splitlines()
    header_idx = _sources_header_index(lines)
    if header_idx < 0:
        return text
    return "\n".join(lines[:header_idx])


def cited_ids(text: str) -> set[int]:
    prose, _ = split_draft(text)
    return {int(m) for m in CITE_RE.findall(prose)}


def _sentences(prose: str) -> list[str]:
    """Rough sentence split over prose lines, skipping headings and tables."""
    out: list[str] = []
    for line in prose.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("|"):
            continue
        if stripped.startswith(">"):
            stripped = stripped.lstrip("> ").strip()
        for part in re.split(r"(?<=[.!?])\s+", stripped):
            part = part.strip()
            if len(part.split()) >= 4:
                out.append(part)
    return out


def _block_errors(cited_set: set[int], listed: dict[int, str], by_id: dict[int, dict[str, Any]]) -> list[str]:
    errors: list[str] = []
    unknown = sorted(i for i in cited_set if i not in by_id)
    if unknown:
        errors.append(
            "citations not in the ledger (hallucinated or renumbered): "
            + ", ".join(f"[{i}]" for i in unknown)
        )
    if cited_set and not listed:
        errors.append("draft cites sources but has no `Sources:` block — run `render --cited-in`")
    missing_from_block = sorted(cited_set - set(listed)) if listed else []
    if missing_from_block:
        errors.append(
            "cited but absent from the Sources block: "
            + ", ".join(f"[{i}]" for i in missing_from_block)
        )
    for sid, url in sorted(listed.items()):
        entry = by_id.get(sid)
        if entry is None:
            errors.append(f"Sources block lists [{sid}], which is not in the ledger")
            continue
        if normalize_url(url) != entry["url"]:
            errors.append(
                f"Sources block URL for [{sid}] does not match the ledger "
                f"(block: {url} / ledger: {entry['url']}) — re-run `render`"
            )
    return errors


def verify_text(
    text: str,
    sources: list[dict[str, Any]],
    strict: bool = False,
    min_coverage: float | None = None,
    require_evidence: bool = False,
) -> tuple[int, list[str], list[str]]:
    """Return (exit_code, errors, warnings) for a draft's text."""
    prose, listed = split_draft(text)
    by_id = {s["id"]: s for s in sources}
    cited_set = {int(m) for m in CITE_RE.findall(prose)}
    errors = _block_errors(cited_set, listed, by_id)
    warnings: list[str] = []

    extra_in_block = sorted(set(listed) - cited_set)
    if extra_in_block:
        warnings.append(
            "listed in Sources but never cited inline: "
            + ", ".join(f"[{i}]" for i in extra_in_block)
        )

    retired = [i for i in sorted(cited_set) if by_id.get(i, {}).get("retired")]
    if retired:
        errors.append(
            "cites sources the research brief retired (rewrite those sentences): "
            + "; ".join(f"[{i}] revision {by_id[i]['retired']['revision']}, {by_id[i]['retired']['rule']}" for i in retired)
        )

    registered_uncited = sorted(i for i in set(by_id) - cited_set if not by_id[i].get("retired"))
    if registered_uncited:
        warnings.append(
            "registered in the ledger but not cited in this draft: "
            + ", ".join(f"[{i}]" for i in registered_uncited)
        )

    sentences = _sentences(prose)
    cited_sentences = [s for s in sentences if CITE_RE.search(s)]
    unverified_sentences = [s for s in sentences if _UNVERIFIED_RE.search(s)]
    covered = [s for s in sentences if CITE_RE.search(s) or _UNVERIFIED_RE.search(s)]
    coverage = (len(covered) / len(sentences)) if sentences else 0.0
    if min_coverage is not None and sentences and coverage < min_coverage:
        errors.append(
            f"citation coverage {coverage:.0%} is below the required {min_coverage:.0%} "
            f"({len(covered)}/{len(sentences)} sentences cited or marked [unverified])"
        )

    if require_evidence:
        unevidenced = sorted(
            i for i in cited_set if i in by_id and not by_id[i].get("quotes")
        )
        if unevidenced:
            errors.append(
                "cited sources carry no verbatim evidence quote (run `quote` with the "
                "fetched page text): " + ", ".join(f"[{i}]" for i in unevidenced)
            )

    not_read = [i for i in sorted(cited_set) if i in by_id and by_id[i].get("reads") and not provenance.fully_read(by_id[i])]
    if not_read:
        warnings.append(
            "cited but not read in full (" + "; ".join(f"[{i}] {provenance.read_badge(by_id[i])}" for i in not_read)
            + ") — the claim rests on what was actually returned"
        )

    over_cited = [s for s in sentences if len(CITE_RE.findall(s)) > 3]
    if over_cited:
        warnings.append(f"{len(over_cited)} sentence(s) carry more than 3 citations")

    code = 1 if errors else (1 if (strict and warnings) else 0)
    quoted = sum(1 for s in sources if s.get("quotes"))
    stats = (
        f"{len(sentences)} prose sentence(s), {len(covered)} with declared provenance "
        f"({coverage:.0%}) — {len(cited_sentences)} cited, "
        f"{len(unverified_sentences)} marked [unverified] (a sentence may be both); "
        f"{len(cited_set)} distinct source(s) cited, "
        f"{len(by_id)} in ledger ({quoted} with evidence quotes)"
    )
    warnings.insert(0, f"stats: {stats}")
    return code, errors, warnings


def verify_draft(
    draft_path: Path,
    sources: list[dict[str, Any]],
    strict: bool = False,
    min_coverage: float | None = None,
    require_evidence: bool = False,
) -> tuple[int, list[str], list[str]]:
    """Return (exit_code, errors, warnings)."""
    return verify_text(
        draft_path.read_text(encoding="utf-8"), sources,
        strict=strict, min_coverage=min_coverage, require_evidence=require_evidence,
    )
