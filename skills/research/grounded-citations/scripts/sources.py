#!/usr/bin/env python3
"""Citation ledger for grounded answers and documents.

Owns the ``url -> [n]`` mapping used by the ``grounded-citations`` skill.
Ids are assigned at retrieval time and never change, so a draft's ``[3]``
always resolves to the same page.  The model only ever emits integers the
ledger handed it, which is what makes the citations verifiable.

Subcommands
-----------
  reset                            start a clean ledger
  add URL [URL ...]                register source(s), print their ids
  ingest FILE|-                    register every url found in JSON tool output
  quote ID --text T --from FILE|-  attach verbatim supporting evidence to a source
  list                             show the ledger
  render                           render a Sources block
  verify DRAFT                     check a draft's citations against the ledger

Fact-checking is evidence-backed citation: ``quote`` only accepts text that
literally appears in the fetched page text you point it at, ``verify
--evidence`` requires every cited source to carry at least one such quote, and
``render --style evidence`` prints the quotes under each source so the reader
can check the chain themselves.  Claims from model knowledge are declared with
an ``[unverified]`` marker rather than silently blended in.

Provenance (optional, see ``citation_provenance.py``): ``read`` / ``input`` record what
was actually read, ``classify`` / ``origin`` / ``claim`` / ``resolve`` record
evidence classes, shared origins and open disputes, and ``limitations`` /
``receipt`` render reader-safe appendices from them.

Report scope: ``--report DIR`` keeps a report's ledger and private manifest in
``DIR/.citations/``; ``--report DIR --worker NAME`` gives a parallel writer its
own fragment, ``merge`` folds fragments into the report ledger by normalized
source and rewrites worker drafts to the merged ids, and ``publish`` writes one
shareable document.

Ledger path resolution (first wins):
  --ledger PATH
  --report DIR [--worker NAME]
  $HERMES_CITATION_LEDGER
  $HERMES_HOME/cache/citations/ledger.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import citation_provenance as provenance
from _hermes_home import get_hermes_home

SCHEMA_VERSION = 1
_REPORT_DIR = ".citations"
_WORKER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# A citation marker in prose: [12].  Markdown links ([text](url)) and
# reference-style labels are excluded by requiring digits only and no
# following "(" or ":".
_CITE_RE = re.compile(r"\[(\d{1,4})\](?![(:])")
_SOURCES_HEADER_RE = re.compile(r"^\s*(?:#{1,6}\s*)?(?:\*\*)?sources:?(?:\*\*)?\s*$", re.IGNORECASE)
_SOURCE_LINE_RE = re.compile(r"^\s*\[(\d{1,4})\]\s*[-–:]?\s*(\S+)")
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>)\]}]+")
_FENCE_RE = re.compile(r"^\s*(?:```|~~~)")
# Explicit declaration that a claim comes from model knowledge, not a source.
_UNVERIFIED_RE = re.compile(r"\[unverified\]", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Ledger I/O
# ---------------------------------------------------------------------------


def report_store(report: str | Path) -> Path:
    """The private per-report directory holding ledger, manifest and fragments."""
    return Path(report).expanduser() / _REPORT_DIR


def resolve_ledger_path(
    explicit: str | None = None, report: str | None = None, worker: str | None = None
) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if worker and not report:
        raise SystemExit("error: --worker needs --report DIR")
    if report:
        if worker is None:
            return report_store(report) / "ledger.json"
        if not _WORKER_RE.match(worker):
            raise SystemExit("error: --worker takes letters, digits, '.', '_' or '-'")
        return report_store(report) / "fragments" / f"{worker}.json"
    env = os.environ.get("HERMES_CITATION_LEDGER", "").strip()
    if env:
        return Path(env).expanduser()
    return get_hermes_home() / "cache" / "citations" / "ledger.json"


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


def save_ledger(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class _LedgerLock:
    """Best-effort cross-process lock (O_EXCL lockfile, stdlib only).

    Parallel subagents can share one ledger via --ledger; without a lock two
    concurrent ``add`` calls can assign the same id.  Falls through after the
    timeout rather than blocking a task forever — a stale lock must never
    wedge the ledger.
    """

    def __init__(self, path: Path, timeout: float = 5.0) -> None:
        self.lock_path = path.with_suffix(path.suffix + ".lock")
        self.timeout = timeout
        self.fd: int | None = None

    def __enter__(self) -> _LedgerLock:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                self.fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                return self
            except FileExistsError:
                if time.monotonic() >= deadline:
                    # Assume a stale lock from a crashed run.
                    try:
                        self.lock_path.unlink()
                    except OSError:
                        return self
                    continue
                time.sleep(0.05)

    def __exit__(self, *_exc: object) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
        try:
            self.lock_path.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Core operations
# ---------------------------------------------------------------------------


def _by_url(sources: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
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
    with _LedgerLock(path):
        data = load_ledger(path)
        sources = data["sources"]
        index = _by_url(sources)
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


def urls_from_json(payload: Any) -> list[tuple[str, str]]:
    """Walk arbitrary JSON tool output collecting (url, title) pairs.

    Handles web_search (``data.web[]``), web_extract (``results[]``) and any
    other nesting, in document order, deduped.
    """
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            url = node.get("url") or node.get("link") or node.get("source_url")
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                key = normalize_url(url)
                if key not in seen:
                    seen.add(key)
                    raw_title = node.get("title") or node.get("name") or ""
                    found.append((url, raw_title if isinstance(raw_title, str) else ""))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return found


def read_events_from_json(payload: Any) -> list[tuple[str, str, str]]:
    """(url, state, note) for each result entry whose shape says what was read.

    A ``web_extract`` entry carries ``content`` or ``error``; a ``web_search``
    entry carries a ``description`` snippet.  Other JSON yields no events, so
    ingesting unknown tool output never claims a read.
    """
    events: list[tuple[str, str, str]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            url = node.get("url") or node.get("link") or node.get("source_url")
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                if any(k in node for k in ("content", "error", "description", "snippet")):
                    state, note = provenance.classify_tool_entry(node)
                    events.append((url, state, note))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return events


def update_entries(path: Path, mutate: Callable[[dict[str, Any]], Any]) -> Any:
    """Load, mutate and save the ledger under its lock; returns mutate's value."""
    with _LedgerLock(path):
        data = load_ledger(path)
        result = mutate(data)
        save_ledger(path, data)
    return result


def _entry(data: dict[str, Any], sid: int) -> dict[str, Any]:
    entry = next((s for s in data["sources"] if s["id"] == sid), None)
    if entry is None:
        raise SystemExit(f"error: no source [{sid}] in the ledger")
    return entry


def record_reads(path: Path, events: Iterable[tuple[str, str, str]], via: str) -> None:
    def mutate(data: dict[str, Any]) -> None:
        index = _by_url(data["sources"])
        for url, state, note in events:
            entry = index.get(normalize_url(url))
            if entry is not None:
                provenance.record_read(entry, state, via=via, note=note)

    update_entries(path, mutate)


def add_private_input(path: Path, file_path: str, alias: str, state: str, via: str) -> dict[str, Any]:
    """Register a local input under a reader-facing alias; the path stays in the ledger only."""
    alias = " ".join((alias or "").split())
    if not alias:
        raise SystemExit("error: a private input needs --alias, the name readers will see")
    key = provenance.private_key(file_path)
    entry = add_sources(path, [key], title=alias)[0]

    def mutate(data: dict[str, Any]) -> dict[str, Any]:
        stored = _entry(data, entry["id"])
        stored.update(kind="private", alias=alias, path=str(Path(file_path).expanduser().resolve()))
        provenance.record_read(stored, state, via=via)
        return stored

    return update_entries(path, mutate)


# ---------------------------------------------------------------------------
# Evidence quotes (fact-checking)
# ---------------------------------------------------------------------------


def _normalize_ws(text: str) -> str:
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


def _match_key(text: str) -> str:
    """Canonicalize text for verbatim comparison.

    Whitespace-, case-, and markdown-insensitive: inline links collapse to
    their label, emphasis/code markers and backslash escapes are dropped.  The
    stored quote keeps whatever the caller passed, so the rendered evidence
    block shows clean prose rather than extractor artifacts.
    """
    collapsed = _MD_LINK_RE.sub(r"\1", text or "")
    return _normalize_ws(_MD_NOISE_RE.sub("", collapsed)).casefold()


def quote_in_evidence(quote: str, evidence: str) -> bool:
    """True when ``quote`` appears verbatim in the fetched ``evidence`` text,
    ignoring whitespace, case, and markdown markup on either side."""
    q = _match_key(quote)
    return bool(q) and q in _match_key(evidence)


def attach_quote(path: Path, source_id: int, quote: str, evidence: str) -> dict[str, Any]:
    """Attach a verbatim quote to a ledger entry after checking it against
    the evidence text.  Raises SystemExit on unknown id or non-verbatim text —
    a quote the page does not contain is exactly the fabrication this guards
    against."""
    quote = (quote or "").strip()
    if len(_normalize_ws(quote).split()) < 3:
        raise SystemExit("error: quote too short — use at least 3 words of verbatim text")
    if not quote_in_evidence(quote, evidence):
        raise SystemExit(
            "error: quote not found verbatim in the evidence text — "
            "copy the exact wording from the fetched page, do not paraphrase"
        )
    with _LedgerLock(path):
        data = load_ledger(path)
        entry = next((s for s in data["sources"] if s["id"] == source_id), None)
        if entry is None:
            raise SystemExit(f"error: no source [{source_id}] in the ledger")
        quotes = entry.setdefault("quotes", [])
        norm = _match_key(quote)
        if not any(_match_key(q.get("text", "")) == norm for q in quotes):
            quotes.append({"text": quote, "added": time.strftime("%Y-%m-%d")})
            save_ledger(path, data)
    return entry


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
                lines.append(f'    > "{q.get("text", "")}"')
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _split_draft(text: str) -> tuple[str, dict[int, str]]:
    """Split a draft into (prose, sources_block_map).

    The sources block is everything after the last ``Sources`` header; its
    ``[n] url`` lines are parsed out so they aren't counted as prose citations.
    Fenced code blocks are dropped from prose.
    """
    lines = text.splitlines()
    header_idx = -1
    for i, line in enumerate(lines):
        if _SOURCES_HEADER_RE.match(line):
            header_idx = i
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
    prose: list[str] = []
    in_fence = False
    for line in body_lines:
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if not in_fence:
            prose.append(line)
    return "\n".join(prose), listed


def _strip_sources_block(text: str) -> str:
    """Return the draft with its trailing Sources block removed.

    Everything from the last Sources header onward goes; a draft with no such
    header is returned unchanged.  This is what makes ``render --replace-in``
    idempotent instead of stacking duplicate blocks.
    """
    lines = text.splitlines()
    header_idx = -1
    for i, line in enumerate(lines):
        if _SOURCES_HEADER_RE.match(line):
            header_idx = i
    if header_idx < 0:
        return text
    return "\n".join(lines[:header_idx])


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


def verify_draft(
    draft_path: Path,
    sources: list[dict[str, Any]],
    strict: bool = False,
    min_coverage: float | None = None,
    require_evidence: bool = False,
) -> tuple[int, list[str], list[str]]:
    """Return (exit_code, errors, warnings)."""
    text = draft_path.read_text(encoding="utf-8")
    prose, listed = _split_draft(text)
    by_id = {s["id"]: s for s in sources}

    errors: list[str] = []
    warnings: list[str] = []

    cited = [int(m) for m in _CITE_RE.findall(prose)]
    cited_set = set(cited)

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

    extra_in_block = sorted(set(listed) - cited_set)
    if extra_in_block:
        warnings.append(
            "listed in Sources but never cited inline: "
            + ", ".join(f"[{i}]" for i in extra_in_block)
        )

    registered_uncited = sorted(set(by_id) - cited_set)
    if registered_uncited:
        warnings.append(
            "registered in the ledger but not cited in this draft: "
            + ", ".join(f"[{i}]" for i in registered_uncited)
        )

    sentences = _sentences(prose)
    cited_sentences = [s for s in sentences if _CITE_RE.search(s)]
    unverified_sentences = [s for s in sentences if _UNVERIFIED_RE.search(s)]
    covered = [s for s in sentences if _CITE_RE.search(s) or _UNVERIFIED_RE.search(s)]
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

    over_cited = [s for s in sentences if len(_CITE_RE.findall(s)) > 3]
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


# ---------------------------------------------------------------------------
# Report scope: per-report ledger, worker fragments, merge, publish
# ---------------------------------------------------------------------------


def _manifest_path(report: str | Path) -> Path:
    return report_store(report) / "manifest.json"


def ensure_report(report: str | Path) -> dict[str, Any]:
    """Create the report's private store on first use; return its manifest."""
    store = report_store(report)
    (store / "fragments").mkdir(parents=True, exist_ok=True)
    store.chmod(0o700)
    path = _manifest_path(report)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    manifest = {"version": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "merges": {}, "rewritten": {}}
    save_ledger(path, manifest)
    return manifest


def _merge_list(target: dict[str, Any], key: str, items: list[dict[str, Any]], ident: Callable[[dict[str, Any]], Any]) -> None:
    have = {ident(x) for x in target.get(key, [])}
    for item in items:
        if ident(item) not in have:
            target.setdefault(key, []).append(item)
            have.add(ident(item))


def _merge_entry(target: dict[str, Any], src: dict[str, Any], local_map: dict[int, int]) -> None:
    _merge_list(target, "reads", src.get("reads", []), lambda r: (r.get("state"), r.get("via"), r.get("note")))
    _merge_list(target, "quotes", src.get("quotes", []), lambda q: _match_key(q.get("text", "")))
    for key in ("class", "kind", "alias", "path", "origin_reason"):
        if key in src and key not in target:
            target[key] = src[key]
    origin = src.get("origin")
    if origin is not None and "origin" not in target and origin in local_map:
        target["origin"] = local_map[origin]


def _merge_claims(data: dict[str, Any], claims: list[dict[str, Any]], local_map: dict[int, int]) -> None:
    existing = data.setdefault("claims", [])
    seen = {(c["text"], tuple(c["accounts"])) for c in existing}
    for claim in claims:
        accounts = sorted({local_map[a] for a in claim.get("accounts", []) if a in local_map})
        if (claim.get("text"), tuple(accounts)) in seen:
            continue
        existing.append({**claim, "id": f"C{len(existing) + 1}", "accounts": accounts})
        seen.add((claim.get("text"), tuple(accounts)))


def merge_fragments(report: str | Path) -> dict[str, dict[int, int]]:
    """Fold every worker fragment into the report ledger by normalized source.

    Returns ``{worker: {local id: report id}}``.  Re-running is a no-op: the
    same URL always lands on the same report id.
    """
    ensure_report(report)
    canonical = resolve_ledger_path(report=str(report))
    mapping: dict[str, dict[int, int]] = {}
    for frag in sorted((report_store(report) / "fragments").glob("*.json")):
        fdata = load_ledger(frag)
        frag_sources = sorted(fdata["sources"], key=lambda s: s["id"])
        local_map: dict[int, int] = {}
        for s in frag_sources:
            entry = add_sources(canonical, [s["url"]], title=s.get("title") or None, accessed=s.get("accessed"))[0]
            local_map[s["id"]] = entry["id"]

        def mutate(data: dict[str, Any], frag_sources=frag_sources, fdata=fdata, local_map=local_map) -> None:
            by_id = {e["id"]: e for e in data["sources"]}
            for s in frag_sources:
                _merge_entry(by_id[local_map[s["id"]]], s, local_map)
            _merge_claims(data, fdata.get("claims", []), local_map)

        update_entries(canonical, mutate)
        mapping[frag.stem] = local_map
    manifest = ensure_report(report)
    manifest["merges"] = {w: {str(k): v for k, v in m.items()} for w, m in mapping.items()}
    save_ledger(_manifest_path(report), manifest)
    return mapping


def rewrite_citations(text: str, local_map: dict[int, int]) -> tuple[str, list[int]]:
    """Map every ``[n]`` to its merged id in one pass (no chained remaps)."""
    unknown: set[int] = set()

    def sub(m: re.Match[str]) -> str:
        local = int(m.group(1))
        if local not in local_map:
            unknown.add(local)
            return m.group(0)
        return f"[{local_map[local]}]"

    return _CITE_RE.sub(sub, text), sorted(unknown)


def rewrite_worker_draft(report: str | Path, worker: str, draft: Path, local_map: dict[int, int]) -> str:
    """Rewrite one worker draft in place, once; a second call is refused."""
    manifest = ensure_report(report)
    key = str(draft.resolve())
    text = draft.read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if manifest.get("rewritten", {}).get(key) == digest:
        return f"{draft.name}: already rewritten to report ids"
    new_text, unknown = rewrite_citations(text, local_map)
    if unknown:
        raise SystemExit(
            f"error: {draft.name} cites ids that {worker}'s fragment never assigned: "
            + ", ".join(f"[{i}]" for i in unknown)
        )
    draft.write_text(new_text, encoding="utf-8")
    manifest.setdefault("rewritten", {})[key] = hashlib.sha256(new_text.encode("utf-8")).hexdigest()
    save_ledger(_manifest_path(report), manifest)
    return f"{draft.name}: citations rewritten to report ids"


def compose_publication(
    data: dict[str, Any], draft_text: str, style: str, limitations: bool, receipt: bool, redact: bool = True
) -> str:
    """The shareable document; ``redact=False`` keeps ledger URLs for verification."""
    prose, _ = _split_draft(draft_text)
    cited = {int(m) for m in _CITE_RE.findall(prose)}
    sources = sorted(data["sources"], key=lambda s: s["id"])
    if redact:
        sources = [{**s, "url": provenance.redact_url(s["url"])} for s in sources]
    parts = [_strip_sources_block(draft_text).rstrip("\n")]
    block = render_sources(sources, style=style, only=cited)
    if block:
        parts.append(block)
    if limitations and (appendix := provenance.render_limitations(data, only=cited)):
        parts.append(appendix)
    if receipt and (page := provenance.render_receipt(data, cited=cited)):
        parts.append(page)
    return "\n\n".join(parts) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_only(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for chunk in spec.replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" in chunk:
            lo, _, hi = chunk.partition("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(chunk))
    return out


def _add_provenance_parsers(sub: Any) -> None:
    p_read = sub.add_parser("read", help="record what retrieval actually returned for a source")
    p_read.add_argument("id", type=int)
    p_read.add_argument("--state", required=True, choices=provenance.READ_STATES)
    p_read.add_argument("--via", default="", help="tool or route that produced it, e.g. browser_exec")
    p_read.add_argument("--note", default="", help="short detail, e.g. 'HTTP 403 after redirect'")

    p_in = sub.add_parser("input", help="register a local file under the name readers will see")
    p_in.add_argument("path")
    p_in.add_argument("--alias", required=True, help="reader-facing name; the path is never rendered")
    p_in.add_argument(
        "--state", required=True, choices=("discovered", "partial", "retrieved"),
        help="discovered = only listed/enumerated, partial = read in part, retrieved = read in full",
    )
    p_in.add_argument("--via", default="read_file")

    p_cls = sub.add_parser("classify", help="set the evidence class of source(s), with a reason")
    p_cls.add_argument("ids", type=int, nargs="+")
    p_cls.add_argument("--class", dest="name", required=True, choices=provenance.EVIDENCE_CLASSES)
    p_cls.add_argument("--reason", required=True)

    p_org = sub.add_parser("origin", help="group copies (syndication, reposts) under one origin")
    p_org.add_argument("ids", type=int, nargs="+", help="the copies")
    p_org.add_argument("--same-as", dest="root", type=int, required=True, help="the original")
    p_org.add_argument("--reason", required=True)

    p_claim = sub.add_parser("claim", help="record a disputed claim linked to every account of it")
    p_claim.add_argument("text")
    p_claim.add_argument("--accounts", required=True, help="source ids, e.g. 2,5")
    p_claim.add_argument("--reason", required=True)

    p_res = sub.add_parser("resolve", help="resolve an open claim in favour of one account")
    p_res.add_argument("claim_id")
    p_res.add_argument("--by", type=int, required=True)
    p_res.add_argument("--reason", required=True)

    for name, help_text in (
        ("limitations", "render the source-limitations appendix"),
        ("receipt", "render the inputs-used page"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--cited-in", help="restrict to (limitations) or mark (receipt) ids cited in this draft")


def _add_report_parsers(sub: Any) -> None:
    p_merge = sub.add_parser("merge", help="fold --report worker fragments into the report ledger")
    p_merge.add_argument(
        "--rewrite", action="append", default=[], metavar="WORKER=DRAFT",
        help="also rewrite that worker's draft citations to report ids",
    )
    p_pub = sub.add_parser("publish", help="write one shareable document from a draft")
    p_pub.add_argument("draft")
    p_pub.add_argument("--out", required=True)
    p_pub.add_argument("--style", default="markdown", choices=["markdown", "plain", "evidence"])
    p_pub.add_argument("--limitations", action="store_true", help="append the source-limitations appendix")
    p_pub.add_argument("--receipt", action="store_true", help="append the inputs-used page")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sources.py", description="Citation ledger for grounded answers and documents."
    )
    parser.add_argument("--ledger", help="ledger file path (overrides env / default)")
    parser.add_argument("--report", help="report directory; its private ledger lives in DIR/.citations/")
    parser.add_argument("--worker", help="with --report: this parallel writer's own fragment ledger")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("reset", help="start a clean ledger")

    p_add = sub.add_parser("add", help="register source url(s), print their ids")
    p_add.add_argument("urls", nargs="+")
    p_add.add_argument("--title", help="title for the source (single-url calls)")
    p_add.add_argument("--accessed", help="access date (default: today)")
    p_add.add_argument("--json", action="store_true", help="emit JSON instead of ids")
    p_add.add_argument("--state", choices=provenance.READ_STATES, help="also record what was read")
    p_add.add_argument("--via", default="", help="with --state: the tool or route")

    p_ing = sub.add_parser("ingest", help="register every url in JSON tool output")
    p_ing.add_argument("file", help="JSON file, or - for stdin")
    p_ing.add_argument("--via", default="tool output", help="tool that produced it, e.g. web_extract")

    p_q = sub.add_parser("quote", help="attach verbatim supporting evidence to a source")
    p_q.add_argument("id", type=int, help="ledger id of the source the quote supports")
    p_q.add_argument("--text", required=True, help="the exact quote, copied from the page")
    p_q.add_argument(
        "--from",
        dest="evidence",
        required=True,
        help="file with the fetched page text (or - for stdin) the quote must appear in",
    )

    p_list = sub.add_parser("list", help="show the ledger")
    p_list.add_argument("--json", action="store_true")

    p_render = sub.add_parser("render", help="render a Sources block")
    p_render.add_argument(
        "--style", default="markdown", choices=["markdown", "plain", "footnotes", "bibtex", "evidence"]
    )
    p_render.add_argument("--only", help="ids to include, e.g. 1,3,5-7")
    p_render.add_argument("--cited-in", help="include only ids cited in this draft file")
    p_render.add_argument(
        "--replace-in",
        help="rewrite this draft's Sources block in place (implies --cited-in on it)",
    )

    p_ver = sub.add_parser("verify", help="check a draft's citations against the ledger")
    p_ver.add_argument("draft")
    p_ver.add_argument("--strict", action="store_true", help="treat warnings as failures")
    p_ver.add_argument("--min-coverage", type=float, help="required cited-sentence share, e.g. 0.5")
    p_ver.add_argument(
        "--evidence",
        action="store_true",
        help="require every cited source to carry at least one verbatim quote",
    )

    _add_provenance_parsers(sub)
    _add_report_parsers(sub)
    return parser


def _cited_ids(draft_path: str | None) -> set[int] | None:
    if not draft_path:
        return None
    prose, _ = _split_draft(Path(draft_path).read_text(encoding="utf-8"))
    return {int(m) for m in _CITE_RE.findall(prose)}


def _sorted_sources(path: Path) -> list[dict[str, Any]]:
    return sorted(load_ledger(path)["sources"], key=lambda s: s["id"])


def _cmd_reset(args: argparse.Namespace, path: Path) -> int:
    with _LedgerLock(path):
        save_ledger(path, {"version": SCHEMA_VERSION, "sources": []})
    print(f"ledger reset: {path}")
    return 0


def _cmd_add(args: argparse.Namespace, path: Path) -> int:
    title = args.title if len(args.urls) == 1 else None
    entries = add_sources(path, args.urls, title=title, accessed=args.accessed)
    if args.state:
        record_reads(path, [(e["url"], args.state, "") for e in entries], via=args.via)
    if args.json:
        print(json.dumps(entries, indent=2, ensure_ascii=False))
    else:
        for e in entries:
            print(f"[{e['id']}] {e['url']}")
    return 0


def _cmd_ingest(args: argparse.Namespace, path: Path) -> int:
    raw = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"error: input is not valid JSON ({exc})", file=sys.stderr)
        return 2
    pairs = urls_from_json(payload)
    if not pairs:
        print("no urls found in input", file=sys.stderr)
        return 1
    for url, title in pairs:
        entry = add_sources(path, [url], title=title or None)[0]
        print(f"[{entry['id']}] {entry['url']}")
    record_reads(path, read_events_from_json(payload), via=args.via)
    return 0


def _cmd_quote(args: argparse.Namespace, path: Path) -> int:
    raw = sys.stdin.read() if args.evidence == "-" else Path(args.evidence).read_text(encoding="utf-8")
    entry = attach_quote(path, args.id, args.text, raw)
    print(f"[{entry['id']}] evidence attached ({len(entry.get('quotes', []))} quote(s))")
    return 0


def _provenance_mark(s: dict[str, Any]) -> str:
    """List suffix for provenance fields; empty for entries that carry none."""
    bits = []
    if s.get("reads"):
        bits.append(provenance.read_badge(s))
    if s.get("class"):
        bits.append(s["class"]["name"])
    if s.get("origin") not in (None, s["id"]):
        bits.append(f"copy of [{s['origin']}]")
    return f"  {{{'; '.join(bits)}}}" if bits else ""


def _cmd_list(args: argparse.Namespace, path: Path) -> int:
    sources = _sorted_sources(path)
    if args.json:
        print(json.dumps(sources, indent=2, ensure_ascii=False))
    elif not sources:
        print(f"ledger is empty: {path}")
    else:
        for s in sources:
            title = f"  {s['title']}" if s.get("title") else ""
            nq = len(s.get("quotes", []))
            mark = f"  ({nq} quote{'s' if nq != 1 else ''})" if nq else ""
            print(f"[{s['id']}] {s['url']}{title}{mark}{_provenance_mark(s)}")
    return 0


def _cmd_render(args: argparse.Namespace, path: Path) -> int:
    only = _parse_only(args.only)
    cited = _cited_ids(args.replace_in or args.cited_in)
    if cited is not None:
        only = cited if only is None else (only & cited)
    block = render_sources(_sorted_sources(path), style=args.style, only=only)
    if not block:
        print("no sources to render", file=sys.stderr)
        return 1
    if args.replace_in:
        target = Path(args.replace_in)
        body = _strip_sources_block(target.read_text(encoding="utf-8"))
        target.write_text(body.rstrip("\n") + "\n\n" + block + "\n", encoding="utf-8")
        print(f"Sources block rewritten in {target}")
        return 0
    print(block)
    return 0


def _cmd_verify(args: argparse.Namespace, path: Path) -> int:
    draft_path = Path(args.draft)
    if not draft_path.is_file():
        print(f"error: no such draft: {draft_path}", file=sys.stderr)
        return 2
    code, errors, warnings = verify_draft(
        draft_path,
        _sorted_sources(path),
        strict=args.strict,
        min_coverage=args.min_coverage,
        require_evidence=args.evidence,
    )
    for w in warnings:
        prefix = "info" if w.startswith("stats: ") else "warn"
        print(f"{prefix}: {w}")
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    print("citations OK" if code == 0 else "verification failed")
    return code


def _cmd_read(args: argparse.Namespace, path: Path) -> int:
    def mutate(data: dict[str, Any]) -> dict[str, Any]:
        entry = _entry(data, args.id)
        provenance.record_read(entry, args.state, via=args.via, note=args.note)
        return entry

    entry = update_entries(path, mutate)
    print(f"[{entry['id']}] {provenance.read_badge(entry)}")
    return 0


def _cmd_input(args: argparse.Namespace, path: Path) -> int:
    entry = add_private_input(path, args.path, args.alias, args.state, args.via)
    print(f"[{entry['id']}] {entry['alias']} (private input): {provenance.read_badge(entry)}")
    return 0


def _cmd_classify(args: argparse.Namespace, path: Path) -> int:
    def mutate(data: dict[str, Any]) -> None:
        for sid in args.ids:
            provenance.set_class(_entry(data, sid), args.name, args.reason)

    update_entries(path, mutate)
    print(", ".join(f"[{i}]" for i in args.ids) + f" classified as {args.name}")
    return 0


def _cmd_origin(args: argparse.Namespace, path: Path) -> int:
    def mutate(data: dict[str, Any]) -> int:
        by_id = {s["id"]: s for s in data["sources"]}
        provenance.set_origin(by_id, args.ids, args.root, args.reason)
        return provenance.origin_root(by_id, args.root)

    root = update_entries(path, mutate)
    print(", ".join(f"[{i}]" for i in args.ids) + f" grouped under origin [{root}]")
    return 0


def _cmd_claim(args: argparse.Namespace, path: Path) -> int:
    accounts = sorted(_parse_only(args.accounts) or ())
    claim = update_entries(path, lambda data: provenance.add_claim(data, args.text, accounts, args.reason))
    print(f"{claim['id']} unresolved: " + " vs ".join(f"[{a}]" for a in claim["accounts"]))
    return 0


def _cmd_resolve(args: argparse.Namespace, path: Path) -> int:
    claim = update_entries(path, lambda data: provenance.resolve_claim(data, args.claim_id, args.by, args.reason))
    print(f"{claim['id']} resolved by [{claim['resolved_by']}]")
    return 0


def _print_or_empty(text: str, what: str) -> int:
    if not text:
        print(f"nothing to render for {what}", file=sys.stderr)
        return 1
    print(text)
    return 0


def _cmd_limitations(args: argparse.Namespace, path: Path) -> int:
    return _print_or_empty(provenance.render_limitations(load_ledger(path), only=_cited_ids(args.cited_in)), "limitations")


def _cmd_receipt(args: argparse.Namespace, path: Path) -> int:
    return _print_or_empty(provenance.render_receipt(load_ledger(path), cited=_cited_ids(args.cited_in)), "the receipt")


def _cmd_merge(args: argparse.Namespace, path: Path) -> int:
    if not args.report or args.worker:
        print("error: merge needs --report DIR (and no --worker)", file=sys.stderr)
        return 2
    mapping = merge_fragments(args.report)
    for worker, local_map in mapping.items():
        pairs = ", ".join(f"[{k}]->[{v}]" for k, v in sorted(local_map.items()))
        print(f"{worker}: {pairs or 'no sources'}")
    for spec in args.rewrite:
        worker, sep, draft = spec.partition("=")
        if not sep or worker not in mapping:
            print(f"error: --rewrite {spec!r} names no merged worker", file=sys.stderr)
            return 2
        print(rewrite_worker_draft(args.report, worker, Path(draft), mapping[worker]))
    return 0


def _cmd_publish(args: argparse.Namespace, path: Path) -> int:
    draft = Path(args.draft)
    out = Path(args.out)
    data = load_ledger(path)
    text = draft.read_text(encoding="utf-8")
    compose = (args.style, args.limitations, args.receipt)
    out.write_text(compose_publication(data, text, *compose, redact=False), encoding="utf-8")
    code, errors, _ = verify_draft(out, sorted(data["sources"], key=lambda s: s["id"]))
    if code:
        out.unlink()
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        print("not published: fix the draft's citations first")
        return 1
    out.write_text(compose_publication(data, text, *compose), encoding="utf-8")
    print(f"published {out} (ledger and manifest stay private)")
    return 0


_COMMANDS: dict[str, Callable[[argparse.Namespace, Path], int]] = {
    "reset": _cmd_reset, "add": _cmd_add, "ingest": _cmd_ingest, "quote": _cmd_quote,
    "list": _cmd_list, "render": _cmd_render, "verify": _cmd_verify,
    "read": _cmd_read, "input": _cmd_input, "classify": _cmd_classify, "origin": _cmd_origin,
    "claim": _cmd_claim, "resolve": _cmd_resolve, "limitations": _cmd_limitations,
    "receipt": _cmd_receipt, "merge": _cmd_merge, "publish": _cmd_publish,
}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    path = resolve_ledger_path(args.ledger, args.report, args.worker)
    if args.report:
        ensure_report(args.report)
    return _COMMANDS[args.cmd](args, path)


if __name__ == "__main__":
    sys.exit(main())
