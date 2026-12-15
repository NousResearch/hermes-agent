"""Source provenance for the grounded-citations ledger.

Everything here is optional, additive data on ledger entries, so a ledger
written before these fields existed loads and renders exactly as before:

* ``reads``  — what retrieval actually returned for a source (search result,
  partial page, full page, failure).  The badge is derived from these events,
  never from the fact that a draft cites the source.
* ``class``  — an evidence class with a mandatory reason.
* ``origin`` — the id of the source this one copies (syndication, reposts), so
  three copies of one press release count as one independent origin.
* ``claims`` — disputed or open claims linked to every account of them; a
  claim stays unresolved until someone resolves it with a reason.
* ``kind: "private"`` — a local input known to readers only by its alias.

The renderers produce reader-safe text: absolute local paths are redacted,
URL credentials are dropped and secret-looking query values are masked.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Ranked: a later full read outranks an earlier snippet; "unavailable" never
# outranks something that was actually read.
READ_STATES = ("discovered", "partial", "retrieved", "unavailable")
_RANK = {"discovered": 1, "partial": 2, "retrieved": 3}

_PUBLIC_LABELS = {
    "discovered": "search result only",
    "partial": "read in part",
    "retrieved": "retrieved",
}
_PRIVATE_LABELS = {
    "discovered": "listed, not read",
    "partial": "read in part",
    "retrieved": "read",
}

EVIDENCE_CLASSES = (
    "primary", "government", "academic", "conference", "vendor", "news", "community", "other",
)

# The head+tail window web_extract returns for pages over its char limit.
_TRUNCATION_MARKERS = ("[TRUNCATED]", "[... middle omitted", "stored copy truncated at")
_SECRET_QUERY_KEYS = re.compile(
    r"(token|key|sig|signature|auth|session|secret|password|passwd|code|credential)", re.IGNORECASE
)
_PATH_CHARS = r"[^\s'\"`<>()\[\]|*]"
# A path never takes a citation marker or the sentence's closing punctuation.
_PATH_TAIL = r"(?:" + _PATH_CHARS + r"*[^\s'\"`<>()\[\]|*.,;:!?])?"
# Any absolute local path, whatever its root: ``~/x``, ``/any/root/x`` (two or
# more segments, so ``and/or``, which follows a word character, never
# matches), ``C:\x`` or ``C:/x``, ``\\server\share`` and ``//server/share``
# (a dotted ``//host.tld`` is a public URL and is read before this).  Prose delimiters
# such as ``Path:/x``, ``(/x)`` or a backtick may sit right before it.
_ABS_PATH_RE = re.compile(
    r"(?<![\w./\\~])(?:"
    r"~[/\\]" + _PATH_TAIL
    + r"|/[^\s/'\"`<>()\][]+/" + _PATH_TAIL
    + r"|[A-Za-z]:[\\/]" + _PATH_TAIL
    + r"|\\\\[^\s\\'\"`<>()\[\]]+\\" + _PATH_TAIL
    + r"|(?<!:)//[^\s/'\"`<>()\][]+/" + _PATH_TAIL
    + r")"
)
_LOCAL_RE = re.compile(r"(?<![\w.])file:" + _PATH_TAIL + r"|" + _ABS_PATH_RE.pattern, re.IGNORECASE)
# A public URL: any-case http(s) scheme, or protocol-relative ``//host.tld``.
_HOST = r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?::\d+)?(?=[/?#\s)\]]|$)"
_URL_START_RE = re.compile(r"(?<![\w.+-])https?://|(?<![\w:/\\])//(?=" + _HOST + r")", re.IGNORECASE)
_PUBLIC_TARGET_RE = re.compile(r"https?://|//(?=" + _HOST + r")", re.IGNORECASE)
_LINK_OPEN_RE = re.compile(r"!?\[([^\[\]\n]*)\]\(")
_LINK_CLOSE_RE = re.compile(r">?(?:[ \t]+\"[^\"\n]*\")?[ \t]*\)")
_CITATION_AT_RE = re.compile(r"\[\d{1,4}\]")
_URL_STOP = frozenset("\"`<>{}|")


def _span_end(text: str, start: int) -> int:
    """End of the URL or link target at ``start``: parentheses must balance,
    and a citation marker, an unmatched ``)`` or trailing punctuation ends it."""
    i, depth, brackets = start, 0, 0
    while i < len(text):
        ch = text[i]
        if ch.isspace() or ch in _URL_STOP:
            break
        if ch == "[":
            # Keep IPv6 literals and array query keys intact, but stop before a glued citation.
            citation = _CITATION_AT_RE.match(text, i)
            if citation and text[citation.end():citation.end() + 1] not in ("=", "&"):
                break
            brackets += 1
        elif ch == "]":
            if not brackets:
                break
            brackets -= 1
        if ch == ")":
            if depth == 0:
                break
            depth -= 1
        elif ch == "(":
            depth += 1
        i += 1
    while i > start and text[i - 1] in ".,;:!?*" and depth == 0:
        i -= 1
    # RFC 3986 allows apostrophes within a URL. Strip only a closing prose
    # quote after scanning the full span, never a delimiter inside the path.
    if start and text[start - 1] == "'" and i > start and text[i - 1] == "'":
        i -= 1
    return i


def annotation_parts(text: str) -> Iterator[tuple[str, str]]:
    """Yield prose and the following literal URL; array keys are not citations."""
    start = 0
    while match := _URL_START_RE.search(text, start):
        end = _span_end(text, match.start())
        yield text[start:match.start()], text[match.start():end]
        start = end
    yield text[start:], ""


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def _note(text: str | None) -> str:
    return redact_text(" ".join((text or "").split()))[:160]


# ---------------------------------------------------------------------------
# Read events
# ---------------------------------------------------------------------------


def authored_note(event: dict[str, Any]) -> bool:
    # Old fragments had no discriminator. Only unavailable events could carry
    # arbitrary tool text, so keep those ambiguous legacy errors literal.
    if "note_kind" in event:
        return event["note_kind"] == "annotation"
    return event.get("state") != "unavailable" and event.get("note") != "page truncated at extraction"


def read_identity(event: dict[str, Any]) -> tuple[Any, ...]:
    return event.get("state"), event.get("via", ""), event.get("note", ""), authored_note(event)


def record_read(
    entry: dict[str, Any], state: str, via: str = "", note: str = "", *, note_kind: str = "annotation"
) -> bool:
    """Append a read event unless an identical one is already recorded."""
    if state not in READ_STATES:
        raise SystemExit(f"error: unknown read state {state!r} (use one of {', '.join(READ_STATES)})")
    event = {"state": state, "via": via, "note": _note(note)}
    if event["note"]:
        event["note_kind"] = note_kind
    reads = entry.setdefault("reads", [])
    if any(read_identity(r) == read_identity(event) for r in reads):
        return False
    reads.append({**event, "at": _today()})
    return True


def classify_tool_entry(node: dict[str, Any]) -> tuple[str, str]:
    """Map one web_search / web_extract result entry to (state, note)."""
    error = node.get("error")
    if error:
        return "unavailable", str(error)
    content = node.get("content")
    if isinstance(content, str) and content.strip():
        if any(m in content for m in _TRUNCATION_MARKERS):
            return "partial", "page truncated at extraction"
        return "retrieved", ""
    return "discovered", ""


def read_badge(entry: dict[str, Any]) -> str:
    """Reader-facing label for what was actually read of a source."""
    reads = entry.get("reads") or []
    labels = _PRIVATE_LABELS if entry.get("kind") == "private" else _PUBLIC_LABELS
    ranked = [str(r["state"]) for r in reads if r.get("state") in _RANK]
    best = max(ranked, key=lambda s: _RANK[s]) if ranked else None
    failed = [r for r in reads if r.get("state") == "unavailable"]
    if best is None and not failed:
        label = "read state not recorded"
    elif best is None:
        label = "unavailable"
    elif best == "discovered" and failed:
        label = "unavailable — search result only"
    else:
        label = labels[best]
    if entry.get("quotes") and best in ("partial", "retrieved"):
        label += ", excerpt matched"
    return label


def fully_read(entry: dict[str, Any]) -> bool:
    return any(r.get("state") == "retrieved" for r in entry.get("reads") or [])


# ---------------------------------------------------------------------------
# Private inputs
# ---------------------------------------------------------------------------


def private_key(path: str) -> str:
    resolved = str(Path(path).expanduser().resolve())
    return "private:" + hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Classes, origins, claims
# ---------------------------------------------------------------------------


def _require_reason(reason: str | None, what: str) -> str:
    text = " ".join((reason or "").split())
    if len(text.split()) < 2:
        raise SystemExit(f"error: {what} needs a reason of at least two words (--reason)")
    return text


def set_class(entry: dict[str, Any], name: str, reason: str | None) -> None:
    if name not in EVIDENCE_CLASSES:
        raise SystemExit(f"error: unknown class {name!r} (use one of {', '.join(EVIDENCE_CLASSES)})")
    entry["class"] = {"name": name, "reason": _require_reason(reason, "a classification")}


def origin_root(by_id: dict[int, dict[str, Any]], sid: int) -> int:
    seen: set[int] = set()
    while sid in by_id and by_id[sid].get("origin") not in (None, sid) and sid not in seen:
        seen.add(sid)
        sid = int(by_id[sid]["origin"])
    return sid


def set_origin(by_id: dict[int, dict[str, Any]], copies: list[int], root: int, reason: str | None) -> None:
    why = _require_reason(reason, "grouping copies under one origin")
    if root not in by_id:
        raise SystemExit(f"error: no source [{root}] in the ledger")
    final_root = origin_root(by_id, root)
    for sid in copies:
        if sid not in by_id:
            raise SystemExit(f"error: no source [{sid}] in the ledger")
        if sid == final_root:
            continue
        by_id[sid]["origin"] = final_root
        by_id[sid]["origin_reason"] = why
    # Anything already pointing at a re-rooted copy follows it to the root.
    for entry in by_id.values():
        if entry.get("origin") in copies and entry["id"] != final_root:
            entry["origin"] = final_root


def add_claim(data: dict[str, Any], text: str, accounts: list[int], reason: str | None) -> dict[str, Any]:
    by_id = {s["id"]: s for s in data["sources"]}
    missing = [a for a in accounts if a not in by_id]
    if missing:
        raise SystemExit("error: accounts not in the ledger: " + ", ".join(f"[{a}]" for a in missing))
    if len(set(accounts)) < 2:
        raise SystemExit("error: an open claim links at least two accounts (--accounts 2,5)")
    claims = data.setdefault("claims", [])
    claim = {
        "id": f"C{len(claims) + 1}",
        "text": " ".join(text.split()),
        "accounts": sorted(set(accounts)),
        "status": "unresolved",
        "reason": _require_reason(reason, "an open claim"),
        "added": _today(),
    }
    claims.append(claim)
    return claim


def resolve_claim(data: dict[str, Any], claim_id: str, by: int, reason: str | None) -> dict[str, Any]:
    claim = next((c for c in data.get("claims", []) if c["id"].casefold() == claim_id.casefold()), None)
    if claim is None:
        raise SystemExit(f"error: no claim {claim_id} in the ledger")
    if by not in claim["accounts"]:
        raise SystemExit(f"error: [{by}] is not one of {claim['id']}'s accounts")
    claim.update(status="resolved", resolved_by=by, resolution=_require_reason(reason, "a resolution"))
    return claim


# ---------------------------------------------------------------------------
# Reader-safe rendering
# ---------------------------------------------------------------------------


def _redact_plain(text: str, start: int, end: int) -> str:
    """``file:`` URIs and absolute paths in ``text[start:end]`` (lookbehind sees
    the whole text, so a path's left context is judged where it really sits)."""
    out, pos = [], start
    for m in _LOCAL_RE.finditer(text, start, end):
        out += [text[pos:m.start()], "[local path]"]
        pos = m.end()
    return "".join(out) + text[pos:end]


def _link_at(text: str, m: re.Match[str]) -> tuple[int, str] | None:
    """The markdown link or image opened at ``m`` as (end, reader-safe form):
    a public target is kept (secrets masked), a local one drops to the label,
    and anything else (a relative link, an anchor) is left as written."""
    i = m.end()
    while text[i:i + 1] in (" ", "\t") and i < len(text):
        i += 1
    if text.startswith("<", i):
        i += 1
        j = text.find(">", i)
        if j < 0:
            return None
        target = text[i:j]
    else:
        j = _span_end(text, i)
        target = text[i:j]
    close = _LINK_CLOSE_RE.match(text, j)
    if not target or close is None:
        return None
    label = redact_text(m.group(1))
    if not _PUBLIC_TARGET_RE.match(target) and (_LOCAL_RE.match(target) or target[:1] in "~/\\"):
        return close.end(), label
    target = redact_url(target)
    bang = m.group(0)[:-len(m.group(1)) - 3]
    suffix = redact_text(text[j:close.end()])  # Optional Markdown titles can contain private paths and URLs.
    return close.end(), f"{bang}[{label}]({text[m.end():i]}{target}{suffix}"


def redact_text(text: str) -> str:
    """Reader-safe text in one left-to-right pass.  A public URL (any-case
    http(s) or ``//host``, parentheses balanced) is kept whole with credentials
    and secret query or fragment values masked; nothing inside it is read as a
    path.  A markdown link keeps a public target and drops a local one to its
    label.  Everything else loses ``file:`` URIs and absolute local paths to
    ``[local path]``."""
    text = text or ""
    out, pos, i = [], 0, 0
    while i < len(text):
        link = _LINK_OPEN_RE.search(text, i)
        url = _URL_START_RE.search(text, i)
        if link is not None and (url is None or link.start() < url.start()):
            parsed = _link_at(text, link)
            if parsed is None:
                i = link.start() + 1
                continue
            start, (end, safe) = link.start(), parsed
        elif url is not None:
            start = url.start()
            end = _span_end(text, start)
            safe = redact_url(text[start:end])
        else:
            break
        out += [_redact_plain(text, pos, start), safe]
        pos = i = end
    return "".join(out) + _redact_plain(text, pos, len(text))


def _mask_pairs(raw: str) -> str | None:
    """``raw`` with secret-looking values masked, or None when it holds none."""
    pairs = parse_qsl(raw, keep_blank_values=True)
    if not any(_SECRET_QUERY_KEYS.search(k) for k, _ in pairs):
        return None
    return urlencode([(k, "REDACTED" if _SECRET_QUERY_KEYS.search(k) else v) for k, v in pairs], safe="/:")


def redact_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme == "file":
        return "[local path]"
    if (parts.scheme and parts.scheme not in ("http", "https")) or _LOCAL_RE.match(url) and not _PUBLIC_TARGET_RE.match(url):
        return _ABS_PATH_RE.sub("[local path]", url)
    query, fragment = _mask_pairs(parts.query), _mask_pairs(parts.fragment)
    if "@" not in parts.netloc and query is None and fragment is None:
        return url
    netloc = parts.netloc.rsplit("@", 1)[-1]  # Preserve brackets around IPv6 and explicit ports.
    return urlunsplit((
        parts.scheme, netloc, parts.path,
        parts.query if query is None else query,
        parts.fragment if fragment is None else fragment,
    ))


def display_name(entry: dict[str, Any]) -> str:
    if entry.get("kind") == "private":
        return redact_text(entry.get("alias") or "private input")
    title = redact_text(entry.get("title") or "")
    url = redact_url(entry["url"])
    return f"{url} — {title}" if title else url


class AppendixRefs:
    """Record only references emitted by the renderer, before it adds punctuation."""

    def __init__(self, cited_ids: Callable[[str], set[int]] | None = None):
        self.ids: set[int] = set()
        self.cited_ids = cited_ids

    def ref(self, sid: int) -> str:
        self.ids.add(sid)
        return f"[{sid}]"

    def annotation(self, text: str) -> str:
        rendered = redact_text(text)
        if self.cited_ids:
            for prose, _ in annotation_parts(rendered):
                self.ids.update(self.cited_ids(prose))
        return rendered


def _class_name(entry: dict[str, Any]) -> str:
    return (entry.get("class") or {}).get("name", "")


def _origin_lines(
    picked: list[dict[str, Any]], by_id: dict[int, dict[str, Any]], refs: AppendixRefs
) -> list[str]:
    groups: dict[int, list[int]] = {}
    for s in picked:
        groups.setdefault(origin_root(by_id, s["id"]), []).append(s["id"])
    lines = [f"Independent origins: {len(groups)} across {len(picked)} source(s)."]
    for root, members in sorted(groups.items()):
        if len(members) < 2 and root in members:
            continue
        copies = [m for m in members if m != root]
        reason = by_id[copies[0]].get("origin_reason", "") if copies else ""
        lines.append(
            f"- One origin {refs.ref(root)}: copies {', '.join(refs.ref(m) for m in copies)}"
            + (f" ({refs.annotation(reason)})" if reason else "")
        )
    return lines


def _origin_class(root: int, members: list[dict[str, Any]], by_id: dict[int, dict[str, Any]]) -> str:
    """One class per origin: the original's, else the first classified copy's."""
    named = [_class_name(by_id[root])] if root in by_id else []
    named += [_class_name(m) for m in members]
    return next((n for n in named if n), "")


def _class_lines(
    picked: list[dict[str, Any]], by_id: dict[int, dict[str, Any]], refs: AppendixRefs
) -> list[str]:
    groups: dict[int, list[dict[str, Any]]] = {}
    for s in picked:
        groups.setdefault(origin_root(by_id, s["id"]), []).append(s)
    origins_by_class: dict[str, set[int]] = {}
    unclassified: list[int] = []
    for root, members in groups.items():
        name = _origin_class(root, members, by_id)
        if name:
            origins_by_class.setdefault(name, set()).add(root)
        else:
            unclassified += [m["id"] for m in members]
    lines = []
    if origins_by_class:
        parts = [f"{n} {len(o)} origin(s)" for n, o in sorted(origins_by_class.items())]
        lines.append("Evidence classes: " + "; ".join(parts) + ".")
        if set(origins_by_class) <= {"vendor"}:
            lines.append("- All classified evidence comes from vendors; no independent account.")
    if unclassified:
        lines.append("Unclassified: " + ", ".join(refs.ref(i) for i in unclassified) + ".")
    return lines


def _read_lines(
    picked: list[dict[str, Any]], refs: AppendixRefs
) -> list[str]:
    lines = []
    for s in picked:
        if fully_read(s):
            continue
        notes = [
            refs.annotation(event["note"]) if authored_note(event) else event["note"]
            for event in s.get("reads") or [] if event.get("note")
        ]
        detail = f" ({'; '.join(notes)})" if notes else ""
        lines.append(f"- {refs.ref(s['id'])} {read_badge(s)}{detail}")
    return (["Not fully read:"] + lines) if lines else []


def _claim_lines(
    claims: list[dict[str, Any]], by_id: dict[int, dict[str, Any]], heading: str, refs: AppendixRefs
) -> list[str]:
    open_claims = [c for c in claims if c.get("status") != "resolved"]
    if not open_claims:
        return []
    lines = [heading]
    for c in open_claims:
        accounts = " vs ".join(
            refs.ref(a) + (f" ({_class_name(by_id[a])})" if a in by_id and _class_name(by_id[a]) else "")
            for a in c["accounts"]
        )
        shared = len({origin_root(by_id, a) for a in c["accounts"]}) < 2
        note = "; all accounts share one origin" if shared else ""
        lines.append(f"- {c['id']} {refs.annotation(c['text'])}: {accounts}. {refs.annotation(c['reason'])}{note}")
    return lines


def _pick(data: dict[str, Any], only: set[int] | None) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    by_id = {s["id"]: s for s in data["sources"]}
    picked = sorted((s for s in data["sources"] if only is None or s["id"] in only), key=lambda s: s["id"])
    return picked, by_id


def render_limitations(
    data: dict[str, Any], only: set[int] | None = None, *, refs: AppendixRefs | None = None
) -> str:
    """Compact appendix: independence, classes, partial reads, open claims."""
    picked, by_id = _pick(data, only)
    if not picked:
        return ""
    refs = refs or AppendixRefs()
    body = _origin_lines(picked, by_id, refs) + _class_lines(picked, by_id, refs) + _read_lines(picked, refs)
    body += _claim_lines(data.get("claims", []), by_id, "Unresolved claims:", refs)
    return "\n".join(["## Source limitations", "", *body])


def render_receipt(data: dict[str, Any], cited: set[int] | None = None) -> str:
    """Inputs-used page built only from recorded read events and citations."""
    picked, by_id = _pick(data, None)
    refs = AppendixRefs()
    public, private, listed = [], [], 0
    for s in picked:
        reads = s.get("reads") or []
        was_cited = cited is not None and s["id"] in cited
        if s.get("kind") == "private" and not was_cited and not any(
            r.get("state") in ("partial", "retrieved") for r in reads
        ):
            listed += 1 if reads else 0
            continue
        if not reads and not was_cited:
            continue
        line = f"- {refs.ref(s['id'])} {display_name(s)}: {read_badge(s)}" + (" (cited)" if was_cited else "")
        (private if s.get("kind") == "private" else public).append(line)
    out = ["## Inputs used", ""]
    if public:
        out += ["Public sources:", *public]
    if private:
        out += ["Private inputs (named by alias):", *private]
    if listed:
        out.append(f"Listed but not read: {listed} private input(s).")
    out += _claim_lines(data.get("claims", []), by_id, "Unresolved questions:", refs)
    return "\n".join(out) if len(out) > 2 else ""