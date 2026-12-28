"""Deferred-tool catalog for tool search: coverage ranking over deferrable tool
defs plus the budgeted, byte-stable catalog listing embedded in the bridge."""

from __future__ import annotations

import functools
import math
import re
import threading
from collections import Counter
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Any, Literal, Optional

import snowballstemmer

from tools.mcp.models import _resolve_server_key, get_runtime_store, mcp_field
from tools.mcp.schema import mcp_prefixed_tool_name

# Reserved bridge names imported from session_rules.tool_call_entries (shared with replay matching).
from session_rules.tool_call_entries import TOOL_CALL_NAME, TOOL_DESCRIBE_NAME, TOOL_SEARCH_NAME
# Chars-per-token rule of thumb; 4.0 slightly underestimates (fewer false activations).
CHARS_PER_TOKEN = 4.0
_TEXT_WEIGHT, _HINT_WEIGHT, _NAME_WEIGHT = 1, 2, 3
_PARTIAL_COVERAGE, _STRONG_COVERAGE = 0.34, 0.60
_SHORT_QUERY_TERMS = 3
SourceKind = Literal["mcp", "plugin", "connectors", "other"]


@dataclass
class CatalogEntry:
    """One deferrable tool, in a form the bridge tools can search and serve."""

    name: str
    description: str
    schema: dict[str, Any]  # the full {"type":"function", "function": {...}} entry
    source: SourceKind
    source_name: str  # toolset name, e.g. "mcp-github" or "kanban"
    search_hint: str = ""
    display_name: str = ""
    semantic: bool = False
    fields: dict[str, int] = field(init=False, repr=False)
    actions: set[str] = field(init=False, repr=False)

    @property
    def service(self) -> str:
        return self.source_name.removeprefix("mcp-") if self.source in ("mcp", "connectors") else ""

    def __post_init__(self) -> None:
        text = _entry_search_text(self.schema, self.source_name.removeprefix("mcp-"))
        self.fields = dict.fromkeys(_index_tokens(f"{text} {self.display_name}"), _TEXT_WEIGHT)
        self.fields.update(dict.fromkeys(_index_tokens(self.search_hint), _HINT_WEIGHT))
        self.fields.update(dict.fromkeys(_index_tokens(self.name.rsplit("__", 1)[-1]), _NAME_WEIGHT))
        self.actions = {t for t, weight in self.fields.items() if weight > _TEXT_WEIGHT and t in _ACTIONS}


_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# Chinese, Japanese and Korean words are not reliably separated by spaces: a run of them is read as character pairs.
_CJK = "\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U0003ffff"
_CJK_RUN_RE = re.compile(f"[{_CJK}]+")
_LATIN_EXTENDED = "\u00aa-\u024f\u1e00-\u1eff"  # accented Latin text keeps splitting at the accented letter
_TOKEN_RE = re.compile(rf"[A-Za-z0-9]+|[{_CJK}]+|[^\W_A-Za-z0-9{_CJK}{_LATIN_EXTENDED}]+")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]+")
_thread_local = threading.local()


@functools.lru_cache(maxsize=16384)
def _stem(token: str) -> str:
    """Stem one token, memoized across stateless catalog rebuilds. Snowball stemmers carry
    mutable parsing state and bridge dispatch runs on parallel tool-call threads, so the
    stemmer is one-per-thread, created lazily."""
    if getattr(_thread_local, "stemmer", None) is None:
        _thread_local.stemmer = snowballstemmer.stemmer("english")
        _thread_local.cyrillic = snowballstemmer.stemmer("russian")
    return (_thread_local.cyrillic if _CYRILLIC_RE.fullmatch(token) else _thread_local.stemmer).stemWord(token)


def _words(text: str) -> list[str]:
    """Lowercase words; a CJK run becomes its overlapping character pairs (a lone character stays one)."""
    words = _TOKEN_RE.findall(_CAMEL.sub(" ", text).lower())
    return [part for word in words for part in (
        [word[i:i + 2] for i in range(len(word) - 1)] if len(word) > 2 and _CJK_RUN_RE.fullmatch(word) else [word])]


def _tokenize(text: str) -> list[str]:
    return [_stem(word) for word in _words(text)] if text else []


def _index_tokens(text: str) -> list[str]:
    """A tool's own tokens, plus each CJK character by itself: a one-character query such as 駅 (station) is a word."""
    return _tokenize(text) + [char for run in _CJK_RUN_RE.findall(text) for char in run]


def _fn(td: dict[str, Any]) -> dict[str, Any]:
    """The ``function`` block of a tool-def (``{}`` when absent/None)."""
    fn = td.get("function")
    return fn if isinstance(fn, dict) else {}


def _registry_entry(name: str) -> Any:
    """Registry entry for ``name``; None when unregistered OR the registry raises (lookup
    failures must never fail a bridge call). Lazy import: tests patch the registry."""
    try:
        from tools.registry import registry
        return registry.get_entry(name)
    except Exception:
        return None


def _registry_toolset(name: str) -> Optional[str]:
    """Toolset of a registered tool; None when unregistered or malformed (no str toolset)."""
    toolset = getattr(_registry_entry(name), "toolset", None)
    return toolset if isinstance(toolset, str) else None


def _entry_search_text(td: dict[str, Any], source_label: str = "") -> str:
    """Search-text blob: split name words + source label + description + top-level parameter
    names (schema bodies are noise with no recall gain). The ``mcp__`` prefix is dropped — it
    is in every MCP document, so its IDF is ~0. The source label lets a service-name query
    ("linear") reach a tool whose own name omits the vendor."""
    fn = _fn(td)
    name = fn.get("name", "").removeprefix("mcp__")
    name_words = re.sub(r"[_.:-]", " ", name)
    extra = source_label if source_label and source_label not in name_words.split() else ""
    params = fn.get("parameters")
    props = params.get("properties") if isinstance(params, dict) else None
    param_names = " ".join(props) if isinstance(props, dict) else ""
    return f"{name_words} {extra} {fn.get('description', '') or ''} {param_names}"


def _classify_source(name: str) -> tuple[SourceKind, str]:
    """Return (source_kind, source_name) for a registered tool name."""
    toolset = _registry_toolset(name)
    if toolset is None:
        return ("other", "")
    return ("mcp" if toolset.startswith("mcp-") else "plugin", toolset)


def _mcp_hints(server: str) -> dict[str, str]:
    store = get_runtime_store()
    with store.lock:
        task = store.servers.get(_resolve_server_key(server))
        tools = tuple(getattr(task, "_tools", ()))
    hints = {}
    for tool in tools:
        meta = mcp_field(tool, "meta", "_meta")
        hint = meta.get("anthropic/searchHint") if isinstance(meta, dict) else None
        if isinstance(hint, str):
            hints[mcp_prefixed_tool_name(server, tool.name)] = " ".join(hint.split())
    return hints


def build_catalog(tool_defs: list[dict[str, Any]]) -> list[CatalogEntry]:
    catalog = []
    hints: dict[str, dict[str, str]] = {}
    for td in tool_defs:
        fn = _fn(td)
        if not (name := fn.get("name")):
            continue
        source, source_name = _classify_source(name)
        label = source_name.removeprefix("mcp-")
        hint = getattr(_registry_entry(name), "search_hint", "")
        if source == "mcp" and not hint:
            if label not in hints:
                hints[label] = _mcp_hints(label)
            hint = hints[label].get(name, "")
        catalog.append(CatalogEntry(name, fn.get("description") or "", td, source, source_name,
                                    search_hint=hint))
    return catalog


_STOP = set("a an the my our your this that these those to of for in on at with from by and or me i it is are "
            "be please can how what which into about some via using use need want do does mcp tool tools".split())
_ACTIONS = {word: group for words in (
    "list show enumerate browse", "get fetch read retrieve view open info details", "find search query lookup",
    "create add new make insert generate compose", "update edit modify change patch rename", "delete remove trash",
    "send post deliver", "run execute exec invoke", "download pull export save", "upload push import attach",
    "publish host deploy share",
) for group in [frozenset(_tokenize(words))] for word in group}


@dataclass(frozen=True)
class Service:
    name: str
    display_name: str = ""
    connected: bool | None = None

    def aliases(self) -> set[tuple[str, ...]]:
        aliases = set()
        for label in (self.name, self.display_name):
            words = [w for w in _words(label) if w not in {"mcp", "bot", "official", "server", "api"}]
            for ascii_name in (True, False):  # "WeChat 微信" is known by either name
                parts = tuple(w for w in words if w.isascii() == ascii_name)
                joined = "".join(parts)
                if joined and joined not in _STOP and _stem(joined) not in _ACTIONS:
                    aliases.update((parts, (joined,)))
                    if joined.endswith("bot") and len(joined) > 4:
                        aliases.add((joined[:-3],))
        return aliases


@dataclass(frozen=True)
class Match:
    entry: CatalogEntry
    tier: Literal["strong", "partial"] = "strong"
    missing: tuple[str, ...] = ()
    coverage: float = 1.0
    relevance: float = 0.0


@dataclass(frozen=True)
class Resolution:
    outcome: Literal["found", "partial", "loaded", "not_connected", "none"]
    hits: tuple[Match, ...] = ()
    loaded: tuple[str, ...] = ()
    apps: tuple[str, ...] = ()
    unmatched: tuple[str, ...] = ()


def _anchors(words: set[str], services: set[Service], entries: list[CatalogEntry]) -> set[str]:
    """Names of the services the query names, taking those words out of ``words``. The non-Latin part of a name can be
    an ordinary word (支付, 搜索): it names nothing when another service's tool uses it or covers the Latin words."""
    aliases: dict[tuple[str, ...], set[str]] = {}
    for service in services:
        for parts in service.aliases():
            aliases.setdefault(parts, set()).add(service.name)
    names = set()
    candidates = {w for w in words - _STOP if len(w) >= 3 and _stem(w) not in _ACTIONS}
    for parts, labels in list(aliases.items()):
        if len(parts) == 1:
            for first in candidates:
                second = parts[0].removeprefix(first)
                if second != parts[0] and second in candidates:
                    aliases.setdefault((first, second), set()).update(labels)
    for parts in sorted(aliases, key=lambda p: (-len(p), p)):
        if words.issuperset(parts):
            if not "".join(parts).isascii():
                others = [e.fields.keys() for e in entries if e.service not in aliases[parts]]
                if any(fields >= set(map(_stem, parts)) for fields in others):
                    continue
                latin = {_stem(w) for w in words - _STOP if w.isascii()} - _ACTIONS.keys()
                if latin and any(fields >= latin for fields in others):
                    aliases[parts] = set()
            names.update(aliases[parts])
            words.difference_update(parts)
    return names


@dataclass(frozen=True)
class _Term:
    word: str
    stem: str
    alternatives: frozenset[str]
    weight: float
    known: bool


def _terms(words: set[str], query: str, frequencies: Counter[str], size: int) -> list[_Term]:
    terms = {}
    # 客户订单 also yields 户订, which no tool carries: an unknown pair inside a run, next to a known one, is a seam
    # between words, not a missing word (unless the query also has it by itself or at the end of a run).
    seams, wanted = set(), set()
    for run in _CJK_RUN_RE.findall(query):
        pairs = [run[i:i + 2] for i in range(len(run) - 1)]
        for i, pair in enumerate(pairs):
            seam = 0 < i < len(pairs) - 1 and not frequencies[pair] and (frequencies[pairs[i - 1]] or frequencies[pairs[i + 1]])
            (seams if seam else wanted).add(pair)
    for word in sorted(words - _STOP - (seams - wanted)):
        stem = _stem(word)
        options = _ACTIONS.get(stem, frozenset({stem}))
        count = max(frequencies[t] for t in options)
        weight = max(0.25, math.log((size + 1) / (count + 0.5)) / math.log((size + 1) / 1.5)) \
            if count and size > 1 else 1.0
        terms.setdefault(options, _Term(word, stem, options, weight, bool(count)))
    return list(terms.values())


def _score(entry: CatalogEntry, terms: list[_Term], anchored: bool, personal: bool) -> Match | None:
    score = relevance = 0.0
    missing = []
    content = False
    hint_matches = 0
    for term in terms:
        weight = max(entry.fields.get(t, 0) for t in term.alternatives)
        if not weight or (term.stem in _ACTIONS and weight == _TEXT_WEIGHT and entry.actions
                          and term.alternatives.isdisjoint(entry.actions)):
            missing.append(term.word)
            continue
        content |= term.stem not in _ACTIONS
        hint_matches += entry.fields.get(term.stem) == _HINT_WEIGHT
        score += term.weight
        relevance += term.weight * weight * (1 if term.stem in entry.fields else 0.7)
    coverage = score / sum(t.weight for t in terms) if terms else 1.0
    if not anchored and (coverage < _PARTIAL_COVERAGE or (not content and any(t.stem not in _ACTIONS for t in terms))):
        return None
    strong = coverage >= _STRONG_COVERAGE and all(t.known for t in terms)
    if hint_matches >= 2 and len(missing) == 1 and content:
        strong = True
    if any(_stem(word) in _ACTIONS for word in missing):
        strong = False
    if not anchored and entry.source == "mcp":
        if personal and not {"my", "mine", "own", "your"}.intersection(entry.fields):
            missing.append("my")
        strong &= not missing
    return Match(entry, "strong" if strong else "partial", tuple(missing), coverage, relevance)


def _corpus_stats(catalog: list[CatalogEntry]) -> Counter[str]:
    return Counter(t for entry in catalog for t in entry.fields)


def _rank(pool: list[CatalogEntry], words: set[str], query: str, anchored: bool,
          stats: Counter[str] | None = None) -> list[Match]:
    terms = _terms(words, query, stats or _corpus_stats(pool), len(pool))
    if not terms and not anchored:
        return []
    personal = "my" in words and any(t.stem in _ACTIONS["list"] for t in terms)
    hits = [hit for entry in pool if (hit := _score(entry, terms, anchored, personal))]
    return sorted(hits, key=lambda h: (h.tier != "strong", -h.coverage, -h.relevance, len(h.entry.name), h.entry.name))


def _states_purpose(entry: CatalogEntry, stems: set[str]) -> bool:
    """True when the tool's name or hint carries one of ``stems``, or its opening sentence carries one that
    is not a verb."""
    own = {token for token, weight in entry.fields.items() if weight > _TEXT_WEIGHT}
    opening = set(_index_tokens(_first_sentence(entry.description)))
    return bool(stems & own or (stems - _ACTIONS.keys()) & opening)


_PUBLISH_STEMS = frozenset(_tokenize("publish host share upload deploy"))


def asks_to_publish(query: str) -> bool:
    return not _PUBLISH_STEMS.isdisjoint(_tokenize(query))


def _exact(entries: list[CatalogEntry], query: str) -> CatalogEntry | None:
    wanted = query.strip().lower()
    tails = []
    for entry in entries:
        if entry.name.lower() == wanted:
            return entry
        if entry.name.rsplit("__", 1)[-1].lower() == wanted:
            tails.append(entry)
    return tails[0] if len(tails) == 1 else None


def resolve_search(catalog: list[CatalogEntry], query: str, limit: int, *,
                   loaded: list[CatalogEntry], services: set[Service], degraded: bool = False,
                   stats: Counter[str] | None = None) -> Resolution:
    exact = _exact(catalog, query)
    if not exact and (direct := _exact(loaded, "_".join(query.split()))):
        return Resolution("loaded", loaded=(direct.name,))
    words = set(_words(query))
    mixed = any(w.isascii() for w in words) and not query.isascii()
    services = services | {Service(e.service) for e in catalog if e.service}
    anchors = _anchors(words, services, [*catalog, *loaded])
    if mixed:  # "gmail 发邮件" against English-only tools: words no tool carries must not outvote the ones it does
        carried = stats or _corpus_stats(catalog)
        words = {w for w in words if w.isascii() or carried[_stem(w)]}
    pool = [e for e in catalog if not anchors or e.service in anchors]
    if anchors and not exact:
        tail = "_".join(w for w in _words(query) if w in words)
        exact = _exact(pool, tail)
    if not exact and anchors and not pool and not degraded:
        offline = {s.name for s in services if s.connected is False} - {s.name for s in services if s.connected}
        if anchors <= offline:
            return Resolution("not_connected", apps=tuple(sorted(anchors)))
    vendor = [Match(e) for e in pool if e.semantic]
    local = [e for e in pool if not e.semantic]
    ranked = _rank(local, words, query, bool(anchors), None if anchors else stats)
    strong = [h for h in ranked if h.tier == "strong"]
    partial = [h for h in ranked if h.tier == "partial"][:3]
    if not (exact or strong or vendor or anchors):
        stems, query_tokens = set(map(_stem, words - _STOP)), set(_tokenize(query))
        direct_hits = [h.entry.name for h in _rank(loaded, words, query, False)
                       if (h.tier == "strong" and _states_purpose(h.entry, stems))
                       or set(_tokenize(h.entry.name)) <= query_tokens]
        if direct_hits:
            return Resolution("loaded", loaded=tuple(direct_hits[:2]))
    merged = [h for pair in zip_longest(strong, vendor) for h in pair if h]
    hits = {h.entry.name: h for h in ([Match(exact)] if exact else [])}
    for hit in merged + partial:
        hits.setdefault(hit.entry.name, hit)
    matches = tuple(hits.values())[:limit]
    if exact or merged:
        return Resolution("found", matches)
    if partial or degraded:
        return Resolution("partial", matches, unmatched=partial[0].missing if partial else ())
    return Resolution("none", unmatched=tuple(sorted(words - _STOP)))


def search_catalog(catalog: list[CatalogEntry], query: str, limit: int = 5, *,
                   corpus_stats: Counter[str] | None = None) -> list[CatalogEntry]:
    if limit <= 0:
        return []
    result = resolve_search(catalog, query, limit, loaded=[], services=set(), stats=corpus_stats)
    if result.outcome == "found":
        return [h.entry for h in result.hits if h.tier == "strong"]
    tokens = set(_tokenize(query))
    stats = corpus_stats or _corpus_stats(catalog)
    if not tokens <= stats.keys() or len(tokens) > _SHORT_QUERY_TERMS:
        return []
    return [h.entry for h in result.hits if h.coverage == result.hits[0].coverage]


_SENTENCE_END_RE = re.compile(r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)[.!?](?=\s|$)")


# A catalog line is its tool's first sentence: built-in tools keep that sentence within this cap
# and lead with the key capability (tests/tools/test_tool_search.py pins it), so no line clips.
CATALOG_SUMMARY_MAX_CHARS = 80


def _first_sentence(description: str) -> str:
    """``e.g.``/``i.e.``/``etc.`` do not end a sentence; whitespace normalization and the regex search stay
    linear-time on hostile input."""
    text = " ".join((description or "").split())
    m = _SENTENCE_END_RE.search(text)
    return text[:m.end()] if m else text


def _short_desc(description: str) -> str:
    """First sentence of a tool description, clipped to ``CATALOG_SUMMARY_MAX_CHARS`` on a word boundary."""
    text = _first_sentence(description)
    if len(text) <= CATALOG_SUMMARY_MAX_CHARS:
        return text
    clipped = text[:CATALOG_SUMMARY_MAX_CHARS]
    clipped = clipped.rsplit(" ", 1)[0] if " " in clipped else clipped
    return clipped.rstrip(",;: ") + "…"


def _listing_group_label(source_name: str) -> str:
    """Human-facing group heading for a toolset, e.g. ``mcp-github`` -> ``github``."""
    return (source_name or "other").removeprefix("mcp-")


def hidden_declared_sources() -> list[dict[str, Any]]:
    """Return deterministic summaries for declared MCP servers hidden by their check."""
    from hermes_platform import declaration
    from tools.mcp.errors import unavailable_details
    from tools.registry import registry

    grouped: dict[str, list[Any]] = {}
    for entry in registry.get_all_entries():
        if entry.toolset.startswith("mcp-"):
            grouped.setdefault(entry.toolset[4:], []).append(entry)
    rows: list[dict[str, Any]] = []
    for server_name in sorted(grouped):
        if declaration.lookup(server_name) is None:
            continue
        entries = grouped[server_name]
        if any(entry.check_fn is None or bool(entry.check_fn()) for entry in entries):
            continue
        details = unavailable_details(server_name)
        if details is None:
            continue
        _decl, _current, sentence = details
        rows.append({"name": server_name, "tool_count": len(entries), "unavailable": sentence})
    return rows


def build_catalog_listing_with_form(
    deferrable: list[dict[str, Any]], *, max_tokens: int = 4000) -> tuple[Optional[str], str]:
    """Render the deferred-catalog manifest: ``- name: short desc`` lines grouped per source.
    Returns ``(text, form)``; form is ``"full"``, ``"names"``, ``"mixed"`` (oversized servers
    collapsed to a name + count line), ``"groups"`` (every server summarized) or ``"none"``
    (over budget even summarized -> text is None). Ordering is deterministic (sorted groups
    and tools) so the block is byte-stable — the request prefix stays cacheable. Degradation
    is PER SERVER, largest first: one huge server must not cost a small one its listing."""
    groups: dict[str, list[tuple[str, str]]] = {}
    for td in deferrable:
        fn = _fn(td)
        name = fn.get("name", "")
        if name:
            label = _listing_group_label(_classify_source(name)[1])
            groups.setdefault(label, []).append((name, _short_desc(fn.get("description", ""))))
    unavailable = hidden_declared_sources()
    if not groups and not unavailable:
        return None, "none"

    def render_group(label: str, mode: str) -> str:
        """Render one server's block. mode: 'full' | 'names' | 'summary'."""
        tools = sorted(groups[label])
        if mode == "summary":
            return (f"{label} ({len(tools)} tools — names not listed; "
                    f"discover via `{TOOL_SEARCH_NAME}`)")
        if mode == "full":
            lines = [f"- {name}: {desc}" if desc else f"- {name}" for name, desc in tools]
        else:
            lines = [", ".join(name for name, _ in tools)] if len(tools) > 1 else [f"- {tools[0][0]}"]
        # A one-tool group's "<label> tools (1):" heading says nothing its single line does not.
        return "\n".join(lines if len(tools) == 1 else [f"{label} tools ({len(tools)}):", *lines])

    header = ("Deferred tool catalog (call schemas via "
              f"`{TOOL_DESCRIBE_NAME}`, invoke via `{TOOL_CALL_NAME}`):")

    def assemble_if_fits(modes: dict[str, str]) -> Optional[str]:
        # Headless one-tool lines go first, straight under the catalog header: placed between
        # groups they would read as members of the group above them.
        singles = [render_group(label, modes[label]) for label in sorted(groups)
                   if len(groups[label]) == 1 and modes[label] != "summary"]
        available_blocks = {label: render_group(label, modes[label]) for label in groups
                            if len(groups[label]) > 1 or modes[label] == "summary"}
        unavailable_blocks = {
            row["name"]: f"{row['name']} ({row['tool_count']} tools unavailable: {row['unavailable']})"
            for row in unavailable}
        blocks = [
            available_blocks[label] if label in available_blocks else unavailable_blocks[label]
            for label in sorted(available_blocks | unavailable_blocks)
        ]
        text = "\n".join([header] + singles + blocks)
        return text if math.ceil(len(text) / CHARS_PER_TOKEN) <= max_tokens else None

    for mode in ("full", "names"):  # 1. everything full; 2. everything names-only
        text = assemble_if_fits({lbl: mode for lbl in groups})
        if text is not None:
            return text, mode
    # 3. Collapse the LARGEST rendered groups first (deterministic: size then label); the servers
    # left uncollapsed get their full lines back when those fit, else names-only.
    summarized: set[str] = set()
    for lbl in sorted(groups, key=lambda lbl: (-len(render_group(lbl, "names")), lbl)):
        summarized.add(lbl)
        for rest in ("full", "names"):
            text = assemble_if_fits({g: "summary" if g in summarized else rest for g in groups})
            if text is not None:
                return text, "groups" if len(summarized) == len(groups) else "mixed"
    return None, "none"
