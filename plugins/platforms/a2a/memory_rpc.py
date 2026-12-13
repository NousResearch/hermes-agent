"""ADR-002 memory stream: the read-only ``hermes.memory.search`` RPC.

One call answers "what do the profiles I may reach remember about X?" with bounded size and
bounded time: no delegation, no run, no session, nothing to close, and no write path at all
(``ClawMemBackend`` only ever POSTs ``/retrieve``; ``FilesBackend`` only ever reads).

Shape of a call, all of it frozen by ADR-002 §3:

``handle(adapter, req_id, params, peer=..., agent=...)`` returns a finished JSON-RPC object and
**never raises** — the adapter hook calls it inside ``do_POST``, where an exception would drop the
connection instead of answering. ``agent`` (the route the request arrived on) is deliberately
ignored: the route decides reachability, ``params["agents"]`` decides scope (ADR-002 §3), so any
granted route answers the same search.

Scope comes from the adapter's grant view — ``adapter._grants.view(peer, adapter._agents)`` when
this build has grants (ADR-002 §2), and every served agent when it does not (a pre-grants build
must keep working, and grants are the *next* question after ``is_trusted_peer``, not a
replacement). An ungranted slug answers ``-32001 agent not found`` — the same answer a slug that
does not exist gets, so a peer cannot enumerate what it may not use.

Backends, chosen per profile from that profile's own ``config.yaml`` (read as a file, never by
switching the profile ContextVar — that is the multiplexing hazard ``A2ASecurityContext.capture()``
exists to avoid):

* ``ClawMemBackend`` for a profile whose ``memory.provider`` is ``clawmem``: REST
  ``POST /retrieve`` with a mandatory ``collection`` filter. The collection is the isolation
  guarantee; a profile with no collection of its own yields **zero** hits and never a widened
  query, because the shared index also holds other profiles' documents.
* ``FilesBackend`` for every other profile: ``<home>/memories/{MEMORY.md,USER.md,*.md}`` ranked by
  substring hits, heading match and file recency. No index, no embeddings, no writes.

``not_indexed`` (ADR-002 "Decisions (2026-12-13)": until a profile has its own ClawMem collection it
is reported as not indexed, never searched wider) is carried where the frozen result shape allows
it and nowhere else:

* the agent is **absent from ``agents_searched``** — the contract defines that list as "agents
  actually queried", so an unqueried agent must not appear in it;
* the audit line grows the field the ADR itself sanctions (``not_indexed=<slug,...>``);
* one WARNING per call and the ``not_indexed`` counter in :func:`stats` (see ``_bump``).

The frozen result object is *not* extended with a per-agent ``status`` key: §3 enumerates the
result's members and its invariants (``count == len(results)``, the ``agents_searched``/``truncated``
semantics) and the grants stream's tests read that exact shape. Adding ``status`` there is a
contract change, so it needs a superseding ADR, not a memory-stream commit.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from . import protocol, security

logger = logging.getLogger(__name__)

METHOD = "hermes.memory.search"

#: ``source`` values, frozen by ADR-002 §3.
SOURCE_CLAWMEM = "clawmem"
SOURCE_MEMORY_MD = "memory_md"
SOURCE_USER_MD = "user_md"
SOURCE_MEMORIES_FILE = "memories_file"

#: ADR-002 §3 bounds: query length, and ``limit`` (hits *per agent*).
MAX_QUERY_CHARS, MIN_LIMIT, MAX_LIMIT, DEFAULT_LIMIT = 1000, 1, 20, 5
#: Contract: ``title`` is redacted and ≤200 chars; ``snippet`` is redacted and ≤``snippet_chars``.
TITLE_CHARS = 200
#: ``plugins.clawmem.serve_port`` → ``CLAWMEM_SERVE_PORT`` → this (ADR-002 §Memory search).
DEFAULT_CLAWMEM_PORT = 7438
#: The default profile's collection; every other profile is ``hermes-memories-<profile>``.
DEFAULT_COLLECTION = "hermes-memories"
#: ``GET /collections`` memo window: an existence check, not a hot path.
_COLLECTIONS_TTL = 60.0
#: A holder document larger than this is skipped rather than read (the fallback must be instant).
_MAX_MEMORY_FILE_BYTES = 512 * 1024


# --------------------------------------------------------------------------- errors


class Invalid(Exception):
    """Bad request params — answered with ``-32602 ERR_INVALID_PARAMS`` and the message."""


class UnknownAgent(Exception):
    """A named slug that is unknown *or* ungranted — answered with ``-32001 agent not found``."""


class NotIndexed(Exception):
    """The profile has no ClawMem collection of its own yet: zero hits, never a wider query."""


class BackendError(Exception):
    """A backend failed or timed out: it contributes nothing and bumps the error counter."""


# --------------------------------------------------------------------------- caps


@dataclass(frozen=True)
class Caps:
    """Bounded-work knobs for one call: ``platforms.a2a.memory``, then env, then the ADR defaults.

    Env overrides are read through :func:`security._startup_env` so a secondary multiplex profile
    does not inherit the launch profile's values — the same rule the adapter's port uses.
    """

    limit: int = DEFAULT_LIMIT
    max_agents: int = 8
    max_results: int = 40
    snippet_chars: int = 600
    max_bytes: int = 32768
    timeout: float = 3.0
    total_timeout: float = 8.0
    workers: int = 4

    @classmethod
    def resolve(cls, adapter: Optional[Any] = None) -> Caps:
        values: dict[str, Any] = {
            "limit": DEFAULT_LIMIT, "max_agents": 8, "max_results": 40, "snippet_chars": 600,
            "max_bytes": 32768, "timeout": 3.0, "total_timeout": 8.0, "workers": 4,
        }
        configured = _memory_config(adapter)
        for key, raw in configured.items():
            if key in values:
                values[key] = raw
        for key, env_name in _CAP_ENV.items():
            if (raw := security._startup_env(env_name)) != "":
                values[key] = raw
        return cls(
            limit=min(MAX_LIMIT, max(MIN_LIMIT, _as_int(values["limit"], DEFAULT_LIMIT))),
            max_agents=max(1, min(64, _as_int(values["max_agents"], 8))),
            max_results=max(1, min(200, _as_int(values["max_results"], 40))),
            snippet_chars=max(80, min(4000, _as_int(values["snippet_chars"], 600))),
            max_bytes=max(2048, min(1 << 20, _as_int(values["max_bytes"], 32768))),
            timeout=max(0.2, min(30.0, _as_float(values["timeout"], 3.0))),
            total_timeout=max(0.5, min(60.0, _as_float(values["total_timeout"], 8.0))),
            workers=max(1, min(16, _as_int(values["workers"], 4))),
        )


_CAP_ENV = {
    "max_agents": "A2A_MEMORY_MAX_AGENTS",
    "max_results": "A2A_MEMORY_MAX_RESULTS",
    "snippet_chars": "A2A_MEMORY_SNIPPET_CHARS",
    "max_bytes": "A2A_MEMORY_MAX_BYTES",
    "timeout": "A2A_MEMORY_TIMEOUT",
    "total_timeout": "A2A_MEMORY_TOTAL_TIMEOUT",
    "workers": "A2A_MEMORY_WORKERS",
}


def _memory_config(adapter: Optional[Any]) -> dict[str, Any]:
    """``platforms.a2a.memory`` for this adapter, or ``{}``.

    ``PlatformConfig.from_dict`` promotes a platform block's non-typed keys into ``extra``, so the
    block arrives here as ``extra["memory"]``. Read defensively: this module must work against any
    adapter shape (and against the fakes the tests use).
    """
    extra = getattr(getattr(adapter, "config", None), "extra", None)
    if not isinstance(extra, dict):
        return {}
    memory = extra.get("memory")
    return memory if isinstance(memory, dict) else {}


def _as_int(value: Any, default: int) -> int:
    """Integer from config/env, ``default`` on anything unparsable (never raises).

    A JSON ``5.0`` is accepted as ``5`` (an integral float is an integer for every purpose here);
    ``5.5`` is not.
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value.is_integer() else default
    try:
        return int(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return default


def _as_float(value: Any, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value).strip())
    except (TypeError, ValueError, AttributeError):
        return default


#: Per-call bookkeeping tests assert on, and the only place ``not_indexed`` is counted besides the
#: log: the frozen result shape has no room for it (see the module docstring).
stats: dict[str, int] = {"searches": 0, "hits": 0, "not_indexed": 0, "errors": 0, "truncated": 0}
_stats_lock = threading.Lock()


def _count(field_name: str, amount: int = 1) -> None:
    with _stats_lock:
        stats[field_name] = stats.get(field_name, 0) + amount


def _bump(name: str, amount: int = 1) -> None:
    """Increment a frozen counter **if this build exposes it**, else do nothing.

    The four ``a2a_memory_*`` counters are added to ``protocol.Metrics._COUNTERS`` by the grants
    stream (ADR-002 §6); the memory stream must never edit ``protocol.py``, and must not fail on a
    build where they are absent.
    """
    metrics = getattr(protocol, "metrics", None)
    if metrics is None or not hasattr(metrics, name):
        return
    try:
        setattr(metrics, name, int(getattr(metrics, name) or 0) + amount)
    except Exception:  # a metrics object we do not own must never break the RPC
        logger.debug("A2A memory: cannot increment %s", name, exc_info=True)


def _bump_peer(peer: str, field_name: str, amount: int = 1) -> None:
    """Best-effort ``metrics.per_peer[peer][field]`` — only for an entry grants already created.

    Creating the entry here would bypass the 64-identity bound and its eviction, which belong to
    the grants module; an absent entry is simply left alone.
    """
    per_peer = getattr(getattr(protocol, "metrics", None), "per_peer", None)
    if not peer or not isinstance(per_peer, dict):
        return
    entry = per_peer.get(peer)
    if isinstance(entry, dict) and field_name in entry:
        entry[field_name] = _as_int(entry.get(field_name), 0) + amount


# --------------------------------------------------------------------------- hits


@dataclass(frozen=True)
class Hit:
    """One memory hit, before redaction/truncation (see :func:`_finalize`)."""

    agent: str
    source: str
    document: str
    title: str
    snippet: str
    score: float


class Backend:
    """Read-only memory source for one agent: ``search(query, limit) -> list[Hit]``."""

    def search(self, query: str, limit: int) -> list[Hit]:
        raise NotImplementedError


# --------------------------------------------------------------------------- files backend


class FilesBackend(Backend):
    """``<home>/memories`` holder documents, ranked without an index.

    Scope is exactly ``memories/MEMORY.md``, ``memories/USER.md`` and the sibling ``*.md`` holder
    documents — the files ``agent/learning_mutations._MEMORY_FILES`` names. Nothing outside that
    directory is read, and every ``document`` returned is a bare file name, so no host path can
    reach the payload.
    """

    def __init__(self, agent: str, home: Path, *, timeout: float = 3.0) -> None:
        self.agent = agent
        self.home = Path(home)
        self.timeout = float(timeout)

    def documents(self) -> list[tuple[Path, str]]:
        """``(path, source)`` for every readable holder document, ``MEMORY.md``/``USER.md`` first."""
        memories = self.home / "memories"
        try:
            entries = [p for p in sorted(memories.iterdir(), key=lambda p: p.name)
                       if p.is_file() and p.suffix.lower() == ".md"]
        except OSError:
            return []
        ordered: list[tuple[Path, str]] = []
        for path, source in ((memories / "MEMORY.md", SOURCE_MEMORY_MD),
                             (memories / "USER.md", SOURCE_USER_MD)):
            if path.is_file():
                ordered.append((path, source))
        for path in entries:
            if path.name not in ("MEMORY.md", "USER.md"):
                ordered.append((path, SOURCE_MEMORIES_FILE))
        return ordered

    def search(self, query: str, limit: int) -> list[Hit]:
        deadline = time.monotonic() + self.timeout
        needle = query.casefold()
        words = [w for w in needle.split() if w]
        hits: list[Hit] = []
        for path, source in self.documents():
            if time.monotonic() > deadline:
                break
            try:
                stat = path.stat()
                if stat.st_size > _MAX_MEMORY_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            score, snippet, heading = _rank_file(text, needle, words, stat.st_mtime)
            if score <= 0.0:
                continue
            hits.append(Hit(agent=self.agent, source=source, document=path.name,
                            title=heading or path.name, snippet=snippet, score=score))
        hits.sort(key=lambda h: (-h.score, h.document))
        return hits[:limit]


def _rank_file(text: str, needle: str, words: list[str], mtime: float) -> tuple[float, str, str]:
    """``(score, snippet, heading)`` for one document; ``score == 0`` means "no match"."""
    lines = text.splitlines()
    body = text.casefold()
    heading = next((ln.lstrip("#").strip() for ln in lines if ln.lstrip().startswith("#")), "")
    whole = body.count(needle) if needle else 0
    word_hits = sum(body.count(w) for w in words) if words else 0
    heading_bonus = 5.0 if heading and needle in heading.casefold() else 0.0
    # A structural line (heading / bullet) that names the query outranks a bare mention in prose.
    line_bonus = 3.0 if any(needle in ln.casefold() and ln.lstrip()[:1] in {"#", "-", "*"}
                            for ln in lines) else 0.0
    if not (whole or word_hits or heading_bonus):
        return 0.0, "", heading
    recency = _recency_bonus(mtime)
    score = 3.0 * min(whole, 5) + 1.0 * min(word_hits, 10) + heading_bonus + line_bonus + recency
    return score, _snippet_around(lines, needle), heading


def _recency_bonus(mtime: float, *, window: float = 365 * 86_400.0) -> float:
    """Up to +1.0 for a file touched within the window; older files fade to 0 (never negative)."""
    try:
        age = max(0.0, time.time() - float(mtime))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, 1.0 - age / window))


def _snippet_around(lines: list[str], needle: str, *, window: int = 14) -> str:
    """Raw text from the first matching line onward; redaction/truncation happen in ``_finalize``."""
    for index, line in enumerate(lines):
        if needle and needle in line.casefold():
            return "\n".join(lines[index:index + window]).strip()
    return "\n".join(lines[:window]).strip()


# --------------------------------------------------------------------------- clawmem backend


class ClawMemBackend(Backend):
    """REST ``POST /retrieve`` against one profile's ClawMem server, one collection filter.

    ``collection`` is mandatory and is the isolation guarantee: the shared index also holds other
    profiles' memories, ``agent-memory``/``obsidian-vault``/the semantic prompt cache, so an
    unfiltered request would rank and return documents the caller may not see. A profile whose
    collection does not exist yet raises :class:`NotIndexed` instead of querying.
    """

    def __init__(self, agent: str, *, port: int, collections: tuple[str, ...], token: str = "",
                 timeout: float = 3.0, host: str = "127.0.0.1") -> None:
        self.agent = agent
        self.port = int(port)
        self.collections = tuple(c for c in collections if c)
        self.token = token
        self.timeout = float(timeout)
        self.host = host

    def search(self, query: str, limit: int) -> list[Hit]:
        if not self.collections:  # a profile with no collection has zero hits, never a wider query
            raise NotIndexed(f"{self.agent}: no ClawMem collection configured")
        known = _known_collections(self.host, self.port, self.token, self.timeout)
        if known is not None and not any(c in known for c in self.collections):
            raise NotIndexed(f"{self.agent}: collection {','.join(self.collections)} not indexed")
        payload = self._post("/retrieve", {"query": query, "mode": "hybrid",
                                          "collection": ",".join(self.collections),
                                          "compact": True, "limit": int(limit)})
        results = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(results, list):
            raise BackendError(f"{self.agent}: /retrieve answered without a results list")
        hits: list[Hit] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            hits.append(Hit(agent=self.agent, source=SOURCE_CLAWMEM,
                            document=_relative_path(str(item.get("path") or ""), self.collections),
                            title=str(item.get("title") or ""),
                            snippet=str(item.get("snippet") or ""),
                            score=_as_float(item.get("score"), 0.0)))
        hits.sort(key=lambda h: (-h.score, h.document))
        return hits[:limit]

    def _post(self, path: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:  # sent exactly as the provider's _rest_call() would
            headers["Authorization"] = f"Bearer {self.token}"
        request = urllib.request.Request(f"http://{self.host}:{self.port}{path}", method="POST",
                                         data=json.dumps(body).encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            raise BackendError(f"{self.agent}: ClawMem {path} answered HTTP {exc.code}") from None
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise BackendError(f"{self.agent}: ClawMem {path} unreachable ({exc})") from None
        try:
            payload = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            raise BackendError(f"{self.agent}: ClawMem {path} returned non-JSON") from None
        if not isinstance(payload, dict):
            raise BackendError(f"{self.agent}: ClawMem {path} returned a non-object")
        return payload


def _relative_path(raw: str, collections: tuple[str, ...]) -> str:
    """Collection-relative document name: ``hermes-memories/foo.md`` → ``foo.md``.

    ClawMem returns ``<collection>/<relative path>``; a bare relative path passes through. An
    absolute path — which must never reach a peer — is reduced to its base name, so no host path
    and no home directory can appear in the payload.
    """
    path = (raw or "").strip().replace("\\", "/")
    absolute = path.startswith(("/", "~")) or (len(path) > 1 and path[1] == ":")
    for collection in collections:
        prefix = f"{collection}/"
        if path.startswith(prefix):
            path, absolute = path[len(prefix):], False
            break
    if absolute:
        path = path.rsplit("/", 1)[-1]
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/").strip()
    return path or "memory"


#: ``GET /collections`` memo, keyed by ``host:port``: ``None`` means "unknown, assume indexed".
_collections_cache: dict[str, tuple[float, Optional[frozenset[str]]]] = {}
_collections_lock = threading.Lock()


def _known_collections(host: str, port: int, token: str, timeout: float) -> Optional[frozenset[str]]:
    """Collection names on that ClawMem server, memoised; ``None`` when it cannot be determined.

    This is what makes ``not_indexed`` reportable: ``POST /retrieve`` with an unknown collection
    answers ``count: 0`` (verified against ClawMem v0.11.0), which is indistinguishable from "no
    matches". The probe is read-only, cached for ``_COLLECTIONS_TTL``, and a failure degrades to
    "assume indexed" — the query is still collection-filtered, so it cannot widen either way.
    """
    key = f"{host}:{int(port)}"
    now = time.monotonic()
    with _collections_lock:
        cached = _collections_cache.get(key)
        if cached is not None and (now - cached[0]) < _COLLECTIONS_TTL:
            return cached[1]
    names = _get_collections(host, port, token, timeout)
    with _collections_lock:
        _collections_cache[key] = (now, names)
    return names


def _get_collections(host: str, port: int, token: str, timeout: float) -> Optional[frozenset[str]]:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"http://{host}:{int(port)}/collections", headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except (urllib.error.URLError, OSError, ValueError):
        return None
    entries = payload.get("collections") if isinstance(payload, dict) else payload
    if not isinstance(entries, list):
        return None
    return frozenset(str(e.get("name")) for e in entries
                     if isinstance(e, dict) and str(e.get("name") or "").strip())


def reset_collection_cache() -> None:
    """Drop the memoised ``GET /collections`` answer (tests, and a rollout that just added one)."""
    with _collections_lock:
        _collections_cache.clear()


# --------------------------------------------------------------------------- profile wiring


def _profile_home(profile: str) -> Optional[Path]:
    """A profile name → its HERMES_HOME directory, without touching the profile ContextVar."""
    try:
        from hermes_cli.profiles import get_profile_dir
        return Path(get_profile_dir(profile or "default"))
    except Exception:  # pragma: no cover - only outside a Hermes install
        pass
    try:
        from hermes_constants import get_hermes_home
        root = Path(get_hermes_home())
    except Exception:  # pragma: no cover
        return None
    canonical = (profile or "default").strip()
    return root if canonical in ("", "default", "root") else root / "profiles" / canonical


def _profile_config(home: Path) -> dict[str, Any]:
    """That profile's ``config.yaml`` as a dict, read as a file (never through the scope)."""
    try:
        from hermes_cli.config_backend import read_config_doc
        data = read_config_doc(home / "config.yaml") or {}
    except Exception:  # absent, unreadable, or invalid YAML: no config is "no clawmem provider"
        return {}
    return data if isinstance(data, dict) else {}


def _profile_env(home: Path) -> dict[str, str]:
    """That profile's ``.env`` as a dict, parsed by the one shared tokenizer; ``{}`` if absent."""
    try:
        from agent.secret_scope import load_env_file
        return load_env_file(home / ".env") or {}
    except Exception:  # pragma: no cover
        return {}


def _dig(config: dict[str, Any], *keys: str) -> Any:
    node: Any = config
    for key in keys:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def _memory_provider(home: Path) -> str:
    """That profile's external ``memory.provider`` name (``""`` for the built-in store)."""
    try:
        from hermes_cli.profile_memory_config import active_memory_provider
        return active_memory_provider(_profile_config(home)) or ""
    except Exception:  # pragma: no cover
        return ""


def _clawmem_port(home: Path, env: dict[str, str]) -> int:
    """``plugins.clawmem.serve_port`` → ``CLAWMEM_SERVE_PORT`` in that profile's ``.env`` → 7438."""
    configured = _dig(_profile_config(home), "plugins", "clawmem", "serve_port")
    port = _as_int(configured, 0) or _as_int(env.get("CLAWMEM_SERVE_PORT"), 0)
    return port if 0 < port < 65536 else DEFAULT_CLAWMEM_PORT


def _clawmem_collections(profile: str, home: Path, env: dict[str, str]) -> tuple[str, ...]:
    """The collection(s) this profile's memory lives in: configured, else the naming convention.

    ``plugins.clawmem.collections`` (list or comma string) or ``CLAWMEM_COLLECTIONS`` in the
    profile's ``.env`` overrides it; otherwise ``hermes-memories`` for the default profile and
    ``hermes-memories-<profile>`` for every other one — the names the rollout creates.
    """
    configured = _dig(_profile_config(home), "plugins", "clawmem", "collections")
    raw: Any = configured if configured else env.get("CLAWMEM_COLLECTIONS")
    names = [raw] if isinstance(raw, str) else list(raw) if isinstance(raw, list) else []
    parts: list[str] = []
    for entry in names:
        parts.extend(str(entry).split(","))
    cleaned = tuple(p.strip() for p in parts if p.strip())
    if cleaned:
        return cleaned
    canonical = (profile or "default").strip().strip("/") or "default"
    if canonical in ("default", "root"):
        return (DEFAULT_COLLECTION,)
    return (f"{DEFAULT_COLLECTION}-{canonical}",)


def _backend_for(slug: str, agent: dict, caps: Caps) -> Optional[Backend]:
    """Pick the read backend for one served agent's profile; ``None`` when it has no home."""
    profile = str(agent.get("profile") or slug or "default").strip() or "default"
    home = _profile_home(profile)
    if home is None:
        return None
    if _memory_provider(home) == "clawmem":
        env = _profile_env(home)
        return ClawMemBackend(slug, port=_clawmem_port(home, env),
                              collections=_clawmem_collections(profile, home, env),
                              token=env.get("CLAWMEM_API_TOKEN", "").strip(),
                              timeout=caps.timeout)
    return FilesBackend(slug, home, timeout=caps.timeout)


# --------------------------------------------------------------------------- grants


def _slug(value: str) -> str:
    """Canonical grant slug: ``""``, ``root`` and ``default`` all name the root route."""
    slug = str(value or "").strip().strip("/")
    return "default" if slug in ("", "default", "root") else slug


def _granted_agents(adapter: Any, peer: str) -> Optional[dict[str, dict]]:
    """The served agents this identity may reach, keyed by canonical slug; ``None`` = unknown.

    ``adapter._grants.view(peer, adapter._agents)`` is the single source of truth (ADR-002 §2: a
    peer's granted set *is* its view of ``_agents``). A build without grants falls back to every
    served agent — the pre-grants reach, which is what a grants-only rollout preserves with
    ``default_grants: ["*"]`` anyway. Any failure resolving the view fails **closed** and says so
    (``None``): an empty dict would read as "you may search nothing", which is a different and
    misleading answer.
    """
    agents = getattr(adapter, "_agents", None) or {}
    served = {_slug(k): v for k, v in agents.items() if isinstance(v, dict)}
    grants = getattr(adapter, "_grants", None)
    if grants is None:
        return served
    try:
        try:
            view = grants.view(peer, agents)
        except TypeError:  # a build whose view() takes the identity alone
            view = grants.view(peer)
    except Exception:
        logger.warning("A2A memory: grant view failed for peer %r — failing closed", peer,
                       exc_info=True)
        return None
    if not isinstance(view, dict):
        logger.warning("A2A memory: grant view for peer %r is not a mapping — failing closed", peer)
        return None
    return {_slug(k): (v if isinstance(v, dict) else served.get(_slug(k), {}))
            for k, v in view.items()}


def _scope(requested: Optional[list[str]], granted: dict[str, dict], caps: Caps) -> list[str]:
    """Which granted slugs this call searches; raises :class:`Invalid`/:class:`UnknownAgent`."""
    if not requested:
        scoped = sorted(granted)[: caps.max_agents]
        if len(granted) > len(scoped):
            logger.info("A2A memory: scope capped at %d of %d granted agents", len(scoped), len(granted))
        return scoped
    if len(requested) > caps.max_agents:
        raise Invalid(f"too many agents (max {caps.max_agents})")
    scoped: list[str] = []
    for raw in requested:
        slug = _slug(raw)
        # Unknown and ungranted are the same answer on purpose: a peer must not be able to
        # enumerate what it may not use by watching one error differ from the other.
        if slug not in granted:
            raise UnknownAgent(slug)
        if slug not in scoped:
            scoped.append(slug)
    return scoped


# --------------------------------------------------------------------------- validation


def _validate(params: Any, caps: Caps) -> tuple[str, int, Optional[list[str]]]:
    """``(query, limit, agents)`` per ADR-002 §3; raises :class:`Invalid` with a specific message."""
    if not isinstance(params, dict):
        raise Invalid("params must be an object")
    raw_query = params.get("query")
    if not isinstance(raw_query, str) or not raw_query.strip():
        raise Invalid("query is required")
    query = raw_query.strip()
    if len(query) > MAX_QUERY_CHARS:
        raise Invalid(f"query is too long (max {MAX_QUERY_CHARS} characters)")
    return query, _validate_limit(params.get("limit"), caps.limit), _validate_agents(params.get("agents"))


def _validate_limit(raw: Any, default: int) -> int:
    if raw is None:
        return min(MAX_LIMIT, max(MIN_LIMIT, default))
    if isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        raise Invalid(f"limit must be an integer between {MIN_LIMIT} and {MAX_LIMIT}")
    limit = _as_int(raw, -1)
    if limit < MIN_LIMIT or limit > MAX_LIMIT:
        raise Invalid(f"limit must be between {MIN_LIMIT} and {MAX_LIMIT}")
    return limit


def _validate_agents(raw: Any) -> Optional[list[str]]:
    if raw is None:
        return None
    if isinstance(raw, str):
        names = [part.strip() for part in raw.split(",")]
    elif isinstance(raw, list):
        names = []
        for item in raw:
            if not isinstance(item, str):
                raise Invalid("agents must be a list of slugs")
            names.append(item.strip())
    else:
        raise Invalid("agents must be a list of slugs")
    cleaned = [n for n in names if n]
    return cleaned or None


# --------------------------------------------------------------------------- search


def _safe_search(slug: str, backend: Backend, query: str, limit: int) -> tuple[str, Any]:
    """One backend call, classified — exceptions never cross the pool boundary unlabelled."""
    try:
        return "ok", backend.search(query, limit)
    except NotIndexed as exc:
        return "not_indexed", str(exc)
    except BackendError as exc:
        return "error", str(exc)
    except Exception as exc:
        # A backend must never break the RPC; the message stays out of the query's way.
        logger.debug("A2A memory: backend %s raised", slug, exc_info=True)
        return "error", f"{slug}: {exc}"


def _search_all(slugs: list[str], granted: dict[str, dict], query: str, limit: int,
                caps: Caps) -> tuple[dict[str, list[Hit]], list[str], int, list[str]]:
    """Fan out over the scoped agents on a bounded pool, inside ``total_timeout``.

    Returns ``(hits per agent, agents actually queried, error count, not-indexed slugs)``. A
    backend that misses the whole budget is abandoned (``shutdown(wait=False)``) so the RPC cannot
    outlive its deadline whatever a ClawMem instance does, and counts as an error.
    """
    plan: list[tuple[str, Backend]] = []
    errors, not_indexed = 0, []
    for slug in slugs:
        try:
            backend = _backend_for(slug, granted.get(slug) or {}, caps)
        except Exception:
            logger.warning("A2A memory: no backend for agent %r", slug, exc_info=True)
            errors += 1
            continue
        if backend is None:
            errors += 1
            continue
        plan.append((slug, backend))
    if not plan:
        return {}, [], errors, not_indexed

    per_agent: dict[str, list[Hit]] = {}
    outcomes: dict[str, tuple[str, Any]] = {}
    lost: list[str] = []
    pool = ThreadPoolExecutor(max_workers=max(1, min(caps.workers, len(plan))),
                             thread_name_prefix="a2a-memory")
    try:
        futures = {pool.submit(_safe_search, slug, backend, query, limit): slug
                   for slug, backend in plan}
        done, pending = wait(futures, timeout=caps.total_timeout)
        for future in pending:
            future.cancel()
            lost.append(futures[future])
            logger.warning("A2A memory: backend for %r missed the %.1fs total budget",
                           futures[future], caps.total_timeout)
        for future in done:
            try:
                outcomes[futures[future]] = future.result()
            except Exception:  # pragma: no cover - _safe_search already classifies
                outcomes[futures[future]] = ("error", "backend failed")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)

    # Scope order, not completion order: ``agents_searched`` and the merge order must not depend on
    # which backend answered first (that would reorder results between two identical calls).
    # A timed-out backend is still listed: it *was* searched, it just answered nothing (§3).
    searched: list[str] = []
    for slug in slugs:
        if slug in lost:
            errors += 1
            searched.append(slug)
            continue
        outcome, value = outcomes.get(slug, ("error", "no result"))
        if outcome == "not_indexed":
            not_indexed.append(slug)
            logger.warning("A2A memory: agent %r is not indexed (%s) — zero hits, no wider query",
                           slug, value)
            continue
        searched.append(slug)
        if outcome == "error":
            errors += 1
            logger.warning("A2A memory: backend for %r failed: %s", slug, value)
            continue
        per_agent[slug] = [hit for hit in value if isinstance(hit, Hit)]
    return per_agent, searched, errors, not_indexed


def _merge(per_agent: dict[str, list[Hit]], order: list[str], caps: Caps,
           limit: int) -> tuple[list[Hit], bool]:
    """Round-robin merge, one hit per agent per pass, so no profile can fill every slot.

    Scores are not comparable across backends (ClawMem's hybrid score is not a substring count),
    which is why this is round-robin and not a global sort; inside one agent the order is score
    descending, then document path, then slug. ``limit`` is the *request's* per-agent limit — the
    number the backends were asked for — so "a full page" is measured against what was requested,
    not against the configured default.
    """
    queues = {slug: sorted(hits, key=lambda h: (-h.score, h.document, h.agent))
              for slug, hits in per_agent.items()}
    taken = dict.fromkeys(queues, 0)
    limits = {slug: min(len(hits), limit) for slug, hits in queues.items()}
    merged: list[Hit] = []
    clipped = False
    while len(merged) < caps.max_results:
        progressed = False
        for slug in order:
            queue = queues.get(slug)
            if not queue or taken[slug] >= limits[slug]:
                continue
            merged.append(queue[taken[slug]])
            taken[slug] += 1
            progressed = True
            if len(merged) >= caps.max_results:
                break
        if not progressed:
            break
    if len(merged) >= caps.max_results and any(taken[s] < limits[s] for s in queues):
        clipped = True
    # A full page from a backend is treated as "it may have had more": the frozen
    # ``search() -> list[Hit]`` interface carries no count channel, so over-reporting ``truncated``
    # is the only honest option (never under-reporting).
    if any(len(hits) >= limit for hits in per_agent.values()):
        clipped = True
    return merged, clipped


def _finalize(hit: Hit, caps: Caps) -> dict[str, Any]:
    """The wire shape of one hit: redacted before it is serialized, and capped."""
    return {"agent": hit.agent, "source": hit.source, "document": hit.document,
            "title": security.redact_outbound(hit.title)[:TITLE_CHARS],
            "snippet": security.redact_outbound(hit.snippet)[: caps.snippet_chars],
            "score": round(float(hit.score), 4)}


def _serialized_size(payload: dict[str, Any]) -> int:
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def _fit_bytes(payload: dict[str, Any], caps: Caps) -> tuple[dict[str, Any], bool]:
    """Drop trailing hits until the serialized result fits ``max_bytes``; flags what it dropped."""
    if _serialized_size(payload) <= caps.max_bytes:
        return payload, False
    results = list(payload["results"])
    while results:
        results.pop()
        candidate = {**payload, "results": results, "count": len(results), "truncated": True}
        if _serialized_size(candidate) <= caps.max_bytes:
            return candidate, True
    return {**payload, "results": [], "count": 0, "truncated": True}, True


def _audit(peer: str, query: str, scoped: list[str], hits: int, truncated: bool,
           not_indexed: list[str]) -> None:
    """One audit line per search: identity, scope, count — never a snippet, never an absolute path."""
    summary = (f"query={security.redact_outbound(query)[:200]} agents={','.join(scoped)} "
               f"hits={hits} truncated={str(bool(truncated)).lower()}")
    if not_indexed:
        summary += f" not_indexed={','.join(not_indexed)}"
    security.audit("memory-search", peer, "", summary)


# --------------------------------------------------------------------------- entry point


def handle(adapter: Any, req_id: Any, params: Any, *, peer: str, agent: Optional[dict] = None) -> dict:
    """Serve one ``hermes.memory.search`` call. Returns a JSON-RPC result or error; never raises.

    ``agent`` is the route the request arrived on. It is accepted and ignored on purpose: the route
    decides whether the peer may talk to this server at all, ``params["agents"]`` decides scope
    (ADR-002 §3, "served on any granted route; the route does not scope the search").
    """
    try:
        caps = Caps.resolve(adapter)
        try:
            query, limit, requested = _validate(params, caps)
        except Invalid as exc:
            return protocol.jsonrpc_error(req_id, protocol.ERR_INVALID_PARAMS, str(exc))
        granted = _granted_agents(adapter, peer)
        if granted is None:
            # The grant view is unusable: answer an error instead of an empty, misleading result.
            _count("errors")
            return protocol.jsonrpc_error(req_id, -32603, "internal error")
        try:
            scoped = _scope(requested, granted, caps)
        except Invalid as exc:
            return protocol.jsonrpc_error(req_id, protocol.ERR_INVALID_PARAMS, str(exc))
        except UnknownAgent:
            return protocol.jsonrpc_error(req_id, protocol.ERR_TASK_NOT_FOUND, "agent not found")

        per_agent, searched, errors, not_indexed = _search_all(
            scoped, granted, query, limit, caps)
        hits, clipped = _merge(per_agent, searched, caps, limit)
        payload = {"query": query, "results": [_finalize(hit, caps) for hit in hits],
                   "agents_searched": searched, "count": len(hits), "truncated": clipped}
        payload, over_budget = _fit_bytes(payload, caps)
        truncated = bool(payload["truncated"] or over_budget)
        payload["truncated"] = truncated

        _count("searches")
        _count("hits", int(payload["count"]))
        _count("errors", errors)
        _count("not_indexed", len(not_indexed))
        if truncated:
            _count("truncated")
        _bump("a2a_memory_searches_total")
        _bump_peer(peer, "searches")
        _bump_peer(peer, "hits", int(payload["count"]))
        if errors:
            _bump("a2a_memory_search_errors_total", errors)
            _bump_peer(peer, "errors", errors)
        if truncated:
            _bump("a2a_memory_search_truncated_total")
        _audit(peer, query, scoped, int(payload["count"]), truncated, not_indexed)
        return protocol.jsonrpc_result(req_id, {**payload, "truncated": truncated})
    except Exception:
        # The contract is "never raises": do_POST has nowhere to put an escaping exception.
        logger.exception("A2A memory: hermes.memory.search failed")
        _count("errors")
        _bump("a2a_memory_search_errors_total")
        # JSON-RPC's own internal-error code: ADR-002 freezes the *A2A* error surface, and this path
        # is a bug in our code, not a refusal a peer can act on.
        return protocol.jsonrpc_error(req_id, -32603, "internal error")
