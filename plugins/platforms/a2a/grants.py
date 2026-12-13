"""Per-client agent grants (ADR-002): which served agents one authenticated peer may reach.

A grant is *policy*, not a secret: the table lives beside the agent table it refers to
(``platforms.a2a.extra.peers``), a peer key is the identity ``A2ASecurityContext.authenticate()``
produces (an ``A2A_PEER_TOKENS`` name, or the ``ip:<addr>`` a shared ``A2A_BEARER_TOKEN`` yields),
and ``*`` means every served agent — expanded at call time, so an agent added to
``extra.agents`` later is covered without re-reading the config.

One rule, no second source of truth: a peer's granted set *is* its view of the served-agent table
(``view``), so ``GET /`` ``served_agents``, the Agent Card's URL, tenant routing and SendMessage all
agree by construction. An agent a peer is not granted is indistinguishable from one that does not
exist: the route simply is not served on that connection.

Fail closed everywhere: a missing ``default_grants`` is ``[]``, an unparsable value is ``[]`` (one
WARNING, never ``*``), and grants are not consulted at all when ``localhost_only()`` — there the
socket is the credential, exactly as ``is_trusted_peer()`` already treats it.
"""

from __future__ import annotations

import logging
import re
from typing import Callable, Iterable, Optional

from . import protocol

logger = logging.getLogger(__name__)

WILDCARD = "*"
#: The canonical spelling of the root route in a grant list (``""``, ``default`` and ``root`` in).
ROOT_SLUG = "default"
_ROOT_SPELLINGS = frozenset({"", ROOT_SLUG, "root"})
#: A slug is one URL path segment: no slashes, no spaces, no separators of the grants grammar.
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
#: ``|`` is the env spelling's slug separator, ``,`` the config string's; a value may use either.
_VALUE_SPLIT_RE = re.compile(r"[|,]")


def canonical_slug(slug: str) -> str:
    """``""`` / ``default`` / ``root`` (``/``-wrapped too) are one slug: ``default``."""
    value = str(slug or "").strip().strip("/")
    return ROOT_SLUG if value in _ROOT_SPELLINGS else value


def _grant_set(raw: object) -> Optional[frozenset[str]]:
    """Parse one grant value into a slug set; ``None`` means unparsable (caller fails closed).

    Accepts ``"*"``, a list of slugs, or a comma/pipe separated string (ADR-002 load rules 1-2).
    A ``*`` anywhere collapses the set to ``{*}`` — it is a wildcard over the table, never a
    snapshot of it.
    """
    if raw is None:
        return frozenset()
    from_string = isinstance(raw, str)
    if from_string:
        tokens: Iterable[object] = [t for t in _VALUE_SPLIT_RE.split(raw) if t.strip()]
    elif isinstance(raw, (list, tuple, set, frozenset)):
        tokens = list(raw)
    else:
        return None  # a mapping, a number, ... — not a grant list
    granted: set[str] = set()
    for token in tokens:
        if not isinstance(token, str):
            return None
        value = token.strip()
        if not value:
            # An explicit "" / "/" names the root agent; in a string it is a separator artefact.
            if not from_string:
                granted.add(ROOT_SLUG)
            continue
        if value == WILDCARD:
            return frozenset({WILDCARD})
        bare = value.strip("/")
        if not bare:
            granted.add(ROOT_SLUG)
            continue
        if not _SLUG_RE.match(bare):
            return None
        granted.add(canonical_slug(bare))
    return frozenset(granted)


def _served_slugs(extra: dict) -> Optional[set[str]]:
    """The canonical slugs ``extra`` serves, for the "names an agent that is not served" warning.

    ``None`` when the config names no table here (the adapter has fallbacks this module must not
    guess at), which simply skips the check.
    """
    raw = extra.get("agents") or extra.get("served_agents")
    if isinstance(raw, dict):
        slugs: set[str] = set()
        for key, entry in raw.items():
            name = key
            if isinstance(entry, dict):
                name = entry.get("slug") or entry.get("id") or key
            slugs.add(canonical_slug(str(name)))
        return slugs
    if isinstance(raw, list):
        return {canonical_slug(str(v.get("slug") or v.get("id") or "")) for v in raw if isinstance(v, dict)}
    return None


def _parse_peer_grants_env(raw: str) -> dict[str, frozenset[str]]:
    """``A2A_PEER_GRANTS="alice:*,bob:default|athena"`` -> ``{identity: grant set}``.

    ``,`` separates peers, ``|`` separates slugs — a different separator set from
    ``A2A_PEER_TOKENS`` (``name:token,``) on purpose, so a mis-pasted value can never be read as a
    token table. The identity is split on the LAST ``:`` because it may itself contain one
    (``ip:100.64.0.9:default``). An entry with no ``:<grant>`` at all, or a grant that does not
    parse, is reported once and fails closed to ``[]`` for that identity.
    """
    grants: dict[str, frozenset[str]] = {}
    for entry in str(raw or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        identity, sep, value = entry.rpartition(":")
        identity = identity.strip()
        if not sep or not identity:
            logger.warning("A2A grants: ignoring A2A_PEER_GRANTS entry %r — expected '<identity>:<slug>[|<slug>]'", entry)
            continue
        parsed = _grant_set(value)
        if parsed is None:
            logger.warning("A2A grants: unparsable A2A_PEER_GRANTS value for peer %r; failing closed to []", identity)
            parsed = frozenset()
        grants[identity] = parsed
    return grants


def _env_grant(raw: str, label: str) -> Optional[frozenset[str]]:
    """An env grant override, or ``None`` when the variable is unset (empty counts as unset)."""
    value = str(raw or "").strip()
    if not value:
        return None
    parsed = _grant_set(value)
    if parsed is None:
        logger.warning("A2A grants: unparsable %s value %r; failing closed to []", label, value)
        return frozenset()
    return parsed


class GrantTable:
    """Immutable per-identity grant sets, resolved once with the rest of the security context.

    Built in ``A2ASecurityContext.capture(extra=...)`` for the same reason the tokens are: the
    HTTP threads serve requests without the profile ContextVar, so nothing here may read config
    or env per request.
    """

    def __init__(self, peers: Optional[dict[str, frozenset[str]]] = None,
                 default: Optional[frozenset[str]] = None, *, unscoped: bool = False,
                 unknown: Iterable[str] = ()) -> None:
        self._peers = dict(peers or {})
        self._default = default if default is not None else frozenset()
        #: ``localhost_only()``: the socket is the credential, so every route is reachable and no
        #: grant is consulted (ADR-002 load rule 5 / ``is_trusted_peer``'s own exemption).
        self._unscoped = bool(unscoped)
        #: Slugs a grant list names that are not served (yet). Kept: a grant may precede the agent.
        self.unknown = frozenset(unknown)

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_config(cls, extra: dict, scoped_env: Callable[[str], str]) -> GrantTable:
        """Build the table from ``platforms.a2a.extra`` (``peers``/``default_grants``) and env.

        Precedence is a merge, not a replacement: ``A2A_PEER_GRANTS`` wins for the identities it
        names, the file supplies the rest, and ``A2A_DEFAULT_GRANTS`` overrides ``default_grants``
        when set.
        """
        extra = extra if isinstance(extra, dict) else {}
        unscoped = not (str(scoped_env("A2A_BEARER_TOKEN") or "").strip()
                        or str(scoped_env("A2A_PEER_TOKENS") or "").strip())
        peers: dict[str, frozenset[str]] = {}
        raw_peers = extra.get("peers")
        if isinstance(raw_peers, dict):
            for identity, entry in raw_peers.items():
                name = str(identity or "").strip()
                if not name:
                    logger.warning("A2A grants: ignoring an extra.peers entry with an empty identity")
                    continue
                value = entry.get("agents") if isinstance(entry, dict) else entry
                parsed = _grant_set(value)
                if parsed is None:
                    logger.warning("A2A grants: unparsable grant for peer %r in extra.peers; failing closed to []", name)
                    parsed = frozenset()
                peers[name] = parsed
        elif raw_peers is not None:
            logger.warning("A2A grants: extra.peers must be a mapping of identity -> {agents: ...}; ignoring it")
        peers.update(_parse_peer_grants_env(scoped_env("A2A_PEER_GRANTS")))

        # Absent means [] (load rule 4). There is no "unset means everything" case in this design.
        default: frozenset[str] = frozenset()
        if "default_grants" in extra:
            parsed = _grant_set(extra.get("default_grants"))
            if parsed is None:
                logger.warning("A2A grants: unparsable extra.default_grants value; failing closed to []")
            else:
                default = parsed
        env_default = _env_grant(scoped_env("A2A_DEFAULT_GRANTS"), "A2A_DEFAULT_GRANTS")
        if env_default is not None:
            default = env_default

        unknown = _unknown_slugs(extra, peers, default)
        if unknown:
            logger.warning("A2A grants: grant lists name unserved agent(s) %s; a grant naming an agent that is not "
                           "served (yet) grants nothing until it is", ", ".join(sorted(unknown)))
        return cls(peers, default, unscoped=unscoped, unknown=unknown)

    # ------------------------------------------------------------------ queries

    def grants_for(self, identity: str) -> frozenset[str]:
        """The raw grant set for *identity* — ``{*}``, an explicit set, or empty. Never raises."""
        return self._peers.get(str(identity or ""), self._default)

    def is_granted(self, identity: str, slug: str) -> bool:
        """May *identity* use the served agent *slug*? (the single predicate behind ``view``)."""
        if self._unscoped:
            return True
        granted = self.grants_for(identity)
        return WILDCARD in granted or canonical_slug(slug) in granted

    def view(self, identity: str, agents: dict[str, dict]) -> dict[str, dict]:
        """The served agents *identity* may use, keyed exactly as the adapter's ``_agents``.

        ``*`` is expanded here, at call time, so an agent added to the table after startup is
        covered by an existing wildcard. An empty dict when nothing is granted.
        """
        if self._unscoped:
            return dict(agents)
        granted = self.grants_for(identity)
        if WILDCARD in granted:
            return dict(agents)
        return {key: value for key, value in agents.items() if canonical_slug(key) in granted}

    def describe(self) -> str:
        """The one startup INFO line: how many peers are enumerated and what the default is.

        ``default`` reads ``*`` for the wildcard, ``none`` for an empty set, else the slugs — so a
        log review can never mistake "deny by default" for "everything".
        """
        if not self._default:
            default = "none"
        elif WILDCARD in self._default:
            default = WILDCARD
        else:
            default = ",".join(sorted(self._default))
        return (f"A2A grants: {len(self._peers)} explicit peers, default={default}, "
                f"localhost_only={self._unscoped}")


def _unknown_slugs(extra: dict, peers: dict[str, frozenset[str]], default: frozenset[str]) -> set[str]:
    """Slugs named by a grant that ``extra`` does not serve (kept, logged once by ``from_config``)."""
    served = _served_slugs(extra)
    if served is None:
        return set()
    named: set[str] = set()
    for granted in (*peers.values(), default):
        named |= {slug for slug in granted if slug != WILDCARD}
    return named - served


def record_denial(identity: str) -> None:
    """Count one request that resolved to a route *identity* is not granted.

    Two surfaces, one call: the ``a2a_grants_denied_total`` counter and the JSON-only per-peer map
    (``metrics.per_peer``). Peer names are not a fixed set, so per-peer detail stays out of the
    Prometheus labels — see ``protocol.Metrics``.
    """
    protocol.metrics.a2a_grants_denied_total += 1
    protocol.metrics.per_peer_incr(identity, "denied")
