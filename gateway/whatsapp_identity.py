"""Shared helpers for canonicalising WhatsApp sender identity.

The bridge can surface one human as a LID (``999...@lid``) or a phone JID
(``1555...@s.whatsapp.net``) within one conversation. Authorisation (:mod:`gateway.run`) and
session keys (:mod:`gateway.session`) both resolve aliases here so they never drift apart;
plugins should use :func:`canonical_whatsapp_identifier` to line up with Hermes' session keys.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

from hermes_constants import get_hermes_dir, get_hermes_home, get_routing_process_hermes_home

logger = logging.getLogger(__name__)


# Profile home -> session dir its connected bridge writes ``lid-mapping-*`` to. Keyed by home, not
# a single slot: a multiplexed gateway can run one bridge per profile.
_BRIDGE_SESSION_DIRS: dict[str, Path] = {}


def _home_key(home: Path) -> str:
    return os.path.abspath(home)


def register_bridge_session_dir(profile_home: Path, session_dir: Path) -> None:
    """Record where *profile_home*'s WhatsApp bridge keeps its mapping files (custom ``session_path`` included)."""
    _BRIDGE_SESSION_DIRS[_home_key(profile_home)] = Path(session_dir)


def _lid_mapping_session_dir(bridge_home: Path | None) -> Path:
    """The ONE session dir aliases resolve against. *bridge_home* names the profile whose bridge
    received the message (``session_identity.receiving_bridge_home``) when the caller knows it; else the
    active profile's bridge, else the launch home's, which serves a routed profile with no bridge of its
    own (#135139). Never a union of stores: two stores that disagree about a LID would make both numbers
    aliases of it, and a stale profile-local file could then authorize the wrong number."""
    homes = (bridge_home,) if bridge_home is not None else (get_hermes_home(), get_routing_process_hermes_home())
    for home in homes:
        registered = _BRIDGE_SESSION_DIRS.get(_home_key(home))
        if registered is not None:
            return registered
    return get_hermes_dir("platforms/whatsapp/session", "whatsapp/session", home=homes[-1])


# WhatsApp JIDs are numeric (or plus-prefixed) with ``@``/``.``/``:`` separators.
# Explicit ASCII class so full-width digits / Unicode word chars can't sneak through.
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9@.+\-]+$")

# "Just a phone number": optional ``+`` then digits and human separators.
# Anything carrying ``@`` is already a JID (``@g.us``, ``@lid``, ``status@broadcast``).
_BARE_PHONE_RE = re.compile(r"^\+?[\d\s().\-]+$")


def normalize_whatsapp_identifier(value: str) -> str:
    """Strip JID/LID/device/plus syntax down to the bare numeric identifier:
    ``"6012:47@s.whatsapp.net"``, ``"6012@lid"`` and ``"+6012"`` all become ``"6012"``."""
    return str(value or "").strip().replace("+", "", 1).split(":", 1)[0].split("@", 1)[0]


def to_whatsapp_jid(value: str) -> str:
    """Normalize an *outbound* target to a bridge-safe JID (inverse of normalize).  Baileys'
    ``jidDecode`` crashes on a bare phone, so bare phones become ``<digits>@s.whatsapp.net``;
    ``user:device@domain`` collapses to ``user@domain``; anything else is returned unchanged
    so the bridge can surface a real error.  ``""`` for empty input."""
    if not value:
        return ""
    normalized = str(value).strip()
    if ":" in normalized and "@" in normalized:
        prefix, _, domain = normalized.partition("@")
        normalized = f"{prefix.split(':', 1)[0]}@{domain}"
    if "@" in normalized:
        return normalized
    if _BARE_PHONE_RE.fullmatch(normalized):
        digits = re.sub(r"\D+", "", normalized)
        if digits:
            # E.164 phone numbers are at most 15 digits.  Anything longer
            # (e.g. 18-digit WhatsApp group IDs like 120363012345678901)
            # is a group identifier — route to @g.us so the bridge delivers
            # to the group rather than silently addressing a non-existent
            # user.  See #102328.
            if len(digits) > 15:
                return f"{digits}@g.us"
            return f"{digits}@s.whatsapp.net"
    return normalized


def normalize_whatsapp_mention_jid(value: str) -> str:
    """Return a valid participant JID for an outbound mention, or ``""``."""
    jid = to_whatsapp_jid(value)
    user, separator, domain = jid.partition("@")
    return (
        jid
        if separator
        and user.isascii()
        and user.isdigit()
        and domain in {"s.whatsapp.net", "lid"}
        else ""
    )


def expand_whatsapp_aliases(identifier: str, bridge_home: Path | None = None) -> set[str]:
    """All identifiers transitively reachable via the bridge's ``lid-mapping-*.json`` files;
    always includes the normalized input itself (empty set if it normalizes to empty)."""
    normalized = normalize_whatsapp_identifier(identifier)
    if not normalized:
        return set()
    session_dir = _lid_mapping_session_dir(bridge_home)
    resolved: set[str] = set()
    queue = [normalized]
    while queue:
        current = queue.pop(0)
        # _SAFE_IDENTIFIER_RE: defense-in-depth against path separators / traversal in the
        # ``lid-mapping-{current}`` filename (the fixed prefix already prevents escape).
        if not current or current in resolved or not _SAFE_IDENTIFIER_RE.match(current):
            continue
        resolved.add(current)
        for suffix in ("", "_reverse"):
            mapped = _read_mapping(session_dir / f"lid-mapping-{current}{suffix}.json")
            if mapped and mapped not in resolved:
                queue.append(mapped)
    return resolved


def _read_mapping(mapping_path: Path) -> str:
    """The normalized id one ``lid-mapping`` file points at; ``""`` when absent or unreadable."""
    if not mapping_path.exists():
        return ""
    try:
        # utf-8-sig: our fix for BOM'd lid-mapping files written on Windows.
        return normalize_whatsapp_identifier(json.loads(mapping_path.read_text(encoding="utf-8-sig")))
    except (OSError, json.JSONDecodeError) as exc:
        logger.debug("whatsapp_identity: failed to read %s: %s", mapping_path, exc)
        return ""


# Baileys' LID mapping store: ``lid-mapping-<phone>.json`` holds that phone's LID and
# ``lid-mapping-<lid>_reverse.json`` that LID's phone. Namespace -> (file suffix, namespace it maps to).
_MAPPING_STEP = {"pn": ("", "lid"), "lid": ("_reverse", "pn")}
_PHONE_DOMAINS = frozenset({"", "s.whatsapp.net", "c.us"})


def whatsapp_principals(identifier: str, bridge_home: Path | None = None) -> frozenset[tuple[str, str]]:
    """``(namespace, id)`` pairs naming the same account as *identifier*, namespace ``"lid"`` or
    ``"pn"`` (phone; a bare number is one). Unlike :func:`expand_whatsapp_aliases` a LID and a phone
    whose digits happen to be equal stay different principals: the only way across namespaces is a
    mapping file the bridge wrote. Empty for ids of any other kind (group JIDs, broadcasts)."""
    domain = str(identifier or "").strip().partition("@")[2].lower()
    namespace = "lid" if domain == "lid" else "pn" if domain in _PHONE_DOMAINS else None
    normalized = normalize_whatsapp_identifier(identifier)
    if namespace is None or not normalized:
        return frozenset()
    session_dir = _lid_mapping_session_dir(bridge_home)
    resolved: set[tuple[str, str]] = set()
    queue = [(namespace, normalized)]
    while queue:
        node = queue.pop()
        if node in resolved or not _SAFE_IDENTIFIER_RE.match(node[1]):
            continue
        resolved.add(node)
        suffix, mapped_namespace = _MAPPING_STEP[node[0]]
        if mapped := _read_mapping(session_dir / f"lid-mapping-{node[1]}{suffix}.json"):
            queue.append((mapped_namespace, mapped))
    return frozenset(resolved)


def canonical_whatsapp_identifier(identifier: str, bridge_home: Path | None = None) -> str:
    """Stable sender identity across phone-JID/LID variants (DM ``chat_id`` and group
    ``participant_id`` alike): the shortest alias from :func:`expand_whatsapp_aliases`, which
    degrades to the normalized input when no mapping files exist.  ``""`` for empty input."""
    normalized = normalize_whatsapp_identifier(identifier)
    if not normalized:
        return ""
    # expand_whatsapp_aliases includes ``normalized`` itself, so min() degrades to it
    # when no lid-mapping files are present.
    aliases = expand_whatsapp_aliases(normalized, bridge_home)
    return min(aliases, key=lambda c: (len(c), c))
