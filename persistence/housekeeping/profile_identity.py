"""Profile identity lifecycle contract.

A profile is an identity inside a store. The store carries that identity in two shapes: the ``agent:<profile>:`` KEY NAMESPACE on session keys (sessions, gateway routing entries, delivery obligations, topic bindings, the route and entry key of API binding and local creation receipts) and OWNER TAGS on rows (``sessions.profile_name``, ``gateway_heartbeats.profile``, ``delivery_obligations.adapter_profile``, the telegram topic tables' ``profile_name``), plus the ``profile`` field of stored origin payloads (session origins, routing payloads, receipt entries). A receipt's ``profile_id`` is the home that minted it and is never rewritten. Renaming a profile rewrites every shape at once; deleting one purges its bookkeeping. A caller working on several stores (the routing home and the profile home, hermes_cli/profile_identity.py:128, :228; gateway/run_profile_reconcile.py:675-720) opens one handle per store and calls the verb on each.

Both verbs are one write transaction:

- Names are stripped. An empty name, or a rekey whose stripped names are equal, returns empty counts without touching the store. The built-in ``default`` profile is not refused here; the callers refuse it first.
- ``rekey_profile`` checks collisions BEFORE any write and fails the whole call with :class:`ProfileIdentityCollision` (a routing entry already stored under the target key in the same routing scope; a topic-mode or topic-binding row already owned by the target name for the same chat or thread). Matching is exact: :func:`profile_namespace` of the old name as a literal prefix, owner tags by equality, no case folding.
- ``purge_profile`` hard-deletes routing entries under the namespace, heartbeat rows and topic-mode rows by owner tag, and topic bindings by owner tag OR key namespace; it TERMINALIZES pending delivery obligations (``abandoned``, delivered history untouched) and never touches session rows.
- A facet whose table or column the store lacks (the lazily created telegram topic tables, the delivery ledger and its ``adapter_profile`` column) is skipped: its count is ``None`` and ``as_dict()`` leaves its key out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Mapping, Optional, Protocol, runtime_checkable

from ..core.errors import Conflict

__all__ = [
    "ProfileIdentityCollision",
    "ProfileIdentityRepository",
    "ProfilePurgeCounts",
    "ProfileRekeyCounts",
    "profile_namespace",
    "rehome_text",
]

_SEGMENT = r"[^\s\"'<>|*?()\[\],;]*"
#: A path's remainder after a moved prefix: up to whitespace, a quote, a bracket, a comma or a
#: semicolon; a space continues it only when a later directory separator shows the path goes on
#: (``My Pics\\cat.png``), so the prose after a path is never taken for it.
_REST = _SEGMENT + r"(?: [^\s\"'<>|*?()\[\],;/\\]*[/\\]" + _SEGMENT + r")*"
#: What may come right before a path: anything but a character of a longer path.
_START = r"(?<![\w.~-])"


def rehome_text(text: str, pairs: list[tuple[str, str]]) -> str:
    """*text* with each path starting with a pair's old prefix moved under its new one, in one pass
    (the longest prefix wins, so a nested media directory is never split by its parent). A prefix only
    matches where a path starts (``file://<old home>`` too), never inside a longer one
    (``/mnt/mirror<old home>/...`` stays), and
    the rest of the path takes the new prefix's separator: ``C:\\Users\\a\\images\\sub\\cat.png``
    moved to ``/home/b/images/`` becomes ``/home/b/images/sub/cat.png``."""
    live = sorted(((old, new) for old, new in pairs if old in text), key=lambda pair: -len(pair[0]))
    if not live:
        return text
    targets = dict(live)
    pattern = re.compile(_START + "(" + "|".join(re.escape(old) for old, _new in live) + ")(" + _REST + ")")

    def moved(match: re.Match[str]) -> str:
        old, rest = match.group(1), match.group(2)
        new = targets[old]
        if old[-1:] in "/\\" and new[-1:] in "/\\" and old[-1] != new[-1]:
            rest = rest.replace(old[-1], new[-1])
        return new + rest

    return pattern.sub(moved, text)


def profile_namespace(profile: str) -> str:
    """The key namespace a profile owns, as the gateway writes it (``gateway.session._session_key_namespace``
    plus ``:``) over the stripped name: ``agent:main:`` for ``default``, ``agent:main~:`` for a profile
    named ``main``, else ``agent:<profile>:``."""
    from gateway.session import _session_key_namespace
    return _session_key_namespace((profile or "").strip()) + ":"


class ProfileIdentityCollision(Conflict, ValueError):
    """A rekey target already holds the identity being moved; ``str`` is the collision text (``profile routing collision in scope ...`` or ``profile identity collision in <table>``)."""

    def __init__(self, new_name: str, message: str) -> None:
        super().__init__("profile", new_name)
        self.args = (message,)


def _present(counts: ProfileRekeyCounts | ProfilePurgeCounts) -> dict[str, int]:
    return {f.name: value for f in fields(counts) if (value := getattr(counts, f.name)) is not None}


@dataclass(frozen=True, slots=True)
class ProfileRekeyCounts:
    """Rows rewritten by one ``rekey_profile`` call; field names are the ``as_dict()`` keys, in the same order, ``None`` for a facet the store lacks."""

    sessions_profile_name: Optional[int] = None
    gateway_heartbeats_profile: Optional[int] = None
    sessions_session_key: Optional[int] = None
    sessions_origin_json: Optional[int] = None
    delivery_obligations_adapter_profile: Optional[int] = None
    delivery_obligations_session_key: Optional[int] = None
    telegram_dm_topic_mode_profile_name: Optional[int] = None
    telegram_dm_topic_bindings_profile_name: Optional[int] = None
    telegram_dm_topic_bindings_session_key: Optional[int] = None
    gateway_routing: Optional[int] = None
    api_binding_receipts: Optional[int] = None
    local_policy_receipts: Optional[int] = None

    def as_dict(self) -> dict[str, int]:
        """The count dict: one key per facet the store has."""
        return _present(self)


@dataclass(frozen=True, slots=True)
class ProfilePurgeCounts:
    """Rows settled by one ``purge_profile`` call; field names are the ``as_dict()`` keys, in the same order, ``None`` for a facet the store lacks."""

    gateway_routing: Optional[int] = None
    gateway_heartbeats: Optional[int] = None
    delivery_obligations: Optional[int] = None
    telegram_dm_topic_mode: Optional[int] = None
    telegram_dm_topic_bindings: Optional[int] = None

    def as_dict(self) -> dict[str, int]:
        """The count dict: one key per facet the store has."""
        return _present(self)


@runtime_checkable
class ProfileIdentityRepository(Protocol):
    """Profile identity rewrite and purge inside the handle's store."""

    def rekey_profile(self, old_name: str, new_name: str) -> ProfileRekeyCounts:
        """Rewrite ``old_name``'s identity to ``new_name`` in one write: owner tags (sessions, heartbeats, delivery obligations, topic tables), the ``agent:<old>:`` namespace on session keys (sessions, delivery obligations, topic bindings, routing entries with the payload's ``session_key``), and the ``profile`` field of session origins and routing payload origins. API binding and local creation receipts move too, each counted once when it changed: the top-level ``route`` and ``entry['session_key']`` leave the old namespace, ``entry['origin']['profile']`` names the new profile, and ``profile_id``, the ids and the lineage stay as stored; a receipt that does not decode as an object is left alone. Both receipt counts are present whenever the names are valid. Empty or equal stripped names return empty counts with no write. A collision raises ``ProfileIdentityCollision`` before anything is written. Idempotent: a repeated rename counts zero."""
        ...

    def rehome_paths(self, prefixes: Mapping[str, str], homes: Optional[Mapping[str, str]] = None) -> int:
        """Rewrite what the profile's store says about where it lives, after its home moved (a copy to another machine), in one write. Every occurrence of each ``old`` prefix of *prefixes* becomes its ``new`` prefix in every stored copy of a message (its content and the ``api_content`` the model replays), in the form it is stored: structured (list/dict) content is decoded, its strings rewritten and re-encoded, so a Windows or non-ASCII path escaped inside JSON matches too. Each ``old`` home of *homes* stamped in a frozen config credential reference (its ``home`` and ``profile``) becomes its ``new`` home. Literal, case-sensitive replacement; a pair whose sides are empty or equal is skipped. Returns the number of message rows and receipts changed. Idempotent once no ``old`` remains."""
        ...

    def purge_profile(self, profile: str, *, routes_only: bool = False) -> ProfilePurgeCounts:
        """Settle ``profile``'s identity in one write: delete its routing entries (every routing scope), heartbeat rows, topic-mode rows and topic bindings (owner tag OR key namespace); mark its non-terminal delivery obligations ``abandoned``; never touch session rows. *routes_only*: only the routing entries and topic rows (what a rekey onto ``profile`` would collide with), never heartbeats or obligations, whose ``profile`` names the transport and can be another agent's. An empty stripped name returns empty counts with no write. Idempotent: a second purge counts zero."""
        ...
