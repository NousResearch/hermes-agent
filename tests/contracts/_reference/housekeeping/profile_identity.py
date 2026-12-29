"""In-memory reference implementation of ``ProfileIdentityRepository`` (test fixture).

Registered onto the assembled backend as the ``profile_identity`` attribute. The reference store has the sessions table (``profile_name``, ``session_key``, ``origin``), the heartbeat table, the routing index (routing scope -> session key -> a row with ``session_key`` and ``origin`` attributes) and, once ``RoutingRepository.prepare_topic_storage`` ran, the topic tables keyed by ``(profile, chat_id)`` and ``(profile, chat_id, thread_id)``. API binding receipts are the scope's ``api_bindings`` receipts and local creation receipts the authority state's ``binding:`` meta entries; both are rewritten in the authority transaction, as stored dicts. Delivery obligations are the coordination repository's ``delivery_obligations`` rows (``authority/coordination_obligations.py``): a rename moves their ``adapter_profile`` and session-key namespace, a purge marks the profile's unfinished rows ``abandoned`` and leaves delivered history. The delivery facets count ``None`` until that ledger exists, as do the topic facets before the topic tables exist. Collisions are checked before the first write, so a refused rename leaves every table as it was.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import time
from typing import Any, Mapping, Optional

from persistence.housekeeping.profile_identity import (
    ProfileIdentityCollision, ProfilePurgeCounts, ProfileRekeyCounts, profile_namespace, rehome_text,
)

from .._authority import authority_state
from ..authority.bindings_lineage import RECEIPT_PREFIX, decode
from ..backend import InMemoryBackend, register_repository
from ..gateway.routing import _parse

__all__ = ["InMemoryProfileIdentityRepository"]


def _rekeyed(key: Any, old_ns: str, new_ns: str) -> Any:
    return new_ns + key[len(old_ns):] if isinstance(key, str) and key.startswith(old_ns) else key


def _rekeyed_receipt(raw: Any, old: str, new: str, old_ns: str, new_ns: str) -> Optional[dict[str, Any]]:
    """``raw`` with its ``route`` and ``entry['session_key']`` moved out of ``old_ns`` and ``entry['origin']['profile']`` renamed, or None when nothing changed or it does not decode as an object."""
    try:
        receipt = decode(raw)
    except (TypeError, ValueError):
        return None
    if not isinstance(receipt, dict):
        return None
    receipt, changed = copy.deepcopy(receipt), False
    if isinstance(receipt.get("route"), str) and receipt["route"].startswith(old_ns):
        receipt["route"], changed = _rekeyed(receipt["route"], old_ns, new_ns), True
    entry = receipt.get("entry")
    if isinstance(entry, dict):
        if isinstance(entry.get("session_key"), str) and entry["session_key"].startswith(old_ns):
            entry["session_key"], changed = _rekeyed(entry["session_key"], old_ns, new_ns), True
        origin = entry.get("origin")
        if isinstance(origin, dict) and origin.get("profile") == old:
            origin["profile"], changed = new, True
        if entry.get("transport_profile") == old:
            entry["transport_profile"], changed = new, True
    return receipt if changed else None


def _strings_replaced(value: Any, pairs: list[tuple[str, str]]) -> Any:
    """*value* (a message's decoded content: text or structured parts) with each pair replaced in every string."""
    if isinstance(value, str):
        return rehome_text(value, pairs)
    if isinstance(value, list):
        return [_strings_replaced(item, pairs) for item in value]
    if isinstance(value, dict):
        return {key: _strings_replaced(item, pairs) for key, item in value.items()}
    return value


def _rebound_receipt(raw: Any, moved: list[tuple[str, str]]) -> Optional[dict[str, Any]]:
    """*raw* with a frozen config credential reference of a departed home (``home`` and ``profile``) pointed at its new home, or None when nothing changed."""
    import json

    from gateway.session_policy_credentials import PREFIX
    try:
        receipt = copy.deepcopy(decode(raw))
    except (TypeError, ValueError):
        return None
    policy = receipt.get("policy") if isinstance(receipt, dict) else None
    ref = policy.get("config_secret_ref") if isinstance(policy, dict) else None
    if not isinstance(ref, str) or not ref.startswith(PREFIX):
        return None
    try:
        source = json.loads(ref[len(PREFIX):])
    except ValueError:
        return None
    for old, new in moved:
        if isinstance(source, dict) and source.get("home") == old and source.get("profile") == old:
            policy["config_secret_ref"] = PREFIX + json.dumps(dict(source, home=new, profile=new), sort_keys=True)
            return receipt
    return None


def _rekey_stored(table: dict[str, Any], keys: list[str], *names: str) -> int:
    moved = 0
    for key in keys:
        if (receipt := _rekeyed_receipt(table[key], *names)) is not None:
            table[key] = receipt
            moved += 1
    return moved


class InMemoryProfileIdentityRepository:
    """See module docstring; semantics follow persistence/housekeeping/profile_identity.py."""

    def __init__(self, backend: InMemoryBackend) -> None:
        self._backend = backend

    def _table(self, name: str) -> Any:
        return self._backend.scope_store(self._backend.scope).setdefault(name, {})

    def _topics(self) -> Optional[tuple[dict[tuple[str, str], Any], dict[tuple[str, str, str], Any]]]:
        """The topic-mode and topic-binding tables, or None before the topic storage exists."""
        if not self._backend.scope_store(self._backend.scope).get("topic_tables"):
            return None
        return self._table("topic_mode"), self._table("topic_bindings")

    def _obligations(self) -> Optional[dict[str, dict[str, Any]]]:
        """The delivery ledger's rows by obligation id, or None before the ledger exists."""
        rows: Optional[dict[str, dict[str, Any]]] = self._backend.scope_store(self._backend.scope).get("delivery_obligations")
        return rows

    def _check_collisions(self, old: str, new: str, old_ns: str, new_ns: str) -> None:
        for routing_scope, entries in self._table("routing").items():
            for key in entries:
                target = _rekeyed(key, old_ns, new_ns)
                if key.startswith(old_ns) and target in entries:
                    raise ProfileIdentityCollision(new, f"profile routing collision in scope {routing_scope!r}: {target!r}")
        if (topics := self._topics()) is None:
            return
        for table_name, table in zip(("telegram_dm_topic_mode", "telegram_dm_topic_bindings"), topics):
            if any(key[0] == old and (new, *key[1:]) in table for key in table):
                raise ProfileIdentityCollision(new, f"profile identity collision in {table_name}")

    def _rekey_sessions(self, old: str, new: str, old_ns: str, new_ns: str) -> tuple[int, int, int, int]:
        rows = self._table("sessions").values()
        owners = [row for row in rows if row.get("profile_name") == old]
        for row in owners:
            row["profile_name"] = new
        pinned = [row for row in rows if row.get("transport_profile") == old]
        for row in pinned:
            row["transport_profile"] = new
        keys = [row for row in rows if isinstance(row.get("session_key"), str) and row["session_key"].startswith(old_ns)]
        for row in keys:
            row["session_key"] = _rekeyed(row["session_key"], old_ns, new_ns)
        origins = [row for row in rows if isinstance(row.get("origin"), Mapping) and row["origin"].get("profile") == old]
        for row in origins:
            row["origin"] = {**row["origin"], "profile": new}
        return len(owners), len(pinned), len(keys), len(origins)

    def _rekey_obligations(self, old: str, new: str, old_ns: str, new_ns: str) -> dict[str, int]:
        if (rows := self._obligations()) is None:
            return {}
        owned = [row for row in rows.values() if row.get("adapter_profile") == old]
        for row in owned:
            row["adapter_profile"] = new
        keyed = [row for row in rows.values() if isinstance(row.get("session_key"), str) and row["session_key"].startswith(old_ns)]
        for row in keyed:
            row["session_key"] = _rekeyed(row["session_key"], old_ns, new_ns)
        return {"delivery_obligations_adapter_profile": len(owned), "delivery_obligations_session_key": len(keyed)}

    def _rekey_topics(self, old: str, new: str, old_ns: str, new_ns: str) -> dict[str, int]:
        if (topics := self._topics()) is None:
            return {}
        modes, bindings = topics
        moved_modes = [key for key in modes if key[0] == old]
        for key in moved_modes:
            modes[(new, *key[1:])] = modes.pop(key)
        rekeyed = [key for key, binding in bindings.items() if isinstance(binding.session_key, str) and binding.session_key.startswith(old_ns)]
        for key in rekeyed:
            bindings[key] = dataclasses.replace(bindings[key], session_key=_rekeyed(bindings[key].session_key, old_ns, new_ns))
        owned = [key for key in bindings if key[0] == old]
        for key in owned:
            bindings[(new, *key[1:])] = dataclasses.replace(bindings.pop(key), profile_name=new)
        return {
            "telegram_dm_topic_mode_profile_name": len(moved_modes),
            "telegram_dm_topic_bindings_profile_name": len(owned),
            "telegram_dm_topic_bindings_session_key": len(rekeyed),
        }

    def _rekey_routing(self, old: str, new: str, old_ns: str, new_ns: str) -> tuple[int, int]:
        moved = repinned = 0
        for entries in self._table("routing").values():
            for key in [k for k in entries if k.startswith(old_ns)]:
                entry = entries.pop(key)
                origin: Mapping[str, Any] | None = entry.origin
                if isinstance(origin, Mapping) and origin.get("profile") == old:
                    origin = {**origin, "profile": new}
                entries[_rekeyed(key, old_ns, new_ns)] = dataclasses.replace(entry, session_key=_rekeyed(entry.session_key, old_ns, new_ns), origin=origin)
                moved += 1
            for key, entry in entries.items():
                payload = _parse(entry.entry_json)
                if isinstance(payload, dict) and payload.get("transport_profile") == old:
                    entries[key] = dataclasses.replace(entry, entry_json=json.dumps({**payload, "transport_profile": new}))
                    repinned += 1
        return moved, repinned

    def _rekey_receipts(self, *names: str) -> tuple[int, int]:
        """The API binding and local creation receipts moved, in one authority transaction."""
        with authority_state(self._backend, self._backend.scope).transaction() as staged:
            receipts = staged.scope.get("api_bindings", {}).get("receipts", {})
            meta = staged.authority["meta"]
            api = _rekey_stored(receipts, list(receipts), *names)
            local = _rekey_stored(meta, [key for key in meta if isinstance(key, str) and key.startswith(RECEIPT_PREFIX)], *names)
        return api, local

    def rekey_profile(self, old_name: str, new_name: str) -> ProfileRekeyCounts:
        old, new = (old_name or "").strip(), (new_name or "").strip()
        if not old or not new or old == new:
            return ProfileRekeyCounts()
        old_ns, new_ns = profile_namespace(old), profile_namespace(new)
        self._check_collisions(old, new, old_ns, new_ns)
        # One write: a failure anywhere (the receipts' publish included) restores every facet.
        with authority_state(self._backend, self._backend.scope).guarded():
            return self._rekey_all(old, new, old_ns, new_ns)

    def _rekey_all(self, old: str, new: str, old_ns: str, new_ns: str) -> ProfileRekeyCounts:
        owners, pinned, keys, origins = self._rekey_sessions(old, new, old_ns, new_ns)
        heartbeats = [row for row in self._table("gateway_heartbeats").values() if row.get("profile") == old]
        for row in heartbeats:
            row["profile"] = new
        obligations = self._rekey_obligations(old, new, old_ns, new_ns)
        topics = self._rekey_topics(old, new, old_ns, new_ns)
        routing, repinned = self._rekey_routing(old, new, old_ns, new_ns)
        api, local = self._rekey_receipts(old, new, old_ns, new_ns)
        return ProfileRekeyCounts(
            sessions_profile_name=owners,
            sessions_transport_profile=pinned,
            gateway_heartbeats_profile=len(heartbeats),
            sessions_session_key=keys,
            sessions_origin_json=origins,
            gateway_routing=routing,
            gateway_routing_transport_profile=repinned,
            api_binding_receipts=api,
            local_policy_receipts=local,
            **obligations,
            **topics,
        )

    def _purge_topics(self, name: str, ns: str) -> dict[str, int]:
        if (topics := self._topics()) is None:
            return {}
        modes, bindings = topics
        doomed_modes = [key for key in modes if key[0] == name]
        doomed_bindings = [key for key, binding in bindings.items() if key[0] == name or (isinstance(binding.session_key, str) and binding.session_key.startswith(ns))]
        for key in doomed_modes:
            del modes[key]
        for key in doomed_bindings:
            del bindings[key]
        return {"telegram_dm_topic_mode": len(doomed_modes), "telegram_dm_topic_bindings": len(doomed_bindings)}

    def _purge_obligations(self, name: str, ns: str) -> dict[str, int]:
        if (rows := self._obligations()) is None:
            return {}
        unfinished = [row for row in rows.values() if row["state"] not in ("delivered", "abandoned") and (
            row.get("adapter_profile") == name or (isinstance(row.get("session_key"), str) and row["session_key"].startswith(ns)))]
        now = time.time()
        for row in unfinished:
            row.update(state="abandoned", updated_at=now)
        return {"delivery_obligations": len(unfinished)}

    def purge_profile(self, profile: str, *, routes_only: bool = False) -> ProfilePurgeCounts:
        name = (profile or "").strip()
        if not name:
            return ProfilePurgeCounts()
        ns = profile_namespace(name)
        routed = 0
        for entries in self._table("routing").values():
            for key in [k for k in entries if k.startswith(ns)]:
                del entries[key]
                routed += 1
        if routes_only:
            return ProfilePurgeCounts(gateway_routing=routed, **self._purge_topics(name, ns))
        heartbeats = self._table("gateway_heartbeats")
        beats = [key for key, row in heartbeats.items() if row.get("profile") == name]
        for key in beats:
            del heartbeats[key]
        return ProfilePurgeCounts(gateway_routing=routed, gateway_heartbeats=len(beats), **self._purge_obligations(name, ns), **self._purge_topics(name, ns))

    def rehome_paths(self, prefixes: Mapping[str, str], homes: Optional[Mapping[str, str]] = None) -> int:
        from tests.contracts._reference.conversation.transcript_store import transcripts_of
        pairs = [(old, new) for old, new in prefixes.items() if old and new and old != new]
        moved = [(old, new) for old, new in (homes or {}).items() if old and new and old != new]
        changed = 0
        for transcript in transcripts_of(self._backend, self._backend.scope).values():
            for row in transcript.rows:
                message = row.message
                rewritten = {"content": _strings_replaced(message.content, pairs),
                             "api_content": _strings_replaced(message.api_content, pairs)}
                rewritten = {name: value for name, value in rewritten.items() if value != getattr(message, name)}
                if rewritten:
                    row.message = dataclasses.replace(message, **rewritten)
                    changed += 1
        if moved:
            with authority_state(self._backend, self._backend.scope).transaction() as staged:
                meta = staged.authority["meta"]
                for key in [key for key in meta if isinstance(key, str) and key.startswith(RECEIPT_PREFIX)]:
                    if (receipt := _rebound_receipt(meta[key], moved)) is not None:
                        meta[key] = receipt
                        changed += 1
        return changed


register_repository("profile_identity", InMemoryProfileIdentityRepository)
