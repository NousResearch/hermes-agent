"""The legacy ``state_meta`` key families that have a typed home on sqlite-v2, and how each renders back.

sqlite-v2's ``state_meta`` is a plain key/value door, so every legacy key is carried there verbatim unless the provider
reads its fact from a typed home. The typed homes:

- ``gateway.admission.result.v1.<id>``: the settled result of a live admission is its turn's ``result_text`` (inline up
  to ``SPILL_BYTES``) or ``result_sha256`` (the text in payloads.db); a tombstoned admission's result is the tombstone
  record's. A result whose admission is neither live nor tombstoned has no reader and stays verbatim.
- ``gateway.terminal_admission.v1.<id>``: a ``turn_tombstone`` receipt at ``turn_tombstone:<id>`` in the record shape
  the provider's own delete writes, with the legacy value kept under ``legacy`` so the reverse renders it back.
- ``gateway.terminal_identity.v1.<fingerprint>``: implied by the tombstone's principal, session and request columns;
  kept verbatim when its value is not the implied one.
- ``gateway.mutation.v1.<fingerprint>``: a ``mutation`` receipt at the same key (digest, canonical result).
- ``gateway.local_policy.v1:<owner>``: a ``create`` receipt at ``create:<owner>``, the text verbatim.
- ``gateway.retired_session.v1.<id>``: a ``retired_session`` receipt at ``retired_session:<id>``.
- ``gateway.api.conversation.v1.<key>``: the provider's ``declared_key:<key>`` receipt.
- ``KEPT_RECEIPTS``: families whose value is the receipt's ``result_json`` as it is (API bindings, queued replacements,
  deferred picks, retired media and spillover files); a retired worker's too, unless the provider wrote the tombstone.

``gateway.local_legacy.v1:*``, ``gateway.history_control.v1.*`` and ``gateway.retired_route.v1.*`` are read from
``state_meta`` by the provider and stay there verbatim.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Iterator, Optional

from persistence.core.canonical import canonical_dumps
from persistence.sqlite.conversation._store.local import API_BINDING_PREFIX, API_DECLARED_PREFIX
from persistence.sqlite.authority._runtime import REPLACEMENT_PREFIX
from persistence.sqlite.authority._runtime_picks import DEFERRED_PICK_PREFIX
from persistence.sqlite.conversation._store.media import PREFIX as MEDIA_PREFIX, SPILLOVER_PREFIX
from persistence.sqlite.conversation._store.terminal import (
    ADMISSION_PREFIX, IDENTITY_PREFIX, RESULT_PREFIX, WORKER_PREFIX, identity_key)

__all__ = [
    "ADMISSION_PREFIX", "API_BINDING_PREFIX", "API_DECLARED_PREFIX", "BIND_KEY", "CARRIED_KINDS", "CARRIED_PREFIXES",
    "CREATE_KEY", "DECLARED_KEY", "IDENTITY_PREFIX", "KEPT_RECEIPTS", "LOCAL_POLICY_PREFIX", "MUTATION_PREFIX",
    "RESULT_PREFIX", "RETIRED_KEY", "RETIRED_PREFIX", "TOMBSTONE_KEY", "decoded", "identity_entry", "legacy_entries",
    "local_receipt", "mutation_receipt", "mutation_value", "retired_receipt", "tombstone", "tombstone_record",
]

MUTATION_PREFIX = "gateway.mutation.v1."
LOCAL_POLICY_PREFIX = "gateway.local_policy.v1:"
RETIRED_PREFIX = "gateway.retired_session.v1."
CARRIED_PREFIXES = (RESULT_PREFIX, ADMISSION_PREFIX, IDENTITY_PREFIX, MUTATION_PREFIX, LOCAL_POLICY_PREFIX,
                    RETIRED_PREFIX)
# The provider's receipt keys (``_admissions_rows``, ``_bindings_store``, ``_runtime_ends``).
TOMBSTONE_KEY = "turn_tombstone:"
CREATE_KEY = "create:"
RETIRED_KEY = "retired_session:"
BIND_KEY = "bind:"
DECLARED_KEY = "declared_key:"
# The receipt kinds :func:`legacy_entries` renders back to a legacy key.
CARRIED_KINDS = ("turn_tombstone", "mutation", "create", "retired_session", "bind", "declared_key", "replacement",
                 "deferred_pick", "retired_media", "retired_spillover", "run_tombstone")
#: legacy key prefix -> (receipt key prefix, kind) of the families kept value for value.
KEPT_RECEIPTS = {
    API_BINDING_PREFIX: (BIND_KEY, "bind"), REPLACEMENT_PREFIX: ("replacement:", "replacement"),
    DEFERRED_PICK_PREFIX: ("deferred_pick:", "deferred_pick"), MEDIA_PREFIX: ("retired_media:", "retired_media"),
    SPILLOVER_PREFIX: ("retired_spillover:", "retired_spillover"), WORKER_PREFIX: ("run_tombstone:", "run_tombstone"),
}
_KEPT_KINDS = {kind: (receipt, legacy) for legacy, (receipt, kind) in KEPT_RECEIPTS.items()}
_TOMBSTONE_FIELDS = ("admission_id", "request_id", "principal_id", "target_session_id")


def decoded(text: Optional[str]) -> Any:
    try:
        return json.loads(text) if text is not None else None
    except ValueError:
        return None


def _canonical(value: Any) -> Optional[str]:
    try:
        return canonical_dumps(value)
    except (TypeError, ValueError):
        return None


# ── terminal admissions ──


def tombstone(value: Optional[str]) -> Optional[dict[str, Any]]:
    """The legacy retired admission row when ``value`` is one (a JSON object naming its admission, principal, target
    and request as text), else None."""
    row = decoded(value)
    if not isinstance(row, dict) or not all(isinstance(row.get(key), str) for key in _TOMBSTONE_FIELDS):
        return None
    return row


def tombstone_record(row: dict[str, Any], value: str, *, result_text: Optional[str],
                     result_sha256: Optional[str]) -> str:
    """The ``turn_tombstone`` receipt's ``result_json``: the delete engine's record shape, plus the legacy value."""
    at = row.get("retired_at")
    record = {"id": row["admission_id"], "ordinal": row.get("seq"), "intent": row.get("intent"),
              "status": row.get("status"), "outcome": row.get("outcome"), "result_sha256": result_sha256,
              "result_text": result_text, "admitted_at": at, "settled_at": at, "retired_at": at,
              "owner_epoch": row.get("owner_epoch"), "generation": row.get("generation"), "legacy": value}
    return json.dumps(record, ensure_ascii=False)


def identity_entry(row: dict[str, Any]) -> tuple[str, str]:
    """The ``gateway.terminal_identity.v1.`` key and value a retired row implies."""
    return (identity_key(row["principal_id"], row["target_session_id"], row["request_id"]),
            json.dumps(row["admission_id"]))


# ── receipts ──


def mutation_receipt(value: Optional[str]) -> Optional[tuple[str, str]]:
    """``(digest, canonical result text)`` when the receipt renders back to exactly ``value``, else None."""
    receipt = decoded(value)
    if not isinstance(receipt, dict) or set(receipt) != {"digest", "result"} or not isinstance(receipt["digest"], str):
        return None
    if not isinstance(receipt["result"], dict) or _canonical(receipt) != value:
        return None
    return receipt["digest"], canonical_dumps(receipt["result"])


def mutation_value(digest: str, result_json: str) -> str:
    return canonical_dumps({"digest": digest, "result": json.loads(result_json)})


def local_receipt(value: Optional[str]) -> Optional[dict[str, Any]]:
    """The decoded creation receipt when ``value`` is a JSON object, else None."""
    receipt = decoded(value)
    return receipt if isinstance(receipt, dict) else None


def retired_receipt(value: Optional[str]) -> Optional[dict[str, Any]]:
    """The decoded retirement fence when ``value`` is a JSON object, else None."""
    fence = decoded(value)
    return fence if isinstance(fence, dict) else None


def _retired_worker(row: Any, text: str) -> str:
    """The legacy value of a ``run_tombstone`` receipt: its own text when it came from there, else the provider's record
    under the legacy names (sqlite-v2 keeps no owner epoch, and nothing reads one from a retired worker)."""
    record = json.loads(text)
    if "execution_id" in record:
        return text
    return json.dumps({"execution_id": record["id"], "session_id": row["session_id"], "owner_epoch": 0,
                       "adoption_digest": row["digest"],
                       **{k: record.get(k) for k in ("kind", "generation", "status", "last_sequence", "retired_at")},
                       "receipts": [{**r, "result_json": None} for r in record.get("receipts") or ()]})


# ── sqlite-v2 rendered back ──


def legacy_entries(receipts: Iterable[Any], skip: frozenset[str] = frozenset()) -> Iterator[tuple[str, str]]:
    """The legacy ``(key, value)`` of every carried receipt (rows of ``receipts``: key, kind, digest, result_json,
    principal_id, session_id, request_id, expiring, created_at), each implied key once; keys in ``skip`` (held verbatim
    in ``state_meta``) are left out."""
    for row in receipts:
        key, kind, text = row["key"], row["kind"], row["result_json"]
        out: list[tuple[str, str]] = []
        if kind == "turn_tombstone" and key.startswith(TOMBSTONE_KEY):
            record = decoded(text) or {}
            legacy = record.get("legacy")
            value = legacy if isinstance(legacy, str) else canonical_dumps({
                "admission_id": record.get("id", key[len(TOMBSTONE_KEY):]), "request_id": row["request_id"],
                "principal_id": row["principal_id"], "target_session_id": row["session_id"],
                "seq": record.get("ordinal"), "lineage_json": "[]", "payload_json": "{}",
                "payload_digest": row["digest"], "intent": record.get("intent"), "status": record.get("status"),
                "outcome": record.get("outcome"), "owner_epoch": record.get("owner_epoch"),
                "generation": record.get("generation"), "retired_at": record.get("retired_at")})
            out.append((ADMISSION_PREFIX + key[len(TOMBSTONE_KEY):], value))
            if all(isinstance(row[col], str) for col in ("principal_id", "session_id", "request_id")):
                out.append(identity_entry({"principal_id": row["principal_id"], "target_session_id": row["session_id"],
                                           "request_id": row["request_id"],
                                           "admission_id": key[len(TOMBSTONE_KEY):]}))
        elif kind == "mutation" and key.startswith(MUTATION_PREFIX) and text is not None and row["digest"] is not None:
            out.append((key, mutation_value(row["digest"], text)))
        elif kind == "create" and key.startswith(CREATE_KEY) and text is not None:
            out.append((LOCAL_POLICY_PREFIX + key[len(CREATE_KEY):], text))
        elif kind == "retired_session" and key.startswith(RETIRED_KEY):
            rendered = text if text is not None else json.dumps(
                {"retired_at": row["created_at"], **({"expires": True} if row["expiring"] else {})})
            out.append((RETIRED_PREFIX + key[len(RETIRED_KEY):], rendered))
        elif kind in _KEPT_KINDS and text is not None:
            receipt, legacy = _KEPT_KINDS[kind]
            out.append((legacy + key[len(receipt):], _retired_worker(row, text) if kind == "run_tombstone" else text))
        elif kind == "declared_key" and key.startswith(DECLARED_KEY) and row["session_id"] is not None:
            out.append((API_DECLARED_PREFIX + key[len(DECLARED_KEY):], row["session_id"]))
        yield from (entry for entry in out if entry[0] not in skip)
