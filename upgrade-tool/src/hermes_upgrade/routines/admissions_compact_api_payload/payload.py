"""Offline sweep of retained API admissions; never opens media or changes authority state."""

import base64
import hashlib
import json
import sqlite3

from hermes_upgrade import RELEASES
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api_compaction_memory import State, Sweep

# v0.22.1 gateway/session_api_media.py:7,82,118-121; v1.0.2 _admission_owner.py:359-362.
_MIME_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}
_RETAINED = "hermes-retained:"
_CANDIDATES = (
    "SELECT admission_id FROM session_admissions WHERE status='terminal' AND principal_id='api' "
    "AND ((json_type(payload_json, '$.api_turn_v1.media') IS NOT NULL "
    "AND payload_json LIKE '%data:image/%') OR (json_type(payload_json, '$.api_turn_v1.history')='array' "
    "AND request_id NOT LIKE 'responses:%'))"
)
_PAYLOADS = _CANDIDATES.replace("SELECT admission_id", "SELECT payload_json, request_id")
_RECHECK = _PAYLOADS + " AND admission_id=?"
_UPDATE = "UPDATE session_admissions SET payload_json=? WHERE admission_id=?"
_ASCII_FALLBACK = RELEASES[RELEASES.index("0.23.6"):]


# Copied from hermes-agent v0.22.1 gateway/session_api_media.py:12-21; changes: MIME keys only; return bytes.
def _data_url_bytes(url):
    header, _, encoded = url.partition(",")
    mime = header[len("data:"):].split(";", 1)[0].strip().lower()
    if not url.lower().startswith("data:") or mime not in _MIME_TYPES or ";base64" not in header.lower():
        return None
    try:
        return base64.b64decode(encoded, validate=True)
    except ValueError:
        return None


# Original: S21 vetoes any substitution without complete ordered correspondence.
def _image_changes(content, media) -> tuple[dict[int, str], bool]:
    if not isinstance(content, list) or not media:
        return {}, False
    digests = tuple(reference["sha256"] for reference in media)
    observed, replacements = [], {}
    inline = 0
    for index, part in enumerate(content):
        if not isinstance(part, dict) or part.get("type") != "image_url":
            continue
        url = (part.get("image_url") or {}).get("url", "")
        decoded = _data_url_bytes(url) if url else None
        if decoded is not None:
            digest = hashlib.sha256(decoded).hexdigest()
            observed.append(digest)
            # The tagged iterator does not advance for retained parts. The
            # ordered proof below can veto, but cannot pair them differently.
            if inline < len(digests) and digest == digests[inline]:
                replacements[index] = _RETAINED + digest
            inline += 1
        elif url.startswith(_RETAINED):
            observed.append(url.removeprefix(_RETAINED))
    if replacements and (tuple(observed) != digests or len(replacements) != inline):
        return {}, True
    return replacements, False


# Copied from hermes-agent v1.0.2 session_rules/api_payloads.py:46-62; changes: S21 veto and damage bit.
def _compacted_payload(payload, request_id):
    data = payload["api_turn_v1"]
    replacements, veto = _image_changes(payload.get("text"), data.get("media"))
    drop = isinstance(data.get("history"), list) and not request_id.startswith("responses:")
    if not replacements and not drop:
        return None, veto
    text = payload.get("text")
    if replacements:
        text = list(text)
        for index, url in replacements.items():
            part = text[index]
            text[index] = {**part, "image_url": {**part["image_url"], "url": url}}
    data = payload["api_turn_v1"]
    return {**payload, "text": text, "api_turn_v1": {**data, "history": None} if drop else data}, veto


# Copied from hermes-agent v0.23.6 persistence/sqlite/authority/_runtime.py:110-122; changes: era gate.
def _encode(payload: dict, target: str) -> str:
    # Pre-fallback canonical encoding: v0.22.1 hermes_state_runtime.py:28-34.
    options = {"sort_keys": True, "separators": (",", ":"), "allow_nan": False}
    encoded = json.dumps(payload, ensure_ascii=False, **options)
    if target in _ASCII_FALLBACK and not encoded.isascii():
        try:
            encoded.encode("utf-8")
        except UnicodeEncodeError:
            return json.dumps(payload, ensure_ascii=True, **options)
    return encoded


# Copied from hermes-agent v1.0.2 persistence/sqlite/authority/_admission_owner.py:365-370; changes: flag.
def scan(db: sqlite3.Connection) -> Sweep:
    try:
        if sqlitex.table_exists(db, "session_admissions"):
            return Sweep(tuple(row[0] for row in db.execute(_CANDIDATES)))
    except sqlite3.Error:
        return Sweep(scan_failed=True)
    return Sweep()


# Original: the read-stage IDs schedule one sweep, without transforming a payload in the probe.
def pending(db: sqlite3.Connection, state: State) -> bool:
    sweep = state.invocation
    return (state.extra.eligible and isinstance(sweep, Sweep) and not sweep.attempted
            and (bool(sweep.ids) or sweep.scan_failed))


# Copied from hermes-agent v1.0.2 persistence/sqlite/authority/_admission_owner.py:372-390; changes: S21.
def run(db: sqlite3.Connection, state: State) -> None:
    sweep = state.invocation
    if not pending(db, state) or not isinstance(sweep, Sweep):
        return
    sweep.attempted = True
    if sweep.scan_failed:
        state.stop("admissions-compact-api-payload", "Could not scan API admissions in state.db.")
    suspect = False
    try:
        for row_id in sweep.ids:
            row = db.execute(_RECHECK, (row_id,)).fetchone()
            if row is None:
                continue
            payload, veto = _compacted_payload(json.loads(row[0]), row[1])
            suspect |= veto
            if payload is not None:
                db.execute(_UPDATE, (_encode(payload, state.target), row_id))
    except Exception:
        state.stop("admissions-compact-api-payload", "Could not compact API admissions in state.db.")
    if suspect:
        state.ctx.owe("damaged", "S21: Inconsistent API image correspondence in state.db; image parts kept.")
