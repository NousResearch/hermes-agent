"""Read-only provenance validation for gateway session browsing and resumption."""

from __future__ import annotations

import dataclasses
import json
import re

from gateway.config import Platform
from gateway.session import SessionSource, build_session_key
from gateway.session_identity import identity_of, replace_source


_ID_FIELDS = ("user_id", "chat_id", "thread_id", "user_id_alt", "chat_id_alt", "profile",
              "scope_id", "guild_id", "prospective_thread_id", "parent_chat_id")


def decode_origin(persisted) -> SessionSource | None:
    """Accept complete typed origins; malformed/partial provenance proves nothing."""
    try:
        payload = json.loads(persisted) if isinstance(persisted, str) else persisted
        if not isinstance(payload, dict):
            return None
        if not {"platform", "chat_type", "chat_id", "user_id", "thread_id"}.issubset(payload):
            return None
        if not all(isinstance(payload[key], str) and payload[key] for key in ("platform", "chat_type")):
            return None
        if any(payload.get(key) is not None and not isinstance(payload[key], str) for key in _ID_FIELDS):
            return None
        if "shared_session" in payload and not isinstance(payload["shared_session"], bool):
            return None
        if payload.get("scope_id") and payload.get("guild_id") not in (None, payload["scope_id"]):
            return None
        return SessionSource.from_dict(payload)
    except (KeyError, TypeError, ValueError):
        return None


def has_identity(runner, source: SessionSource) -> bool:
    """An anonymous routing sink cannot prove ownership."""
    participant = source.user_id_alt or source.user_id
    if source.chat_type == "dm":
        return bool(source.chat_id or participant)
    return bool(source.chat_id and (participant or runner._is_shared_session_source(source)))


def same_profile(current: SessionSource, origin: SessionSource) -> bool:
    """Use the ingress identity when present, never re-resolve its runtime profile."""
    current_identity, origin_identity = identity_of(current), identity_of(origin)
    current_profile = current_identity.runtime_profile if current_identity else current.profile or "default"
    origin_profile = origin_identity.runtime_profile if origin_identity else origin.profile or "default"
    return current_profile == origin_profile


async def standalone_origins(runner, store, current: SessionSource, row: dict, live: SessionSource | None):
    """A standalone bot omits its own profile on the wire and uses agent:main even when named.

    Only the pinned launch identity, row stamp and owner of the handle that read this row
    together can supply the omitted name. Never infer one for a routed or legacy origin.
    """
    identity = identity_of(current)
    if (identity is None or identity.multiplexed or identity.runtime_profile == "default"
            or getattr(runner.config, "multiplex_profiles", None) is not False):
        return row, live
    profile = identity.runtime_profile
    if (identity.transport_profile != profile or current.profile not in (None, profile)
            or current.profile_route_rejected or row.get("profile_name") != profile
            or row.get("transport_profile") is not None):
        return row, live
    # Matrix may prefer a newer stored room over a stale live one, never a different owner.
    if live is not None and (live.profile_route_rejected or live.profile not in (None, profile)
                             or identity_of(live) not in (None, identity)):
        return row, live
    payload = row.get("origin_json")
    if isinstance(payload, str):
        payload = json.loads(payload)
    if (not isinstance(payload, dict) or "profile" in payload
            or await store.aio.sessions.store_owner() != profile):
        return row, live
    row = {**row, "origin_json": {**payload, "profile": profile}}
    # A restored route also lost the wire-invisible identity. Require the complete
    # durable proof before checking that route independently against the caller.
    if (live is not None and live.profile is None and identity_of(live) is None
            and runner._persisted_row_proves_owner(current, row)):
        live = replace_source(live, profile=profile)
    return row, live


def corroborated_origin(runner, current: SessionSource, row: dict, origin: SessionSource) -> SessionSource | None:
    """Full origin, dedicated columns and the stored canonical key must agree."""
    if row.get("source") != origin.platform.value:
        return None
    if any(str(row.get(key) or "") != str(getattr(origin, key) or "")
           for key in ("user_id", "chat_id", "chat_type", "thread_id")):
        return None
    identity = identity_of(current)
    profile = identity.runtime_profile if identity else current.profile or "default"
    if row.get("profile_name") not in (None, "", profile) or not same_profile(current, origin):
        return None
    # Bind the durable source to the already resolved profile only after its provenance agrees.
    # This retains the receiving bridge's alias namespace without re-routing the inbound event.
    if identity is not None:
        if identity.multiplexed and row.get("profile_name") != profile:
            return None
        origin = replace_source(current, **{
            field.name: getattr(origin, field.name) for field in dataclasses.fields(origin) if field.init})
    stored_key = row.get("session_key")
    if not stored_key:
        return None
    if stored_key == runner._session_key_for_source(origin):
        return origin
    if origin.platform == Platform.MATRIX:
        # Sharing can change after the last turn. Recognize a historical key, but let
        # _same_matrix_lane enforce its original per-user boundary before granting access.
        namespace = identity.session_key_profile if identity else (
            profile if getattr(runner.config, "multiplex_profiles", False) else None)
        for per_user in (True, False):
            if stored_key == build_session_key(origin, per_user, per_user, profile=namespace):
                return origin
    return None


def _ordinary_legacy_caller(runner, current: SessionSource, row: dict) -> bool:
    identity = identity_of(current)
    if (current.platform != Platform.TELEGRAM or row.get("source") != "telegram"
            or row.get("chat_type") not in ("dm", "group") or row.get("chat_type") != current.chat_type
            or row.get("profile_name") != "default" or current.profile not in (None, "", "default")
            or current.profile_route_rejected or getattr(runner.config, "multiplex_profiles", None) is not False):
        return False
    if identity is not None and (identity.multiplexed or identity.runtime_profile != "default"):
        return False
    if "thread_id" not in row or row["thread_id"] not in (None, "") or current.thread_id not in (None, ""):
        return False
    return all(getattr(current, key, None) in (None, "") and row.get(key) in (None, "")
               for key in ("user_id_alt", "chat_id_alt", "scope_id", "guild_id",
                           "prospective_thread_id", "parent_chat_id"))


async def legacy_telegram_origin(runner, current: SessionSource, row: dict) -> SessionSource | None:
    """Recover SQL-NULL origins only for ordinary, independently owned default-store rows."""
    if not _ordinary_legacy_caller(runner, current, row):
        return None
    chat, user = row.get("chat_id"), row.get("user_id")
    if (not isinstance(chat, str) or re.fullmatch(r"-?[0-9]+", chat) is None
            or not isinstance(user, str) or re.fullmatch(r"[0-9]+", user) is None or user != current.user_id):
        return None
    origin = SessionSource(platform=Platform.TELEGRAM, chat_id=chat, user_id=user,
                           chat_type=row["chat_type"], thread_id=row["thread_id"], profile="default")
    if runner._is_shared_session_source(origin):
        return None
    if await runner.persistence.aio.sessions.store_owner() != "default":
        return None
    return origin


def decorate_matrix_row(runner, row: dict) -> dict:
    """Label an already authorized row without mutating its query result."""
    decorated = dict(row)
    if row.get("source") != "matrix":
        return decorated
    # A moved session may still have an older route in the live routing table.
    labels = []
    for origin in (runner._gateway_session_origin_for_id(str(row.get("id") or "")),
                   decode_origin(row.get("origin_json"))):
        if (isinstance(origin, SessionSource) and origin.platform == Platform.MATRIX
                and origin.chat_id == row.get("chat_id")):
            labels.append(origin.chat_name)
    labels.extend((row.get("display_name"), row.get("chat_id")))
    room = next((value.strip() for value in labels if isinstance(value, str) and value.strip()), "")
    if room:
        decorated["title"] = f"{row.get('title') or '—'} — {room}"
    return decorated


def normalized_resume_source(runner, source: SessionSource) -> SessionSource:
    """Topic recovery must retain the identity already attached at ingress."""
    recovered = runner._normalize_source_for_session_key(source)
    return source if recovered is source else replace_source(source, thread_id=recovered.thread_id)
