"""Read-only provenance validation for gateway session browsing and resumption."""

from __future__ import annotations

import dataclasses
import json
import re

from gateway.config import Platform
from gateway.session import SessionSource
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


def corroborated_origin(runner, current: SessionSource, row: dict, origin: SessionSource) -> bool:
    """Full origin, dedicated columns and the stored canonical key must agree."""
    if row.get("source") != origin.platform.value:
        return False
    if any(str(row.get(key) or "") != str(getattr(origin, key) or "")
           for key in ("user_id", "chat_id", "chat_type", "thread_id")):
        return False
    identity = identity_of(current)
    profile = identity.runtime_profile if identity else current.profile or "default"
    if row.get("profile_name") not in (None, "", profile) or not same_profile(current, origin):
        return False
    # Bind the durable source to the already resolved profile only after its provenance agrees.
    # This retains the receiving bridge's alias namespace without re-routing the inbound event.
    if identity is not None:
        if identity.multiplexed and row.get("profile_name") != profile:
            return False
        origin = replace_source(current, **{
            field.name: getattr(origin, field.name) for field in dataclasses.fields(origin) if field.init})
    stored_key = row.get("session_key")
    return bool(stored_key and stored_key == runner._session_key_for_source(origin)
                and runner._same_origin_chat(current, origin))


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
    origin = runner._gateway_session_origin_for_id(str(row.get("id") or ""))
    if not isinstance(origin, SessionSource):
        origin = decode_origin(row.get("origin_json"))
    labels = [row.get("display_name"), row.get("chat_id")]
    if isinstance(origin, SessionSource) and origin.platform == Platform.MATRIX:
        labels = [origin.chat_name, origin.chat_id, *labels]
    room = next((value.strip() for value in labels if isinstance(value, str) and value.strip()), "")
    if room:
        decorated["title"] = f"{row.get('title') or '—'} — {room}"
    return decorated


def normalized_resume_source(runner, source: SessionSource) -> SessionSource:
    """Topic recovery must retain the identity already attached at ingress."""
    recovered = runner._normalize_source_for_session_key(source)
    return source if recovered is source else replace_source(source, thread_id=recovered.thread_id)
