"""Non-secret admission witness for a queued automatic review.

Only the ordinary same-route review on the managed local endpoint can move to
an owner worker. Other queued jobs are fenced if their old owner closes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


def runtime_signature(agent):
    # A configured URL with credentials, query parameters or fragments is not a
    # public route identity. Never retain one in a pending owner intent.
    raw = getattr(agent, "base_url", None)
    if not isinstance(raw, str) or not raw:
        return None
    parsed = urlsplit(raw)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or
            parsed.username or parsed.password or parsed.query or parsed.fragment or
            parsed.hostname not in ("localhost", "127.0.0.1", "::1") or
            parsed.path.rstrip("/") not in ("", "/v1")):
        return None
    return (getattr(agent, "provider", None), getattr(agent, "requested_provider", None),
            getattr(agent, "model", None), raw.rstrip("/"), getattr(agent, "api_mode", None))


def task_signature(agent, cfg):
    cfg = cfg or {}
    if not isinstance(cfg, dict):
        return None
    # No custom route or explicit credential is moved to the fresh owner worker.
    provider = str(cfg.get("provider") or "").strip()
    model = str(cfg.get("model") or "").strip()
    if (provider not in ("", "auto", getattr(agent, "provider", None)) or
            model not in ("", getattr(agent, "model", None)) or
            cfg.get("base_url") or cfg.get("api_key") or cfg.get("extra_tools") or
            str(cfg.get("defer") or "auto").strip().lower() != "auto"):
        return None
    budget = cfg.get("max_input_tokens")
    if budget is not None and type(budget) not in (int, float):
        return None
    return (budget,)


# Ignore only storage identities; tool metadata, data-use labels, reasoning,
# and all unfamiliar fields are part of the authorization witness.
_STORAGE_IDENTITIES = frozenset({"_db_persisted", "db_persisted", "_db_row_snapshot",
    "_row_id", "message_uid", "_tool_call_uid", "_tool_call_uids", "timestamp",
    "message_id", "_absorbed_message_uids", "_absorbed_row_ids"})


def snapshot_digest(messages):
    digest = hashlib.sha256()
    used = 0
    for message in messages:
        if not isinstance(message, dict):
            return None
        payload = json.dumps({k: v for k, v in message.items() if k not in _STORAGE_IDENTITIES},
                             sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        used += len(payload)
        if used > 8 * 1024 * 1024:
            return None
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class QueuedReviewIntent:
    session_id: str
    gateway_key: str
    scope: Any
    revision: Any
    snapshot: str
    runtime: tuple
    task: tuple
    tools: frozenset
    memory_flags: tuple[bool, bool]
    review_memory: bool
    review_skills: bool


def capture_queued_intent(agent, kwargs):
    """Called at original queue admission; no extra authority or secret snapshot."""
    key = getattr(agent, "_gateway_session_key", None)
    if (getattr(agent, "platform", None) not in ("cli", "tui", "desktop", "acp", "local") or
            not isinstance(key, str) or not key or kwargs.get("explicit") or
            kwargs.get("focus") or kwargs.get("media") or kwargs.get("_requeue_attempts")):
        return None
    memory, skills = kwargs.get("review_memory") is True, kwargs.get("review_skills") is True
    if not (memory or skills):
        return None
    try:
        from agent.agent_init_session import agent_interface
        store = agent_interface(agent)
        sid = getattr(agent, "session_id", None)
        route, task = runtime_signature(agent), task_signature(agent, kwargs.get("task_cfg"))
        if store is None or not sid or route is None or task is None:
            return None
        if store.messages.active_watermark(sid).last_active is None:
            return None
        revision = store.messages.conversation_revision(sid, include_lineage=True)
        if revision.active_count > 4096:
            return None
        original = snapshot_digest(kwargs.get("messages_snapshot") or ())
        canonical = snapshot_digest(row.as_openai_message()
                                    for row in store.messages.read_resume_conversations(sid).model)
        if (original is None or original != canonical or
                store.messages.conversation_revision(sid, include_lineage=True) != revision):
            return None
        return QueuedReviewIntent(sid, key, store.scope, revision, original, route, task,
            frozenset(getattr(agent, "valid_tool_names", ())),
            (getattr(agent, "_memory_enabled", False) is True,
             getattr(agent, "_user_profile_enabled", False) is True), memory, skills)
    except Exception:
        return None  # absence of a witness cannot grant transfer authority


def matches_fresh_agent(intent, agent, cfg):
    """Fresh credentials come from the old session's canonical current policy;
    compare only its public runtime and refuse broadened tool/memory permissions."""
    return (runtime_signature(agent) == intent.runtime and task_signature(agent, cfg) == intent.task and
            frozenset(getattr(agent, "valid_tool_names", ())) <= intent.tools and
            all(not now or was for now, was in zip(
                (getattr(agent, "_memory_enabled", False) is True,
                 getattr(agent, "_user_profile_enabled", False) is True), intent.memory_flags)))
