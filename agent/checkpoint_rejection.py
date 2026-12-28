"""Retire a rejected Codex checkpoint only when the failed POST proves which one."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
import logging
import re
from typing import Any, NamedTuple

from agent.agent_init_session import agent_interface
from agent.route_verdicts import route_visit
from hermes_cli.auth_constants import DEFAULT_CODEX_BASE_URL
from session_rules.checkpoints import is_usable_checkpoint
from session_rules.turns import message_uid_or_none

logger = logging.getLogger(__name__)


def _encrypted_fields(value):
    if isinstance(value, dict):
        return int("encrypted_content" in value) + sum(_encrypted_fields(v) for v in value.values())
    if isinstance(value, list):
        return sum(_encrypted_fields(v) for v in value)
    return 0


def _checkpoint(body):
    items = body.get("input")
    if not isinstance(items, list) or not items or not is_usable_checkpoint(items[0]):
        return None
    if (body.get("previous_response_id") or body.get("conversation") or _encrypted_fields(items) != 1
            or any(item.get("type") == "compaction" for item in items[1:])):
        return None  # invalid_encrypted_content does not identify an input index
    return items[0]


class _Owner(NamedTuple):
    session_id: str
    holder: str
    mode: str
    provider: str
    endpoint: str
    model: str
    visit: int


def _owner(agent):
    return _Owner(agent.session_id, getattr(agent, "_active_session_turn_lease_holder", ""),
                  agent.api_mode, agent.provider, agent.base_url, agent.model, route_visit(agent))


@dataclass(frozen=True)
class _Replay:
    owner: _Owner
    store: Any
    revision: Any
    uid: str
    items: list
    checkpoint: dict


def capture_replay(agent, messages, request):
    """Freeze the generation before dispatch, never by rereading after failure."""
    try:
        if not messages or not (checkpoint := _checkpoint(request)):
            return None
        owner = _owner(agent)
        if (not owner.holder or getattr(agent, "_persist_disabled", False) or owner.provider != "openai-codex"
                or owner.endpoint.rstrip("/") != DEFAULT_CODEX_BASE_URL or request.get("model") != owner.model):
            return None
        matches = [(row, item) for row in messages for item in row.get("codex_reasoning_items") or []
                   if item.get("encrypted_content") == checkpoint["encrypted_content"]]
        if len(matches) != 1:
            return None
        row, item = matches[0]
        uid = message_uid_or_none(row)
        if (not uid or not row.get("_db_persisted") or row.get("role") != "assistant"
                or not is_usable_checkpoint(item) or item.get("_issuer_kind") != "codex_backend"
                or item.get("_issuer_model") != agent.model):
            return None
        store = agent_interface(agent)
        if store is not None:
            # The turn's own append moves count/high id, but not the rewrite generation.
            # Never grant the current generation to a stale or detached history.
            revision = store.messages.conversation_revision(owner.session_id)
            items = row["codex_reasoning_items"]
            if store.messages.checkpoint_read_matches(owner.session_id, uid, revision.transcript_revision, items):
                return _Replay(owner, store, revision, uid, deepcopy(items), deepcopy(checkpoint))
    except Exception:  # health: allow BLE001 -- optional persistence cannot block dispatch
        logger.debug("Checkpoint replay could not be pinned")
    return None


# Only unqualified encryption failures. In particular, do not infer that a
# provider naming some other path actually meant the sole encrypted input.
_REJECTION = re.compile(
    r"(?:the )?(?:invalid encrypted (?:input|content)|encrypted (?:input|content) "
    r"(?:(?:was )?rejected|could not be verified|is invalid))\.?", re.IGNORECASE,
)


def retire_rejected_replay(agent, replay, error):
    """The SDK response's request, not a classifier guess or the planned input, proves replay."""
    try:
        from openai import BadRequestError

        if not isinstance(error, BadRequestError) or error.code != "invalid_encrypted_content":
            return
        response = error.response
        if response.status_code != 400 or response.request is not error.request:
            return
        refusal = response.json()["error"]
        # Be stricter than the retry classifier. A conflicting field, item index or
        # unrelated server error cannot authorize a durable change.
        if (refusal.get("code") != "invalid_encrypted_content" or refusal.get("param") is not None
                or refusal.get("type") != "invalid_request_error"
                or not _REJECTION.fullmatch(str(refusal.get("message")).strip())):
            return
        request = response.request
        if request.method != "POST" or str(request.url) != DEFAULT_CODEX_BASE_URL + "/responses":
            return
        body = json.loads(request.content)
        if body.get("model") != agent.model or _checkpoint(body) != replay.checkpoint:
            return
        from agent.session_persistence import _persist_lock

        with _persist_lock(agent):
            if (agent_interface(agent) is replay.store and _owner(agent) == replay.owner
                    and not getattr(agent, "_persist_disabled", False)):
                replay.store.messages.retire_checkpoint(
                    replay.owner.session_id, replay.uid, replay.items, replay.revision, turn_lease_holder=replay.owner.holder,
                )
    except Exception:  # health: allow BLE001 -- never mask the original provider error or change its retry
        logger.debug("Rejected checkpoint could not be retired")
