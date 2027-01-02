"""Conversation-affinity request headers for session-aware relays and proxies.

Three sources, one merge point:

* ``x-opencode-session`` — OpenCode (opencode.ai Zen/Go relay) pins requests that share this
  value to the same upstream backend, which keeps its prompt cache warm across the turns of one
  conversation. Always sent to OpenCode targets.
* ``providers.<name>.session_affinity_header`` — an opt-in header NAME on a custom provider entry
  (default off). Session-aware proxies fronting a stateful backend (LiteLLM's ``x-litellm-session-id``,
  self-hosted Claude/OpenAI gateways) otherwise classify an agent-loop request whose last message is
  a ``tool_result`` as a new conversation and replay the whole history upstream (#86241, #104449).
* ``providers.<name>.extra_headers`` values naming ``{{session.id}}`` or ``{{user.id}}`` — one shared
  gateway key serves many people and chats, and every gateway reads its own header names and shapes
  (LiteLLM's ``x-litellm-end-user-id``, Portkey's JSON ``x-portkey-metadata``, #116779).

The value only has to be opaque and consistent per conversation, so it is derived the same way as
the other affinity hints Hermes already sends (OpenRouter's sticky ``session_id``, xAI's
``x-grok-conv-id``): the host-declared routing scope first (a host that names its own conversation,
#96811), then the ambient conversation ROOT (stable across compaction rotation and delegate trees),
then the physical session id — normalized through ``_cache_scope_from_session_id`` so cron fires of
one job share a scope. Auxiliary calls (compression, titles, vision, MoA) have no session handle and
resolve the ambient value, so they stay on the conversation's backend too (#70820).

Every request — main turn on any transport, auxiliary calls — goes through
:func:`merge_session_affinity_headers` so the headers cannot drift per code path.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from typing import Any, Optional
from urllib.parse import quote

logger = logging.getLogger(__name__)

_HEADER_ID_SAFE = "@+:/=,!#$&'()*;?"  # printable characters real ids use; never a quote, backslash or control

OPENCODE_SESSION_HEADER = "x-opencode-session"
COMMANDCODE_SESSION_HEADER = "CommandCode-Session-Id"
_COMMANDCODE_PROVIDERS = frozenset({
    "commandcode",
    "commandcode-chat",
    "commandcode-anthropic",
    "commandcode-claude",
})
_COMMANDCODE_MAX_SESSION_ID_LEN = 256


def opencode_transport(provider: Optional[str], model: Optional[str], base_url: Optional[str]) -> tuple[Optional[str], str]:
    """``(api_mode, base_url)`` re-derived per model for an OpenCode relay target; ``(None, base_url)`` otherwise.

    OpenCode Zen/Go serve Responses-only (``gpt-*``, ``grok-*``, ``muse-spark``), Anthropic-wire
    (``minimax-*``, ``qwen*``, ``claude-*``) and chat/completions models behind one provider, so a
    provider-level or persisted ``api_mode`` is wrong for every model but the one it was saved for.
    The main runtime (``hermes_cli/runtime_provider.py``) always re-derives from the effective model;
    auxiliary resolution must agree or ``gpt-5.6-luna`` compression 500s on /chat/completions (#98799).
    Built-in families, custom entries named after one (``opencode-go-bridge``, #85589) and opencode.ai
    hosts all count.
    """
    from hermes_cli.models import normalize_opencode_base_url, normalize_opencode_model_id, opencode_model_api_mode
    from hermes_cli.runtime_provider_custom import _get_named_custom_provider, _opencode_family_for_custom

    url = str(base_url or "")
    family = _opencode_family_for_custom(str(provider or ""), url)
    if family is None:
        return None, url
    # A custom entry that declares its own api_mode keeps it, exactly like the main runtime
    # (_resolve_named_custom_runtime only re-derives when the entry has none).
    if (_get_named_custom_provider(str(provider or "")) or {}).get("api_mode"):
        return None, url
    # ``<provider>/<model>`` config ids are stripped against the entry name before the family lookup.
    api_mode = opencode_model_api_mode(family, normalize_opencode_model_id(provider, model))
    return api_mode, normalize_opencode_base_url(provider, api_mode, url)


def is_opencode_target(provider: Optional[str], base_url: Optional[str]) -> bool:
    """True when *provider* or *base_url* addresses the OpenCode relay.

    Matches the built-in opencode-zen/go providers, custom
    ``opencode-<family>-*`` providers, and any base_url hosted on opencode.ai.
    """
    try:
        from hermes_cli.models import opencode_provider_family

        if opencode_provider_family(provider) is not None:
            return True
    except Exception:
        pass
    try:
        from agent.anthropic_endpoints import _is_opencode_endpoint

        return _is_opencode_endpoint(str(base_url or ""))
    except Exception:
        return False


def resolve_affinity_key(session_id: Optional[str] = None) -> str:
    """Return the normalized rotation-stable conversation affinity key ("" when unknown)."""
    try:
        from agent.portal_tags import get_affinity_scope, get_conversation_context
        from agent.transports.codex import _cache_scope_from_session_id

        return _cache_scope_from_session_id(get_affinity_scope() or get_conversation_context() or session_id)
    except Exception:
        return str(session_id or "")


def opencode_session_headers(
    provider: Optional[str],
    base_url: Optional[str],
    session_id: Optional[str] = None,
) -> dict[str, str]:
    """Return ``{"x-opencode-session": <key>}`` for OpenCode targets, else ``{}``.

    OpenCode targets always get a key: when no conversation/session key resolves, an
    ephemeral ``oneshot-<hex>`` value is generated (OpenCode Go rejects requests without
    the header, #105841)."""
    if not is_opencode_target(provider, base_url):
        return {}
    key = resolve_affinity_key(session_id)
    if not key:
        # Stateless one-shot requests (commit messages, summaries, standalone prompts outside
        # a session) lack an ambient conversation or session id. OpenCode Go strictly requires
        # x-opencode-session on every request (HTTP 400 MissingSessionID if absent, #105841)
        # so generate an ephemeral session id fallback.
        key = f"oneshot-{uuid.uuid4().hex[:16]}"
    return {OPENCODE_SESSION_HEADER: key}


def is_commandcode_target(provider: Optional[str], base_url: Optional[str]) -> bool:
    """True when the request is going to CommandCode's API.

    The destination decides: a ``base_url`` counts only when it is hosted on ``commandcode.ai``, whatever the
    provider label says (a ``commandcode`` profile pointed at another endpoint must not leak the session id
    there). With no ``base_url`` the built-in ``commandcode`` / ``commandcode-anthropic`` profiles (and their
    aliases) count, since they resolve to CommandCode's own endpoint.
    """
    from utils import base_url_host_matches

    if str(base_url or "").strip():
        return base_url_host_matches(str(base_url), "commandcode.ai")
    return str(provider or "").strip().lower() in _COMMANDCODE_PROVIDERS


def _sanitize_commandcode_session_id(raw: str) -> str:
    """CommandCode accepts any printable ASCII string up to 256 characters. An id that already is one is sent
    as is; any other non-empty id (edge spaces, non-ASCII, control characters, too long) becomes a stable ``sid-<sha256>``
    so the same conversation keeps the same header and two ids never collapse into one."""
    if not raw:
        return ""
    # Edge spaces are illegal in an HTTP header value (h11 refuses the whole request), so such an id is encoded.
    if (len(raw) <= _COMMANDCODE_MAX_SESSION_ID_LEN and raw == raw.strip()
            and all(0x20 <= ord(ch) <= 0x7E for ch in raw)):
        return raw
    return "sid-" + hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()


def commandcode_session_headers(
    provider: Optional[str],
    base_url: Optional[str],
    session_id: Optional[str] = None,
) -> dict[str, str]:
    """Return ``{"CommandCode-Session-Id": <key>}`` for CommandCode targets, else ``{}``.

    CommandCode's Provider API requires ``CommandCode-Session-Id`` on every
    ``/v1/chat/completions``, ``/v1/responses``, and ``/v1/messages`` request
    (HTTP 400 ``session_id_required`` if omitted, #172231). When no ambient
    conversation/session key resolves, fall back to an ephemeral ``oneshot-<hex>``
    value so stateless auxiliary calls also succeed.
    """
    if not is_commandcode_target(provider, base_url):
        return {}
    key = _sanitize_commandcode_session_id(resolve_affinity_key(session_id))
    if not key:
        key = f"oneshot-{uuid.uuid4().hex[:16]}"
    return {COMMANDCODE_SESSION_HEADER: key}


def custom_provider_session_affinity_headers(
    base_url: Optional[str],
    session_id: Optional[str] = None,
) -> dict[str, str]:
    """Return ``{<session_affinity_header>: <key>}`` when the route's provider entry declares one, else ``{}``."""
    try:
        from hermes_cli.config import get_custom_provider_session_affinity_header

        header = get_custom_provider_session_affinity_header(str(base_url or ""))
    except Exception:
        return {}
    if not header:
        return {}
    key = resolve_affinity_key(session_id)
    return {header: key} if key else {}


def custom_provider_request_headers(
    provider: Optional[str], base_url: Optional[str], session_id: Optional[str] = None,
    requested_provider: Optional[str] = None, api_key: Any = None,
) -> dict[str, str]:
    """The route's ``extra_headers`` that name ``{{session.id}}`` or ``{{user.id}}``, filled in for this request.

    ``user.id`` is who sent the turn being answered (``uid:<n>``, the local account, for a chat typed on this
    computer), ``""`` when no one person did. A header whose placeholders are all empty is not sent. Ids come from chat
    platforms, so anything that could end a header line or a JSON string is percent-encoded."""
    if not base_url:
        return {}
    try:
        from agent.custom_entry_pool import custom_header_name
        from hermes_cli.config_providers import HEADER_PLACEHOLDER, get_custom_provider_header_templates

        templates = get_custom_provider_header_templates(
            str(base_url), lambda: custom_header_name(provider, requested_provider, str(base_url), api_key))
        if not templates:
            return {}
        from gateway.session_context import get_session_env

        values = {
            "session.id": quote(resolve_affinity_key(session_id), safe=_HEADER_ID_SAFE),
            "user.id": quote(get_session_env("HERMES_SESSION_ACTOR_ID"), safe=_HEADER_ID_SAFE),
        }
        return {
            name: HEADER_PLACEHOLDER.sub(lambda m: values[m[1]], template) for name, template in templates.items()
            if any(values[key] for key in HEADER_PLACEHOLDER.findall(template))
        }
    except Exception:
        logger.debug("custom-provider request headers skipped", exc_info=True)
        return {}


def merge_session_affinity_headers(
    kwargs: dict[str, Any],
    provider: Optional[str],
    base_url: Optional[str],
    session_id: Optional[str] = None,
    requested_provider: Optional[str] = None,
    api_key: Any = None,
) -> dict[str, Any]:
    """Merge the affinity header(s) into ``kwargs["extra_headers"]`` (in place).

    Existing per-request headers win, so a caller-pinned value is preserved.
    Targets with no source configured are left untouched.
    """
    headers = opencode_session_headers(provider, base_url, session_id)
    headers.update(commandcode_session_headers(provider, base_url, session_id))
    headers.update(custom_provider_session_affinity_headers(base_url, session_id))
    headers.update(custom_provider_request_headers(provider, base_url, session_id, requested_provider, api_key))
    if headers:
        existing = kwargs.get("extra_headers")
        merged = dict(existing) if isinstance(existing, dict) else {}
        existing_lower = {str(k).lower() for k in merged}
        for key, value in headers.items():
            if key.lower() not in existing_lower:
                merged[key] = value
                existing_lower.add(key.lower())
        kwargs["extra_headers"] = merged
    return kwargs


def layer_caller_headers(kwargs: dict, extra_headers: Optional[dict]) -> None:
    """Lay a caller's ``extra_headers`` over the ones ``_build_call_kwargs`` added. The caller wins per
    header name (any casing), but the session-affinity headers the build added stay: CommandCode refuses
    a request without its session id (#172231), OpenCode Go without ``x-opencode-session``."""
    if not extra_headers:
        return
    caller = {str(k).lower() for k in extra_headers}
    built = {k: v for k, v in (kwargs.get("extra_headers") or {}).items() if str(k).lower() not in caller}
    kwargs["extra_headers"] = {**built, **extra_headers}
