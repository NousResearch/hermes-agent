"""The prompt of the access group serving a turn (``gateway.access_groups``), placed beside the
channel prompt: the group's configured ``prompt`` plus what plugins return from the
``access_group_fields`` hook, in registration order, 8000 characters in all (a contribution that
would overflow is dropped whole, with a WARNING). The hook runs in the serving profile's runtime
and secret scope, bounded, without holding the event loop, once per (session, group, digest of the
group's fields and prompt): the text enters the agent's signature, so it stays stable for a session.
Only answers are cached (``None`` too); a callback that raises or times out is asked again on a later
turn (one that timed out is skipped for ``plugins`` timeout suppression, 60 s, in every session).

Each callback is asked through ``PluginManager.ainvoke_hook_callback``: ``async def`` callbacks are
awaited on the gateway loop under ``plugins.hook_callback_timeout`` (cancelled when it passes), every
other callback runs through the bounded hook path on a thread of its own, so a callback that blocks
holds neither the loop nor the loop's default executor, only its own turn.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
from collections import OrderedDict
from typing import Any, Callable, Optional, cast

from gateway import access_groups

logger = logging.getLogger(__name__)

HOOK = "access_group_fields"
MAX_PROMPT_CHARS = 8000
# Sessions whose answers are kept; an evicted session asks its plugins again on its next turn.
CACHE_ENTRIES = 2048

_cache: OrderedDict[tuple, tuple[tuple[Callable, Optional[str]], ...]] = OrderedDict()
_cache_lock = threading.Lock()
_UNASKED = object()


def digest(value: Any) -> str:
    """16 hex characters of SHA-256 over canonical JSON."""
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _payload(source: Any, session_key: Optional[str], group: Any, profile: Optional[str]) -> dict[str, Any]:
    """The hook's kwargs. ``profile``: the group's, else the serving profile (the bot's own; the hook
    runs in its scope). ``fields``: the namespaces this profile's plugins registered."""
    from hermes_cli import access_fields
    from hermes_cli.middleware import OBSERVER_SCHEMA_VERSION
    from hermes_cli.profiles import get_active_profile_name
    from hermes_constants import get_hermes_home
    platform = getattr(source, "platform", None)
    return {
        "platform": str(getattr(platform, "value", platform) or ""), "scope_id": str(getattr(source, "scope_id", "") or ""),
        "group": group.name, "restricted": bool(group.restricted), "profile": profile or get_active_profile_name(),
        "fields": access_fields.valid_namespaces(group.fields, home=get_hermes_home()),
        "session_key": session_key or "", "user_id": str(getattr(source, "user_id", "") or ""),
        "telemetry_schema_version": OBSERVER_SCHEMA_VERSION,
    }


async def turn_prompt(runner: Any, source: Any, session_key: Optional[str], channel_prompt: Optional[str], *,
                      internal: bool) -> Optional[str]:
    """The channel prompt for this turn with the serving access group's prompt added; *channel_prompt*
    unchanged for a source whose server is not governed. *internal*: the turn reuses the session's
    pinned channel inputs (internal and synthetic turns), so the hook does not fire for it."""
    if internal:
        return channel_prompt
    try:
        resolution = access_groups.source_resolution(runner, source)
        group = resolution.group if resolution.admitted else None
    except Exception:
        logger.warning("Access group prompt for %s/%s: resolving the source failed; the channel prompt runs alone",
                       getattr(source, "platform", None), getattr(source, "chat_id", None), exc_info=True)
        return channel_prompt
    if group is None:
        return channel_prompt
    try:
        payload = _payload(source, session_key, group, resolution.profile)
        key = (session_key, payload["platform"], payload["scope_id"], group.name, payload["profile"],
               digest([group.prompt, group.restricted, payload["fields"]]))
        contributions, asked = await _contributions(key, payload)
    except Exception:  # fail-open: the hook adds to the prompt, it never ends the turn (cancellation passes)
        logger.warning("Hook '%s' failed for access group %s; its prompt runs alone", HOOK, group.name, exc_info=True)
        contributions, asked = [], False
    text = _group_text(group.name, group.prompt, contributions, warn=asked)
    return "\n\n".join(part for part in (channel_prompt, text) if part) or channel_prompt


def _group_text(group: str, prompt: str, contributions: list[tuple[Callable, str]], *, warn: bool) -> str:
    """The group's prompt with each contribution appended in order while the whole stays within
    :data:`MAX_PROMPT_CHARS`; one that would pass it is dropped whole."""
    text = (prompt or "").strip()
    for callback, piece in contributions:
        joined = f"{text}\n\n{piece}" if text else piece
        if len(joined) > MAX_PROMPT_CHARS:
            if warn:
                logger.warning("Access group %s: the prompt from %s would pass %d characters and was dropped",
                               group, getattr(callback, "__module__", "?"), MAX_PROMPT_CHARS)
            continue
        text = joined
    return text


async def _contributions(key: tuple, payload: dict[str, Any]) -> tuple[list[tuple[Callable, str]], bool]:
    """``([(callback, text), ...], asked)`` in registration order: cached answers for *key*, the
    other callbacks asked now (*asked* True when any was). Answers are cached; failures are not."""
    from hermes_cli import lifecycle, plugins
    if lifecycle.hook_known_unused(HOOK) or not await plugins.ahas_hook(HOOK):
        return [], False
    manager = plugins.get_plugin_manager()
    callbacks = manager.iter_hook_callbacks(HOOK)
    with _cache_lock:
        cached = _cache.get(key, ())
    answers: list[tuple[Callable, Optional[str]]] = []
    asked = False
    for callback in callbacks:
        answer = next((text for known, text in cached if known is callback), _UNASKED)
        if answer is _UNASKED:
            asked = True
            answered, answer = await _ask(manager, callback, payload)
            if not answered:
                continue  # raised or timed out: asked again on a later turn
        answers.append((callback, cast(Optional[str], answer)))
    with _cache_lock:
        _cache[key] = tuple(answers)
        _cache.move_to_end(key)
        while len(_cache) > CACHE_ENTRIES:
            _cache.popitem(last=False)
    return [(callback, text) for callback, text in answers if text], asked


async def _ask(manager: Any, callback: Callable, payload: dict[str, Any]) -> tuple[bool, Optional[str]]:
    """``(answered, text)`` from one callback, given its own copy of the fields. Whatever the
    callback raises, cancellation included, is its failure; only a cancellation of this turn passes."""
    answered, result = await manager.ainvoke_hook_callback(
        HOOK, callback, **dict(payload, fields=copy.deepcopy(payload["fields"])))
    return (True, _prompt_of(callback, result)) if answered else (False, None)


def _prompt_of(callback: Callable, result: Any) -> Optional[str]:
    """The text of a ``{"prompt": str}`` answer; ``None`` for no answer, another shape or a text no
    group could hold (WARNING)."""
    if result is None:
        return None
    text = result.get("prompt") if isinstance(result, dict) else None
    if not isinstance(text, str) or len(text.strip()) > MAX_PROMPT_CHARS:
        logger.warning("Hook '%s' callback %s returned %s, not None or {\"prompt\": str} of at most %d characters;"
                       " ignored", HOOK, getattr(callback, "__name__", callback), type(result).__name__,
                       MAX_PROMPT_CHARS)
        return None
    return text.strip() or None
