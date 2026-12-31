"""How big the context is: provider-priced usage, the configured window and the per-image price.

- Usage anchor: the provider's real ``usage.prompt_tokens`` is the only authoritative context size; the
  local ``bytes/4`` estimate covers ONLY messages appended since.
- Context pin: ``model.context_length`` is an explicit pin that wins over provider metadata (#66168),
  labelled wherever a window is rendered.
- Image token cost: the per-image price learned from the provider's own usage, never from a vendor formula,
  bound per turn so every estimator prices images the same way.

Light callers (status bar, banner, ``/status``) read these helpers on every render, so every dependency
beyond the standard library and ``agent.frozen_value`` is imported inside the function that needs it.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import sys
from contextvars import ContextVar
from itertools import chain, repeat
from typing import Any, NamedTuple, Optional

from agent.frozen_value import freeze_or_unique

logger = logging.getLogger(__name__)

_Mapping = dict[str, Any]  # a transcript row, or an anchor's fields


def _prior(name: str, kind: type, *paths: str) -> _Mapping:
    """The namespace of the first old module (a path this code moved from) that holds ``name`` as a ``kind``;
    empty in a fresh process.

    A process that outlived an update may already hold one, with live state to share. A forwarding shim still
    executing (its import is what loads this module) lacks the name, so it never shadows the real old module."""
    for path in paths:
        module = sys.modules.get(path)
        if module is not None and isinstance(module.__dict__.get(name), kind):
            return module.__dict__
    return {}


# ---------------------------------------------------------------------------
# Usage anchor: provider-priced context size
# ---------------------------------------------------------------------------
#
# An anchor = provider usage at capture + a snapshot of the transcript position it priced:
# ``base_count`` (len(messages) at capture; the reply is not yet appended and is covered by
# ``completion_tokens``, so the delta walk skips an assistant row at that index), ``base_last_role``
# and ``base_last_fp`` (content fingerprint of the last priced message; compaction, splices and
# rewinds replace it -> anchor fails closed -> full estimation until the next real reading).
# A ``prompt_only`` anchor's reply was discarded for a retry: it owns no reply, so nothing is skipped.
#
# The fingerprint (not ``id()``) is the identity: the gateway re-reads the transcript from the DB every
# turn and a resumed session runs in a fresh process (#99421, #104462). The anchor also persists on the
# session row, and a restored one is honored only while the transcript still matches its fingerprint.

# Identity of a priced message = the provider-visible fields that round-trip the session DB
# byte-for-byte. Display/persistence metadata (timestamps, row ids, display kinds) is rewritten
# on reload and would only ever fail the match closed.
_FINGERPRINT_KEYS = ("role", "content", "api_content", "tool_call_id", "tool_calls")


def _digest(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8", "replace")).hexdigest()


def message_fingerprint(msg: Any) -> Optional[str]:
    """Stable digest of one transcript message over its provider-visible, persisted fields."""
    if not isinstance(msg, dict):
        return None
    payload = {k: msg[k] for k in _FINGERPRINT_KEYS if msg.get(k) is not None}
    try:
        return _digest(json.dumps(payload, sort_keys=True, default=str, ensure_ascii=True, separators=(",", ":")))
    except (TypeError, ValueError):
        return _digest(repr(sorted(payload.items())))


class PricedPrefix(NamedTuple):
    """A digested prefix beside the exact immutable values it was taken of, one entry per message."""

    digest: str
    fps: tuple[Optional[str], ...]
    rows: tuple[Any, ...]


_NOTHING_PRICED = PricedPrefix("", (), ())


class UsageAnchor(dict):
    """The anchor mapping, carrying the :class:`PricedPrefix` it was captured from or last matched, so that
    checking it again digests only messages whose values differ. A copy or pickle is a plain dict: the
    transcript never travels with the anchor."""

    __slots__ = ("priced",)

    def __init__(self, anchor: _Mapping, priced: Optional[PricedPrefix] = None) -> None:
        super().__init__(anchor)
        self.priced = priced

    def __reduce_ex__(self, _protocol: Any) -> tuple[Any, ...]:
        return dict, (dict(self),)


# Keep one class across an update so ``isinstance`` keeps reading the priced prefix of anchors already built.
UsageAnchor = _prior("UsageAnchor", type, "agent.compaction.usage_anchor", "agent.usage_anchor").get(
    "UsageAnchor", UsageAnchor)


def _price_prefix(messages: list[_Mapping], base_count: int,
                  known: PricedPrefix = _NOTHING_PRICED) -> Optional[PricedPrefix]:
    """Stable digest of the whole provider-priced prefix: a compaction can preserve the last priced row while
    rewriting the earlier ones, so the anchor binds to all of them. ``known`` lends its fingerprint to each
    message that still holds the same values."""
    prefix = messages[:base_count]
    if base_count <= 0 or len(prefix) < base_count or not all(isinstance(msg, dict) for msg in prefix):
        return None
    rows = tuple([freeze_or_unique([msg.get(k) for k in _FINGERPRINT_KEYS]) for msg in prefix])
    if rows == known.rows:
        return known
    before = zip(known.rows, known.fps)
    fps = tuple([old_fp if row == old_row else message_fingerprint(msg)
                 for msg, row, (old_row, old_fp) in zip(prefix, rows, chain(before, repeat((None, None))))])
    raw = json.dumps([(msg.get("role"), fp) for msg, fp in zip(prefix, fps)], separators=(",", ":"), ensure_ascii=True)
    return PricedPrefix(_digest(raw), fps, rows)


def _priced(anchor: Any) -> PricedPrefix:
    return (anchor.priced if isinstance(anchor, UsageAnchor) else None) or _NOTHING_PRICED


def capture_usage_anchor(prompt_tokens: Any, completion_tokens: Any, messages: list[_Mapping],
                         *, previous: Any = None) -> Optional[_Mapping]:
    """Build a usage anchor from provider-reported usage, or None when usage is unusable. ``previous`` is an
    anchor of the same transcript, whose digests are reused where its messages are unchanged."""
    try:
        pt, ct = int(prompt_tokens or 0), int(completion_tokens or 0)
    except (TypeError, ValueError):
        return None
    if pt <= 0 or not isinstance(messages, list) or not messages:
        return None  # some endpoints omit usage — caller keeps its anchor
    last = messages[-1]
    priced = _price_prefix(messages, len(messages), _priced(previous))
    return UsageAnchor({
        "prompt_tokens": pt,
        "completion_tokens": max(0, ct),
        "base_count": len(messages),
        "base_last_role": last.get("role") if isinstance(last, dict) else None,
        "base_last_fp": priced.fps[-1] if priced is not None else message_fingerprint(last),
        "base_prefix_fp": priced.digest if priced is not None else None,
    }, priced)


def _text(value: Any) -> Optional[str]:
    return value if isinstance(value, str) else None


def _serialize(anchor: Any) -> Optional[_Mapping]:
    """The one validator of an anchor mapping: its persisted fields as a plain dict, or None when it cannot
    price anything."""
    if not isinstance(anchor, dict):
        return None
    try:
        pt, ct, base_count = (int(anchor.get(k) or 0) for k in ("prompt_tokens", "completion_tokens", "base_count"))
    except (TypeError, ValueError):
        return None
    role, fp, prefix_fp = (_text(anchor.get(k)) for k in ("base_last_role", "base_last_fp", "base_prefix_fp"))
    if min(pt, base_count) <= 0 or not fp or not prefix_fp:
        return None
    return {"prompt_tokens": pt, "completion_tokens": max(0, ct), "base_count": base_count,
            "base_last_role": role, "base_last_fp": fp, "base_prefix_fp": prefix_fp,
            **({"prompt_only": True} if anchor.get("prompt_only") is True else {})}


def _anchor_matches(messages: list[_Mapping], anchor: Any) -> bool:
    """Whether *anchor* still prices the head of *messages*; the last row is checked first, so a rewritten
    transcript is refused without digesting the whole prefix."""
    facts = _serialize(anchor)
    if facts is None or len(messages) < facts["base_count"]:
        return False
    last = messages[facts["base_count"] - 1]
    if message_fingerprint(last) != facts["base_last_fp"] or last.get("role") != facts["base_last_role"]:
        return False
    priced = _price_prefix(messages, facts["base_count"], _priced(anchor))
    if priced is None or priced.digest != facts["base_prefix_fp"]:
        return False
    if isinstance(anchor, UsageAnchor):
        anchor.priced = priced
    return True


def unpriced_delta(messages: list[_Mapping], anchor: _Mapping) -> list[_Mapping]:
    """The messages appended since the anchor, without the first assistant row if the anchor owns that reply."""
    delta = messages[int(anchor.get("base_count") or 0):]
    owned = not anchor.get("prompt_only") and delta and isinstance(delta[0], dict) and delta[0].get("role") == "assistant"
    return delta[1:] if owned else delta


def anchored_context_tokens(messages: list[_Mapping], anchor: Optional[_Mapping], *,
                            charge_stale_thinking: bool = True) -> Optional[int]:
    """Anchored prompt+completion tokens plus a rough estimate of ONLY the messages appended since;
    None when the anchor is missing or stale. ``charge_stale_thinking`` is forwarded to the delta estimate."""
    if anchor is None or not isinstance(messages, list) or not _anchor_matches(messages, anchor):
        return None
    from agent.model_metadata import estimate_messages_tokens_rough

    total = int(anchor["prompt_tokens"]) + int(anchor.get("completion_tokens") or 0)
    delta = unpriced_delta(messages, anchor)
    return total + estimate_messages_tokens_rough(delta, charge_stale_thinking=charge_stale_thinking) if delta else total


def repriced_usage_anchor(anchor: Any, before: list[_Mapping], after: list[_Mapping]) -> Optional[_Mapping]:
    """*anchor* re-priced for an in-place rewrite of rows it priced (same rows, bodies replaced by
    recoverable stubs): its prompt count less the rough size the rewrite removed from the priced prefix,
    the fingerprints moved to *after*. Only the removed rough size is credited, so the provider-vs-rough
    gap stays whole. None when *anchor* does not price *before*, the row count changed, the prefix grew, or
    nothing would remain."""
    facts = _serialize(anchor)
    if facts is None or not isinstance(before, list) or not isinstance(after, list) or len(after) != len(before):
        return None
    base = facts["base_count"]
    priced = _price_prefix(after, base) if _anchor_matches(before, facts) else None
    if priced is None:
        return None
    from agent.model_metadata import estimate_messages_tokens_rough

    credit = estimate_messages_tokens_rough(before[:base]) - estimate_messages_tokens_rough(after[:base])
    if credit < 0 or credit >= facts["prompt_tokens"]:
        return None
    return {**facts, "prompt_tokens": facts["prompt_tokens"] - credit, "base_last_role": after[base - 1].get("role"),
            "base_last_fp": priced.fps[-1], "base_prefix_fp": priced.digest}


def anchored_reading(messages: list[_Mapping], anchor: Any, *, charge_stale_thinking: bool = True) -> Optional[tuple[int, str]]:
    """``(tokens, context_source)`` from *anchor* while it still prices *messages*, else None: exact
    (``provider_usage``) at its own position, ``provider_usage_plus_estimate`` once messages followed."""
    facts = _serialize(anchor)
    if facts is None:
        return None
    own = UsageAnchor(facts, _priced(anchor))
    used = anchored_context_tokens(messages, own, charge_stale_thinking=charge_stale_thinking)
    if used is None:
        return None
    return used, ("provider_usage_plus_estimate" if unpriced_delta(messages, own) else "provider_usage")


def _known_window(agent: Any) -> Optional[int]:
    """The window the agent's compressor already resolved from a source (not a default, not the
    ``model.context_length`` pin, which config keeps): what an idle read of this route may draw against
    when it cannot resolve one offline. Never resolves one."""
    from agent.compaction.host_views import agent_base_url, agent_engine, agent_model
    from agent.compaction.protocols import EngineSizing

    compressor = agent_engine(agent)
    window = compressor._resolved_context_length if isinstance(compressor, EngineSizing) else None
    try:
        from agent.context_default_record import was_context_confirmed
    except ImportError:
        # A process started before the update may hold a context_default_record without the confirmation
        # record (v0.23.0..v1.0.0): nothing it resolved was confirmed, so no window is known.
        return None
    if type(window) is not int or window <= 0 or not was_context_confirmed(
            window, agent_model(compressor), agent_base_url(compressor)):
        return None  # a default or catalog guess the route's endpoint never confirmed is not its window
    return None if agent_context_marker(agent) else window


def _measured_route(agent: Any) -> Optional[_Mapping]:
    """The route a provider reading was taken on, or None for a host that does not carry a whole one."""
    from agent.compaction import host_views

    if not (isinstance(agent, host_views.ModelBound) and isinstance(agent, host_views.ProviderBound)
            and isinstance(agent, host_views.BaseUrlBound)):
        return None
    route: _Mapping = {"model": agent.model, "provider": agent.provider, "base_url": agent.base_url}
    if not route["model"] or not all(isinstance(value, str) for value in route.values()):
        return None
    if window := _known_window(agent):
        route["context_length"] = window
    # Named providers and local servers run as a bare ``custom``: keep the name the turn asked for beside it.
    requested = _text(agent.requested_provider) if isinstance(agent, host_views.RequestedProviderBound) else None
    if requested not in (None, "", route["provider"]):
        route["requested_provider"] = requested
    return route


def persist_usage_anchor(agent: Any, anchor: Optional[_Mapping], *, reading: bool = True) -> None:
    """Write (or clear, ``None``) the session row's anchor blob. Best-effort: the row may not exist yet.
    ``reading=False`` (a re-priced anchor, not a new provider reading) leaves the row's route as it was."""
    from agent.agent_init_session import agent_interface
    from agent.compaction import host_views
    from agent.compaction.protocols import ModelConfigPatcher

    session_id = host_views.agent_session_id(agent)
    if session_id is None or host_views.compaction_config_of(agent).persist_disabled:
        return
    store, session_db = agent_interface(agent), host_views.agent_session_db(agent)
    if store is not None:
        patcher = store.sessions.patch_model_config
    elif isinstance(session_db, ModelConfigPatcher):
        patcher = session_db.patch_session_model_config
    else:
        return
    patch = {_vocabulary_key("USAGE_ANCHOR_MODEL_CONFIG_KEY"): _serialize(anchor)}
    # Only beside a new provider reading: a clear (compaction, rewind) or a prompt-only rewrite of an earlier
    # reading (possibly after a fallback switched the route) leaves the row as it was.
    if reading and anchor is not None and not anchor.get("prompt_only") and (route := _measured_route(agent)):
        patch[_vocabulary_key("CONTEXT_ROUTE_MODEL_CONFIG_KEY")] = route
    try:
        patcher(session_id, patch)
    except Exception:
        logger.debug("usage anchor persist failed", exc_info=True)


def set_usage_anchor(agent: Any, anchor: Optional[_Mapping], *, turn_base: bool = False, reading: bool = True) -> None:
    """Install ``anchor`` on the agent and mirror it to the session row. ``None`` clears it, together with
    everything else that would keep a rewritten transcript's text and media in memory."""
    agent._usage_anchor = anchor
    if anchor is None:
        agent._current_response_anchor = agent._media_digests = None
    if turn_base or anchor is None:
        agent._turn_base_usage_anchor = anchor
    persist_usage_anchor(agent, anchor, reading=reading)


def release_discarded_reply(agent: Any, messages: list[_Mapping]) -> None:
    """Retain only this attempt's priced input. A later unmetered reply is part of the delta."""
    from agent.compaction.host_views import current_response_anchor, turn_base_usage_anchor, usage_anchor

    anchor = usage_anchor(agent)
    if not isinstance(anchor, dict) or anchor is not current_response_anchor(agent):
        return
    if anchor.get("base_count") == len(messages) and _anchor_matches(messages, anchor):
        released = UsageAnchor({**anchor, "completion_tokens": 0, "prompt_only": True}, _priced(anchor))
        set_usage_anchor(agent, released, turn_base=turn_base_usage_anchor(agent) is anchor)


def _stored_anchor(store: Any, session_db: Any, session_id: Any) -> Optional[_Mapping]:
    """The session row's persisted anchor; None when absent or unreadable."""
    from agent.compaction.protocols import ModelConfigReader

    if not session_id or (store is None and not isinstance(session_db, ModelConfigReader)):
        return None
    getter = store.sessions.get_model_config_value if store is not None else session_db.get_session_model_config_value
    try:
        return _serialize(getter(session_id, _vocabulary_key("USAGE_ANCHOR_MODEL_CONFIG_KEY"), None))
    except Exception:
        logger.debug("usage anchor load failed", exc_info=True)
        return None


def restore_usage_anchor(agent: Any, conversation_history: Optional[list[_Mapping]]) -> None:
    """On a resumed session, adopt the persisted anchor when ``conversation_history`` still carries
    the priced prefix; otherwise clear the stale blob so it can never suppress compression."""
    from agent.agent_init_session import agent_interface
    from agent.compaction import host_views

    if (not isinstance(conversation_history, list) or host_views.usage_anchor(agent) is not None
            or host_views.compaction_config_of(agent).persist_disabled):
        return
    stored = _stored_anchor(agent_interface(agent), host_views.agent_session_db(agent), host_views.agent_session_id(agent))
    if stored is None:
        return
    anchor = UsageAnchor(stored)
    if _anchor_matches(conversation_history, anchor):
        agent._usage_anchor = anchor
    else:
        persist_usage_anchor(agent, None)


def persisted_anchor_tokens(session_db: Any, session_id: Any, messages: Any, *, persistence: Any = None) -> Optional[int]:
    """Anchored token figure from the session row's persisted anchor, for callers without a live
    agent (gateway hygiene); None when absent, unreadable, or stale against ``messages``."""
    from agent.agent_init_session import writer_interface

    return (anchored_context_tokens(messages, _stored_anchor(writer_interface(persistence, session_db), session_db, session_id))
            if isinstance(messages, list) else None)


# ---------------------------------------------------------------------------
# Context pin: ``model.context_length`` wins over provider metadata, and is labelled
# ---------------------------------------------------------------------------
#
# The label marks a window that is the user's pin, or one the resolver only defaulted to (``fallback``), so
# neither is read as a detected limit. The numeric value used never changes.

_warned_pins: set = _prior("_warned_pins", set, "agent.compaction.context_pin", "agent.context_pin").get(
    "_warned_pins", set())
_MARKER_SUFFIX = {"pinned": " (pinned)", "fallback": " (fallback)", "": ""}


def is_context_pinned(context_length, config_context_length) -> bool:
    """True when the displayed ``context_length`` is the ``model.context_length`` pin."""
    return (isinstance(config_context_length, int) and not isinstance(config_context_length, bool)
            and config_context_length > 0 and context_length == config_context_length)


def context_pin_suffix(context_length, config_context_length) -> str:
    """`` (pinned)`` when the shown value comes from ``model.context_length``, else ``""``."""
    return _MARKER_SUFFIX["pinned" if is_context_pinned(context_length, config_context_length) else ""]


def is_fallback_context_length(context_length, *, model: str, provider: str = "", base_url: str = "") -> bool:
    """True when ``context_length`` is a default the resolver fell back to for ``model`` on this route (Bedrock's
    static 128K, or the generic 256K), not a known or detected limit. The resolver records that itself
    (agent.context_default_record); ``provider`` is accepted for call-site symmetry. Fail-open: False on any error."""
    if type(context_length) is not int or context_length <= 0 or not isinstance(model, str) or not model:
        return False
    try:
        from agent.context_default_record import was_context_defaulted
        return was_context_defaulted(context_length, model, base_url)
    except Exception:
        logger.debug("context fallback check failed for %s", model, exc_info=True)
        return False


def context_window_marker(context_length, config_context_length, *, model: str, provider: str = "",
                          base_url: str = "") -> str:
    """``"pinned"`` (the ``model.context_length`` pin), ``"fallback"`` (a default, not a known limit) or ``""``."""
    if is_context_pinned(context_length, config_context_length):
        return "pinned"
    return "fallback" if is_fallback_context_length(context_length, model=model, base_url=base_url) else ""


def context_window_suffix(context_length, config_context_length, **route) -> str:
    """`` (pinned)`` / `` (fallback)`` / ``""`` for a rendered window; ``route`` is model, provider, base_url."""
    return _MARKER_SUFFIX[context_window_marker(context_length, config_context_length, **route)]


def _live_window(agent) -> Optional[int]:
    """The live compressor window; reading an engine's resolves it. A stand-in (the remote viewer) publishes
    it on its snapshot, the same source its meter reads."""
    from agent.compaction.host_views import agent_engine
    from agent.context_engine.contract import ContextEngine

    compressor = agent_engine(agent)
    if isinstance(compressor, ContextEngine):
        return compressor.context_length
    from agent.compaction.ui.display import context_snapshot

    snapshot = context_snapshot(agent)
    return snapshot.context_window if snapshot is not None else None


def _own_marker(compressor, window) -> Optional[str]:
    """What the compressor itself recorded about *window* when it resolved it; None without a record for the
    route it is on now."""
    from agent.compaction import host_views

    own = host_views.context_default(compressor)  # (model, base_url, defaulted window | None)
    route = (compressor.model if isinstance(compressor, host_views.ModelBound) else None,
             compressor.base_url if isinstance(compressor, host_views.BaseUrlBound) else None)
    if not isinstance(own, tuple) or len(own) != 3 or own[:2] != route:
        return None
    return "fallback" if type(own[2]) is int and own[2] == window else ""


def agent_context_marker(agent) -> str:
    """:func:`context_window_marker` for an agent's live compressor window."""
    from agent.compaction import host_views

    compressor = host_views.agent_engine(agent)
    pin = (compressor._config_context_length if isinstance(compressor, host_views.ContextPinBound)
           else host_views.compaction_config_of(agent).config_context_length)
    window = _live_window(agent)  # first: the lookup is what records the compressor's own marker
    own = _own_marker(compressor, window)
    if own is not None and not is_context_pinned(window, pin):
        return own
    # The compressor's route is what resolved the window; the agent's is the fallback for doubles without one.
    return context_window_marker(
        window, pin, model=host_views.agent_model(compressor) or host_views.agent_model(agent),
        base_url=host_views.agent_base_url(compressor) or host_views.agent_base_url(agent))


def agent_context_suffix(agent) -> str:
    """`` (pinned)`` / `` (fallback)`` / ``""`` for an agent's live compressor window."""
    return _MARKER_SUFFIX[agent_context_marker(agent)]


def advertised_context_length(model: str, base_url: str = "") -> Optional[int]:
    """Provider-advertised window from LOCAL sources only (persistent cache learned on this
    endpoint, models.dev disk cache, hardcoded catalog). Never a network probe: users pin
    precisely when the endpoint cannot report its window, so the check must not add startup
    latency or a failing request."""
    from agent.model_metadata import (
        DEFAULT_CONTEXT_LENGTHS, _load_model_metadata_disk_cache, _longest_key_match,
        _strip_provider_prefix, get_cached_context_length,
    )
    model = _strip_provider_prefix(str(model or ""))
    if not model:
        return None
    if base_url and (cached := get_cached_context_length(model, base_url)):
        return int(cached)
    entry = _load_model_metadata_disk_cache().get(model)
    ctx = entry.get("context_length") if isinstance(entry, dict) else None
    if isinstance(ctx, int) and ctx > 0:
        return ctx
    hit = _longest_key_match(DEFAULT_CONTEXT_LENGTHS, model.lower())
    return hit[1] if hit else None


def warn_once_on_pin_disagreement(model: str, base_url: str, config_context_length) -> bool:
    """Log ONE warning per (model, pin) when ``model.context_length`` disagrees with the
    advertised window. Returns True when the warning fired (the pin still wins)."""
    if not is_context_pinned(config_context_length, config_context_length):
        return False
    advertised, key = advertised_context_length(model, base_url), (str(model), int(config_context_length))
    if not advertised or advertised == config_context_length or key in _warned_pins:
        return False
    _warned_pins.add(key)
    logger.warning(
        "model.context_length pins %s at %s tokens but the provider advertises %s; the pin wins. "
        "Remove model.context_length from config.yaml to use the advertised window.",
        model, f"{config_context_length:,}", f"{advertised:,}",
    )
    return True


def configured_context_length_for_runtime(agent, config: dict) -> Optional[int]:
    """The configured context ceiling for ``agent``'s runtime (model, provider, base_url), or ``None``: the
    durable ``model.context_length`` pin when it describes this runtime, else the route-matching
    custom-provider override. Construction, every live switch and config editors read it here (#116467)."""
    from agent.agent_init import config_context_length_for_runtime
    from hermes_cli.config import get_compatible_custom_providers, get_custom_provider_context_length
    intent = config_context_length_for_runtime(agent, config)
    if intent is not None:
        return intent
    return get_custom_provider_context_length(
        model=agent.model, base_url=agent.base_url, custom_providers=get_compatible_custom_providers(config)
    )


# ---------------------------------------------------------------------------
# Per-image token cost learned from the provider's own usage
# ---------------------------------------------------------------------------
#
# A flat per-image constant is wrong in both directions: a 1920x1080 screenshot costs ~1,100 tokens
# on one provider and 4,000+ on a local mmproj model. The provider prices every image exactly on the
# request that carries it: with a fresh usage anchor, the residual between the next real
# ``prompt_tokens`` and ``anchor + text-only delta`` is the price of the images that delta introduced (#70328).
#
# The learned value is kept per ``model@host`` in ``~/.hermes/cache/image_token_costs.json`` so a new
# session starts calibrated, and bound per turn through a ContextVar.

DEFAULT_IMAGE_TOKEN_COST = 1500
# Observations outside this band are text-estimate noise, not an image price.
_MIN_PLAUSIBLE, _MAX_PLAUSIBLE = 64, 32_768
_EMA_ALPHA = 0.5

# All four come from the one old module that owns the ContextVar, so a turn bound through either copy is
# priced the same through the other.
_prior_itc = _prior("_image_cost_var", ContextVar, "agent.compaction.image_token_cost", "agent.image_token_cost")
_image_cost_var: ContextVar[Optional[int]] = (
    _prior_itc.get("_image_cost_var") or ContextVar("hermes_image_token_cost", default=None))
_LEARNED: dict[str, int] = _prior_itc.get("_LEARNED", {})
_LOADED: bool = _prior_itc.get("_LOADED", False)
# Routed profiles (multiplexed gateway) keep their own table, loaded from THEIR cache file: the
# module slot above is the launch profile's and would otherwise be persisted into every home.
_LEARNED_BY_HOME: dict[str, dict[str, int]] = _prior_itc.get("_LEARNED_BY_HOME", {})


def _cache_path():
    from agent.model_metadata import _cache_file

    return _cache_file("image_token_costs.json")


def _key(model: Any, base_url: Any) -> str:
    from utils import base_url_hostname

    return f"{model or ''}@{base_url_hostname(base_url or '') or ''}"


def _read_cache() -> dict[str, int]:
    from agent.model_metadata import _load_json_dict

    return {k: v for k, v in _load_json_dict(_cache_path()).items()
            if isinstance(v, int) and _MIN_PLAUSIBLE <= v <= _MAX_PLAUSIBLE}


def _table() -> dict[str, int]:
    """The active profile's learned table, loaded lazily from its cache file."""
    global _LOADED
    from hermes_constants import get_hermes_home_override, hermes_home_key

    if get_hermes_home_override() is None:
        if not _LOADED:
            _LOADED = True
            _LEARNED.update(_read_cache())
        return _LEARNED
    home_key = hermes_home_key()
    if home_key not in _LEARNED_BY_HOME:
        _LEARNED_BY_HOME[home_key] = _read_cache()
    return _LEARNED_BY_HOME[home_key]


def learned_image_token_cost(model: Any, base_url: Any) -> int:
    """Learned per-image cost for ``model@host``, else the flat default."""
    return _table().get(_key(model, base_url), DEFAULT_IMAGE_TOKEN_COST)


def current_image_token_cost() -> int:
    """Per-image cost bound for the running turn (see :func:`image_cost_context`), else the default."""
    bound = _image_cost_var.get()
    return bound if bound is not None else DEFAULT_IMAGE_TOKEN_COST


@contextlib.contextmanager
def image_cost_context(cost: Optional[int]):
    token = _image_cost_var.set(cost)
    try:
        yield
    finally:
        _image_cost_var.reset(token)


def bind_image_token_cost(agent: Any) -> None:
    """Bind the agent's learned per-image cost to the current context for the rest of the turn."""
    from agent.compaction.host_views import agent_base_url, agent_model

    _image_cost_var.set(learned_image_token_cost(agent_model(agent), agent_base_url(agent)))


def count_images(messages: list[_Mapping]) -> int:
    from agent.model_metadata import _count_image_tokens

    return sum(_count_image_tokens(m, 1) for m in messages if isinstance(m, dict))


def _observed_image_cost(anchor: Any, messages: Any, prompt_tokens: Any) -> Optional[tuple[int, int]]:
    """``(images, tokens each)`` the provider charged for the images appended since *anchor*, or None when
    this response teaches nothing (no matching anchor, no new images, implausible residual)."""
    try:
        real = int(prompt_tokens or 0)
    except (TypeError, ValueError):
        return None
    if real <= 0 or not isinstance(anchor, dict) or not isinstance(messages, list):
        return None
    n_images = count_images(unpriced_delta(messages, anchor))
    if n_images <= 0:
        return None
    with image_cost_context(0):
        text_only = anchored_context_tokens(messages, anchor)
    if text_only is None:
        return None
    per_image = (real - text_only) // n_images
    return (n_images, per_image) if _MIN_PLAUSIBLE <= per_image <= _MAX_PLAUSIBLE else None


def calibrate_from_usage(agent: Any, messages: list[_Mapping], prompt_tokens: Any) -> Optional[int]:
    """Learn the per-image cost from the response that just priced ``messages``, given the PREVIOUS anchor
    (the real count of the prior request). Returns the new learned cost, or None."""
    from agent.compaction.host_views import agent_base_url, agent_model, usage_anchor

    observed = _observed_image_cost(usage_anchor(agent), messages, prompt_tokens)
    if observed is None:
        return None
    n_images, per_image = observed
    key, table = _key(agent_model(agent), agent_base_url(agent)), _table()
    prior = table.get(key, per_image)
    learned = table[key] = int(prior + _EMA_ALPHA * (per_image - prior))
    _image_cost_var.set(learned)
    try:
        from utils import atomic_json_write

        atomic_json_write(_cache_path(), dict(table), indent=0, separators=(",", ":"))
    except Exception:
        logger.debug("image token cost persist failed", exc_info=True)
    logger.info(
        "Image token cost calibrated from provider usage: %s images priced %s tokens each (learned %s for %s)",
        n_images, f"{per_image:,}", f"{learned:,}", key,
    )
    return learned


# Releases v0.23.2..v1.0.0 import these keys from agent.usage_anchor, which defined them itself. Resolved on
# first use so a normal import of this module does not load the persistence vocabulary. A process started on
# one of those releases may hold a vocabulary module without them, so each falls back to its persisted value.
_VOCABULARY_KEYS = {"USAGE_ANCHOR_MODEL_CONFIG_KEY": "_usage_anchor", "CONTEXT_ROUTE_MODEL_CONFIG_KEY": "_context_route"}


def _vocabulary_key(name: str) -> str:
    from persistence.workers import vocabulary

    return vars(vocabulary).get(name, _VOCABULARY_KEYS[name])


def __getattr__(name: str) -> Any:
    if name in _VOCABULARY_KEYS:
        return _vocabulary_key(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
