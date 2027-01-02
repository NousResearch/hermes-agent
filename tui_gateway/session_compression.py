"""Live compression: config hot-reload onto a running agent, pending model switch apply, /compress
(CompressionLockHeld when a turn holds the lock), session-key sync after compress. Bodies are rebound
onto server.py's globals (method_ctx.bind_module) and reference them bare."""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any

from .method_ctx import bind_module

if TYPE_CHECKING:
    from agent.compaction.context_compressor import ContextCompressor

# Self-contained: a direct (non-rebound) call must not need a name server.py injects (#115572).
_log = logging.getLogger(__name__)

# Supplied by server.py when bind_module installs these functions.
_adopt_continuation_key: Any


def _provider_context_length_signature(cfg: dict) -> tuple:
    """Stable snapshot of every custom provider's ``context_length`` (per-model and entry-level), so a
    provider-only edit that changes the resolved pin triggers the live sync. The sync consumes the pin
    (``get_custom_provider_context_length``), so the signature must move when the providers move; secrets
    (api_key) are deliberately excluded — only the window-relevant keys."""
    from hermes_cli.config import get_compatible_custom_providers

    out = []
    for entry in get_compatible_custom_providers(cfg):
        models = entry.get("models")
        per_model = ()
        if isinstance(models, dict):
            per_model = tuple(sorted(
                (str(m), (c.get("context_length") if isinstance(c, dict) else None)) for m, c in models.items()
            ))
        out.append((str(entry.get("name", "")), str(entry.get("base_url", "")), entry.get("context_length"), per_model))
    return tuple(sorted(out, key=lambda x: (x[0], x[1])))


def _tui_compression_config_signature(cfg: dict | None) -> tuple:
    """Stable snapshot of compression/context keys that must apply next turn: the messaging-gateway
    cache-busting extract plus ``idle_compact_after_seconds``/``tail_mode`` (live-TUI-only keys) and the
    custom providers' context lengths (the live sync re-derives the pin from them, #103410)."""
    from gateway.run import GatewayRunner
    keys = GatewayRunner._extract_cache_busting_config(cfg)
    picked = {k: v for k, v in keys.items() if k.startswith("compression.") or k == "model.context_length"}
    compression = cfg.get("compression") if isinstance(cfg, dict) and isinstance(cfg.get("compression"), dict) else {}
    picked.update({f"compression.{k}": compression.get(k) for k in ("idle_compact_after_seconds", "tail_mode")})
    if isinstance(cfg, dict):
        picked["custom_providers.context_lengths"] = _provider_context_length_signature(cfg)
    return tuple(sorted(picked.items()))


def _strict_config_int(raw: Any) -> int | None:
    """``agent_init._parse_config_int`` without a default: ``None`` for a value construction would refuse
    (a bool, a fractional float, a non-number), so the caller leaves that knob to ``apply_config``'s own
    construction default."""
    from agent.agent_init import _parse_config_int

    refused = -(2**63)
    value = _parse_config_int(raw, refused)
    return None if value == refused else value


def _default_threshold_tokens_cap():
    """The cap a fresh agent build installs when the key is absent: DEFAULT_CONFIG's
    ``compression.threshold_tokens``. agent_init reads the MERGED config, so "no key in
    config.yaml" installs that default at construction; key removal here must restore the
    same value, or a live session would diverge from a rebuilt one after the first turn
    (#117093). An explicit ``threshold_tokens: null`` stays ratio-only — the key is present,
    so ``.get`` returns it untouched."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    return (DEFAULT_CONFIG.get("compression") or {}).get("threshold_tokens")


def _derived_default_threshold_percent(agent: Any, compression: dict) -> float:
    """Default compaction threshold when ``compression.threshold`` is unset. Mirrors agent_init, which reads the
    merged config: DEFAULT_CONFIG's ``compression.threshold``, then per-model resolution (Codex autoraise etc.)
    via the SAME ``_resolve_compression_threshold`` — removing the key restores the model-derived value."""
    from agent.compaction.host_views import agent_model, agent_provider
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    try:
        pct = float((DEFAULT_CONFIG.get("compression") or {}).get("threshold", 0.50))
    except (TypeError, ValueError):
        pct = 0.50
    try:
        from agent.agent_init import _resolve_compression_threshold
        from agent.auxiliary_client import _compression_threshold_for_model, _is_codex_gpt54_or_gpt55, _is_codex_spark
        model, provider = agent_model(agent), agent_provider(agent)
        autoraise_enabled = str(compression.get("codex_gpt55_autoraise", True)).lower() in {"true", "1", "yes"}
        pct, _notice = _resolve_compression_threshold(
            pct, _compression_threshold_for_model(model, provider, allow_codex_gpt55_autoraise=autoraise_enabled),
            model=model, is_codex_autoraise=_is_codex_gpt54_or_gpt55(model, provider) or _is_codex_spark(model, provider),
        )
    except Exception:
        pass
    return pct


# (config key == apply_config keyword, floor this path applies; None: apply_config normalises it)
_COMPRESSION_INT_KEYS: tuple[tuple[str, int | None], ...] = (
    ("proactive_prune_tokens", 0),
    ("proactive_prune_min_result_chars", None),
    ("proactive_prune_min_reclaim_tokens", None),
    ("protect_last_n", 0),
    ("min_tail_user_messages", 1),
)


def _runtime_context_length_pin(agent: Any, cfg: dict) -> int | None:
    """The ``model.context_length`` pin for *agent*'s CURRENT runtime (``None`` = absent, invalid or scoped
    out), after updating a fallback session's saved primary against its own identity.

    Same scoping rule as construction and the switch path: the pin describes the configured default route,
    so a session that /model-switched elsewhere must not have it re-applied on a config save. This settings
    revision is consumed once, even if a backup is still serving: the saved primary is updated without
    giving its pin to the backup.

    Falls back to a provider-specific pin exactly like construction (``agent_init`` #103410): a
    ``custom_providers`` ``context_length`` for the current route still pins the ceiling when
    ``model.context_length`` is absent. A throwing resolver keeps the last known-good pin and sets
    ``_compression_pin_sync_failed`` so the apply retries next turn instead of latching."""
    from agent.agent_init import config_context_length_for_runtime
    primary = getattr(agent, "_primary_runtime", None)
    if getattr(agent, "_fallback_activated", False) and isinstance(primary, dict) and primary.get("model"):
        from agent.voice_turn_route import _SessionRuntimeView
        view = _SessionRuntimeView(agent, {"snapshot": primary})
        pin = config_context_length_for_runtime(view, cfg)
        if pin != primary.get("config_context_length"):
            primary["config_context_length"] = pin
            primary["compressor_context_length"] = pin  # None: infer on restore, not while on backup.
    from agent.compaction.context_accounting import configured_context_length_for_runtime
    try:
        pin = configured_context_length_for_runtime(agent, cfg)
    except Exception:  # health: allow BLE001 -- a throwing provider resolver must not abort the live apply; the traceback is logged so the retry stays diagnosable
        agent._compression_pin_sync_failed = True
        _log.warning(
            "Could not re-read custom_providers context_length for %r; keeping the existing pin",
            getattr(agent, "model", None), exc_info=True,
        )
        return getattr(agent, "_config_context_length", None)
    return pin


def _sync_live_context_length_pin(agent: Any, cfg: dict, compressor: ContextCompressor) -> None:
    """Adopt a ``model.context_length`` edit on the agent and the built-in *compressor*'s cached window."""
    from agent.agent_init import set_config_context_length
    new_ctx = _runtime_context_length_pin(agent, cfg)
    if new_ctx is not None:
        # Both cached copies: the compressor's (its own re-resolution) and the agent's
        # (switch/fallback + every display surface). Writing one left the other stale, so the
        # session showed a pinned ceiling while compressing against a different window (#116467).
        set_config_context_length(agent, new_ctx)
        with contextlib.suppress(Exception):
            compressor.context_length = new_ctx
    elif compressor._config_context_length is not None:
        # model.context_length removed: drop the override and force re-inference from model metadata on
        # next access (construction's deferred resolution); re-applies the small-context floor too.
        set_config_context_length(agent, None)
        compressor._resolved_context_length = None


def _live_model_thresholds(compression: dict) -> dict[str, float]:
    """``compression.model_thresholds`` as construction reads it: an absent or invalid shape is empty, so a
    removed override stops steering."""
    raw = compression.get("model_thresholds")
    return {
        str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    } if isinstance(raw, dict) else {}


def _sync_plugin_engine_live_config(agent: Any, cfg: dict, engine: Any, thresholds: dict[str, float]) -> None:
    """Apply a live config edit to a plugin context engine through the contract alone.

    Construction (``agent_init._build_context_engine``) gives a plugin engine exactly two things from
    config: ``compression.model_thresholds`` and the window resolved with the ``model.context_length`` pin,
    both through ``update_model``. The live path gives the same two and nothing else: no compressor-only
    knob and no private attribute is written (#103410). Only when one of them changed is ``update_model``
    called, so a compression-only edit leaves the engine alone. The pin is the current runtime's
    (``_runtime_context_length_pin``), so a session serving from a fallback never receives the primary's.
    """
    from agent.compaction.route_plan import engine_policy
    from agent.model_metadata import get_model_context_length
    from hermes_cli.config import get_compatible_custom_providers

    new_ctx = _runtime_context_length_pin(agent, cfg)
    from agent.compaction.host_views import compaction_config_of

    pin_changed = new_ctx != compaction_config_of(agent).config_context_length
    current = getattr(engine, "model_thresholds", None)
    thresholds_changed = thresholds != (current if isinstance(current, dict) else {})
    hook_pending = getattr(agent, "_compression_hook_sync_failed", False)
    if pin_changed or thresholds_changed or hook_pending:
        if thresholds_changed:  # before update_model, which resolves the per-model threshold from it
            engine.model_thresholds = thresholds
        base_url, api_key = getattr(agent, "base_url", "") or "", getattr(agent, "api_key", "")
        api_key = api_key if isinstance(api_key, str) else ""
        window = get_model_context_length(
            agent.model, base_url=base_url, api_key=api_key, config_context_length=new_ctx,
            provider=agent.provider, custom_providers=get_compatible_custom_providers(cfg),
        ) if pin_changed else engine_policy(engine).context_length
        if window > 0:  # an engine that reports no window yet keeps the one it will resolve itself
            try:
                engine.update_model(
                    model=agent.model, context_length=window, base_url=base_url, api_key=api_key,
                    provider=agent.provider, api_mode=getattr(agent, "api_mode", "") or "",
                )
            except Exception:
                # ``model_thresholds`` was already written before the hook; leave the flag so the next
                # turn re-calls ``update_model`` even though the values now match — a success-only latch
                # would see matching thresholds and skip the hook forever.
                agent._compression_hook_sync_failed = True
                raise
            # Consumed on the first successful forced re-call: the recovery turn can latch.
            agent._compression_hook_sync_failed = False
    # The agent's copy only: the engine resolved its window above and keeps no Hermes pin.
    agent._config_context_length = new_ctx


def _apply_live_compression_config(agent: Any, cfg: dict | None) -> None:
    """Update a live session's compressor in place from config.yaml. Every adopted key has UNSET semantics:
    a removed key restores the normalized default (or model-derived value) through the construction
    path's own derivation — acting only on PRESENT keys would leave stale values active forever.

    Every adopted key has UNSET semantics (#94724 review finding on the merged #95980): removing a key from
    config.yaml restores the normalized default — or the model-derived value — on the next turn, through the
    same derivation the construction path uses (``ContextCompressor.apply_config``, whose keyword defaults are
    the constructor's, the Codex threshold autoraise via ``_resolve_compression_threshold``, context-length
    re-inference via the deferred ``get_model_context_length`` resolution).
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    section = cfg.get("compression")
    compression = section if isinstance(section, dict) else {}
    from agent.compaction.modes.native import apply_live_compaction_settings
    apply_live_compaction_settings(agent, compression)
    # Absence restores the agent_init/config default (0 = disabled).
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        agent.compression_idle_compact_after_seconds = max(0, int(compression.get("idle_compact_after_seconds", 0) or 0))
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.host_views import agent_engine
    from agent.compaction.protocols import EngineSizing

    cc = agent_engine(agent)
    if cc is None:
        return
    thresholds = _live_model_thresholds(compression)
    if not isinstance(cc, ContextCompressor):
        # A plugin context engine implements none of the built-in compressor's internals (#103410).
        _sync_plugin_engine_live_config(agent, cfg, cc, thresholds)
        return
    if not isinstance(cc, EngineSizing):
        # Rolling update: a compressor built from a module copy older than ``apply_config`` gets no partial,
        # hand-written knob update; the next agent build applies the edit.
        _log.info("Live compression config skipped: the running compressor predates apply_config")
        return
    cc.apply_config(**_live_compressor_knobs(agent, compression, thresholds))
    _sync_live_context_length_pin(agent, cfg, cc)


def _live_compressor_knobs(agent: Any, compression: dict, thresholds: dict[str, float]) -> dict[str, Any]:
    """``ContextCompressor.apply_config`` keywords for a live config edit. A key absent from config (or
    refused by construction's parser) is omitted, so ``apply_config`` restores its construction default; the
    threshold is always passed, since its default is model-derived (``_derived_default_threshold_percent``)."""
    knobs: dict[str, Any] = {
        "model_thresholds": thresholds,
        "threshold_tokens_cap": compression.get("threshold_tokens", _default_threshold_tokens_cap()),
    }
    pct: float | None = None
    if "threshold" in compression:
        with contextlib.suppress(TypeError, ValueError):
            pct = float(compression["threshold"])
    knobs["threshold_percent"] = _derived_default_threshold_percent(agent, compression) if pct is None else pct
    if compression.get("tail_mode"):
        knobs["tail_mode"] = str(compression["tail_mode"]).strip().lower()  # unknown values land on "lean"
    for key, min_value in _COMPRESSION_INT_KEYS:
        raw = compression.get(key)
        if raw is None:
            continue
        # agent_init's parser for the prune knobs: a bool is never a count (YAML `true` is not a 1-token trigger).
        value = _strict_config_int(raw) if key.startswith("proactive_prune_") else None
        if not key.startswith("proactive_prune_"):
            with contextlib.suppress(TypeError, ValueError, OverflowError):
                value = int(raw)
        if value is not None:
            # apply_config normalises the other prune knobs (a configured 0 keeps the 8000-char default).
            knobs[key] = value if min_value is None else max(min_value, value)
    if compression.get("target_ratio") is not None:
        with contextlib.suppress(TypeError, ValueError):
            knobs["summary_target_ratio"] = float(compression["target_ratio"])
    return knobs


def _sync_agent_compression_with_config(sid: str, session: dict) -> None:
    """Adopt compression.* / model.context_length edits at turn start (messaging gateways rebuild the
    agent on these keys; Desktop/TUI keeps the live compressor, so it must be updated in place).

    Desktop/TUI only synced the model; the live compressor kept the threshold captured at agent creation
    (#95151).
    """
    agent = session.get("agent")
    if agent is None:
        return
    cfg = _load_cfg() or {}
    signature = _tui_compression_config_signature(cfg)
    seen = session.get("config_compression_seen")
    if signature == seen:
        return
    try:
        _apply_live_compression_config(agent, cfg)
    except Exception as e:
        logger.warning("Could not apply live compression config for %s: %s", sid, e, exc_info=True)
    else:
        # Latch only on success: a failed apply must retry next turn. A resolver or hook throw keeps
        # the pin but still leaves this apply incomplete, so it must not latch either.
        if getattr(agent, "_compression_pin_sync_failed", False) or getattr(agent, "_compression_hook_sync_failed", False):
            agent._compression_pin_sync_failed = False
            agent._compression_hook_sync_failed = False
        else:
            session["config_compression_seen"] = signature


def _apply_pending_model_switch(sid: str, session: dict) -> None:
    """Apply a model switch queued (``session["pending_model_switch"]``) while a turn was running. Runs on
    the TURN thread at turn start — nothing in flight — so the in-place swap (client rebuild) is safe. A
    failed switch keeps the current model and does not block the turn, except one to the local model: the
    message was typed for it, so the turn stops (``LocalRuntimeUnavailableError``) instead of going to the
    previous model, whether the switch failed or still needs a confirmation, and the pick stays queued.

    A dropped pick is a warning notice, not an ``error``: clients paint ``error`` as a failed turn
    (Desktop's red retry card under the user's message) while this turn runs normally on the old model.
    The session.info re-sync moves the pill off the pick the session never adopted."""
    pending = session.pop("pending_model_switch", None)
    if not pending or session.get("agent") is None:
        return
    model = pending.get("display_model") or pending["raw"]
    from hermes_cli.runtime_provider_custom import LocalPickPendingError, LocalRuntimeUnavailableError
    local = _moves_to_local(session, pending["raw"])  # ty: ignore[unresolved-reference]  # server globals
    reason = ""
    try:
        result = _apply_model_switch(sid, session, pending["raw"], confirm_expensive_model=bool(pending.get("confirm_expensive_model")),
                                     queued=pending)
        # Honour the expensive-model confirm: drop the switch rather than spend on a model the user
        # never confirmed.
        if not result.get("confirm_required"):
            return
        detail = result.get("confirm_message") or result.get("warning") or ""
        logger.warning("Queued model switch to %s dropped for session %s: %s", model, sid, detail.split("\n", 1)[0])
        current = getattr(session["agent"], "model", "") or "the current model"
        # One line: the TUI status bar truncates and the Desktop toast collapses newlines. The full
        # guard text comes back in the confirm prompt when the user picks it again.
        text = f"Stayed on {current}: switching to {model} needs confirmation. Pick it again to confirm."
        reason = detail.split("\n", 1)[0]
    except LocalRuntimeUnavailableError:
        session.setdefault("pending_model_switch", pending)
        raise
    except Exception as e:
        reason = str(e)
        logger.warning("Queued model switch to %s failed for session %s: %s", model, sid, e)
        text = f"Could not switch model: {e}"
    if local:
        session.setdefault("pending_model_switch", pending)
        raise LocalPickPendingError(reason)
    _emit("notification.show", sid, {
        "text": text.rstrip(), "level": "warn", "kind": "ttl", "ttl_ms": 12000,
        "key": "model_switch.dropped", "id": "model_switch.dropped"})
    _emit_session_info(sid, session)


class CompressionLockHeld(Exception):
    """Raised by _compress_session_history when a concurrent compression_locks row skipped compression."""

    def __init__(self, holder: str | None = None):
        self.holder = holder
        super().__init__(f"Compression lock held: {holder or 'unknown'}")


class CompressionBusy(Exception):
    """Raised by _manual_compress_turn when a turn already holds the session; callers map it to their busy reply."""


@contextlib.contextmanager
def _manual_compress_turn(sid: str, session: dict):
    """Hold the session busy (``running``) for a whole manual compaction: snapshot, LLM summary, commit
    and session-key re-anchor. A prompt.submit arriving meanwhile takes the busy path (demoted to queue
    by ``_session_compression_in_flight``) instead of snapshotting a history version the compaction is
    about to bump, which dropped the turn's reply (#133504). The queued prompt drains on release."""
    with session["history_lock"]:
        if session.get("running"):
            raise CompressionBusy(busy_message("compress", bool(session.get("_manual_compress_active"))))
        if session.get("_closing") or session.get("_finalized"):
            # A queued job (cache-expiry) holding the dict of a chat closed meanwhile (``_pop_session_by_id``
            # sets ``_closing`` as it unregisters it): never summarize or rewrite it.
            raise CompressionBusy("session closed")
        _require_transcript_owner(session)  # the commit archives and rewrites the chat's transcript
        session["running"] = session["_manual_compress_active"] = True
        session.pop("_turn_claim", None)
    try:
        yield
    finally:
        with session["history_lock"]:
            session.pop("_manual_compress_active", None)
            session["running"] = False
        # The compaction emitted session.info with running=true; close that edge or Desktop latches busy.
        _emit_session_info_for_session(sid, session)
        _drain_queued_prompt("__compress__", sid, session)


def _compress_session_history(
    session: dict, focus_topic: str | None = None, approx_tokens: int | None = None,
    before_messages: list | None = None, history_version: int | None = None, trigger: str | None = None,
) -> tuple[int, dict]:
    """Single choke point for all manual-compress routes. ``focus_topic`` is the RAW argument string after
    ``/compress``; the shared core (``agent.compaction.modes.manual``) parses boundary forms
    (``here [N]``, ``up to here``, ``--keep N``) so a partial compress triggers on EVERY route instead of a
    FULL compress focused on the literal text. ``--preview`` returns without touching history."""
    from dataclasses import replace

    from agent.compaction.conversation_compression import finalize_context_engine_compression_notification
    from agent.compaction.modes.manual import (
        AGGRESSIVE_UNSUPPORTED, MIN_MESSAGES, compress_now, parse_compress_args)
    from agent.compaction.ui.display import CompressionOutcome
    agent = session["agent"]
    agent._last_compression_outcome = None  # callers report from it, also when no attempt runs below
    # Snapshot under the lock so the LLM-bound compression call does NOT hold history_lock for the
    # request — otherwise prompt.submit etc. block on the dispatcher loop while compaction runs.
    if before_messages is None or history_version is None:
        with session["history_lock"]:
            before_messages, history_version = list(session.get("history", [])), int(session.get("history_version", 0))
    if len(before_messages) < MIN_MESSAGES:
        return 0, _get_usage(agent)
    request = parse_compress_args(focus_topic or "")
    if request.aggressive:
        raise ValueError(AGGRESSIVE_UNSUPPORTED)
    # RPC thread: bind the session cwd, or the boundary prompt rebuild resolves the backend's cwd and
    # persists a prompt every other process then rejects as stale runtime (fresh build, no tools pin).
    tokens = _set_session_context(session.get("session_key") or "", cwd=_session_cwd(session))
    def snapshot_is_current():
        with session["history_lock"]:
            return int(session.get("history_version", 0)) == history_version

    try:
        result = compress_now(agent, before_messages, request, task_id=session.get("session_key") or "default",
                              snapshot_is_current=snapshot_is_current, trigger=trigger)
    finally:
        _clear_session_context(tokens)
    if result.status == "preview":
        return 0, _get_usage(agent)
    # Lock-skipped: raise so callers surface a clear message instead of "No changes from compression".
    if result.status == "lock_skipped":
        raise CompressionLockHeld(result.lock_holder)
    if result.status != "compressed":
        return 0, _get_usage(agent)
    with session["history_lock"]:
        if int(session.get("history_version", 0)) != history_version:
            # External mutation during compaction — drop the result so we don't clobber concurrent edits. The
            # session keeps its own history either way; a save the store already committed is still reported.
            saved = agent._last_compression_outcome
            if isinstance(saved, CompressionOutcome) and saved.status == "committed":
                agent._last_compression_outcome = replace(saved, saved_not_adopted=True)
            elif not isinstance(saved, CompressionOutcome) or saved.status != "commit_failed":
                agent._last_compression_outcome = CompressionOutcome("unchanged")
            finalize_context_engine_compression_notification(agent, committed=False)
            return 0, _get_usage(agent)
        session["history"] = result.after_messages
        session["history_version"] = history_version + 1
    return result.removed, _get_usage(agent)


def _sync_session_key_after_compress(
    sid: str, session: dict, *, clear_pending_title: bool = True, restart_slash_worker: bool = True
) -> None:
    """Re-anchor the gateway-side ``session_key`` when _compress_context rotates ``agent.session_id``;
    otherwise approval routing, slash worker, DB lookups and yolo state keep targeting the ended parent.
    ``clear_pending_title``: True for manual /compress (title belongs to the old session), False for
    post-turn auto-compression. ``restart_slash_worker``: False only when the caller manages the worker."""
    agent = session.get("agent")
    new_session_id = getattr(agent, "session_id", None) or ""
    old_key = session.get("session_key", "") or ""
    if not new_session_id or new_session_id == old_key:
        return
    if not _transfer_active_session_slot(sid, session, new_session_id=new_session_id):
        logger.warning(
            "Compression session lease did not re-anchor: sid=%s old_session_id=%s new_session_id=%s",
            sid, old_key, new_session_id,
        )
    # Even if the approval module fails to import, anchor session_key on the continuation id.
    _adopt_continuation_key(session, new_session_id)
    with contextlib.suppress(Exception):
        from approval import gate as approval
        with contextlib.suppress(Exception):
            approval.unregister_gateway_notify(old_key)
        from approval.yolo import transfer_session_yolo
        transfer_session_yolo(old_key, new_session_id)
        with contextlib.suppress(Exception):
            approval.register_gateway_notify(new_session_id, lambda data: _emit_approval_request(sid, data))
    # Invalidate any in-flight ``_drain_queued_prompt`` claim taken under the pre-rotation key: a raced
    # drain must not dispatch on the continuation (its envelope is restored to the queue).
    session["_queued_prompt_generation"] = int(session.get("_queued_prompt_generation", 0)) + 1
    if clear_pending_title:
        session["pending_title"] = None
    if restart_slash_worker:
        with contextlib.suppress(Exception):
            _restart_slash_worker(sid, session)


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
