"""Live compression: config hot-reload onto a running agent, pending model switch apply, /compress
(CompressionLockHeld when a turn holds the lock), session-key sync after compress. Bodies are rebound
onto server.py's globals (method_ctx.bind_module) and reference them bare."""

from __future__ import annotations

import contextlib

from utils import is_truthy_value

from .method_ctx import bind_module


def _tui_compression_config_signature(cfg: dict | None) -> tuple:
    """Stable snapshot of compression/context keys that must apply next turn: the messaging-gateway
    cache-busting extract plus ``idle_compact_after_seconds``/``tail_mode`` (live-TUI-only keys)."""
    from gateway.run import GatewayRunner
    keys = GatewayRunner._extract_cache_busting_config(cfg)
    picked = {k: v for k, v in keys.items() if k.startswith("compression.") or k == "model.context_length"}
    compression = cfg.get("compression") if isinstance(cfg, dict) and isinstance(cfg.get("compression"), dict) else {}
    picked.update({f"compression.{k}": compression.get(k) for k in ("idle_compact_after_seconds", "tail_mode")})
    return tuple(sorted(picked.items()))


def _compressor_ctor_default(name: str, fallback: Any) -> Any:
    """Default read off ContextCompressor.__init__'s REAL signature, so unset-key restoration uses the
    construction path's derivation instead of a hardcoded copy that could drift.

    Unset restoration must go through the same derivation the construction path uses (#94724 review finding
    on #95980) — pulling the default off ``ContextCompressor.__init__`` itself instead of hardcoding copies
    keeps the two from drifting.
    """
    try:
        import inspect
        from agent.context_compressor import ContextCompressor
        default = inspect.signature(ContextCompressor.__init__).parameters[name].default
        return fallback if default is inspect.Parameter.empty else default
    except Exception:
        return fallback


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
    """Default compaction threshold when ``compression.threshold`` is unset. Mirrors agent_init: ctor
    global default, then per-model resolution (Codex autoraise etc.) via the SAME
    ``_resolve_compression_threshold`` — removing the key restores the model-derived value."""
    try:
        pct = float(_compressor_ctor_default("threshold_percent", 0.50))
    except (TypeError, ValueError):
        pct = 0.50
    try:
        from agent.agent_init import _resolve_compression_threshold
        from agent.auxiliary_client import _compression_threshold_for_model, _is_codex_gpt54_or_gpt55, _is_codex_spark
        model, provider = getattr(agent, "model", "") or "", getattr(agent, "provider", "") or ""
        autoraise_enabled = str(compression.get("codex_gpt55_autoraise", True)).lower() in {"true", "1", "yes"}
        pct, _notice = _resolve_compression_threshold(
            pct, _compression_threshold_for_model(model, provider, allow_codex_gpt55_autoraise=autoraise_enabled),
            model=model, is_codex_autoraise=_is_codex_gpt54_or_gpt55(model, provider) or _is_codex_spark(model, provider),
        )
    except Exception:
        pass
    return pct


# (config key == compressor attr, ctor-default fallback, min_value)
_COMPRESSION_INT_KEYS = (
    ("proactive_prune_tokens", 0, 0),
    ("proactive_prune_min_result_chars", 8000, 200),
    ("proactive_prune_min_reclaim_tokens", 4096, 0),
    ("protect_last_n", 20, 0),
    ("min_tail_user_messages", 1, 1),
)


def _apply_live_compression_config(agent: Any, cfg: dict | None) -> None:
    """Update a live session's compressor in place from config.yaml. Every adopted key has UNSET semantics:
    a removed key restores the normalized default (or model-derived value) through the construction
    path's own derivation — acting only on PRESENT keys would leave stale values active forever.

    Every adopted key has UNSET semantics (#94724 review finding on the merged #95980): removing a key from
    config.yaml restores the normalized default — or the model-derived value — on the next turn, through the
    same derivation the construction path uses (ContextCompressor ctor defaults read off its real signature,
    the Codex threshold autoraise via ``_resolve_compression_threshold``, context-length re-inference via
    the deferred ``get_model_context_length`` resolution).
    """
    cfg = cfg if isinstance(cfg, dict) else {}
    compression = cfg.get("compression") if isinstance(cfg.get("compression"), dict) else {}
    enabled_raw = compression.get("enabled", True)
    agent.compression_enabled = enabled_raw if isinstance(enabled_raw, bool) else str(enabled_raw).lower() in {"true", "1", "yes"}
    agent.codex_responses_native_compaction = is_truthy_value(compression.get("codex_responses_native", False))
    agent.compression_checkpoint_required = is_truthy_value(compression.get("checkpoint_required"), default=False)
    native_threshold_raw = compression.get("codex_responses_compact_threshold", 200_000)
    try:
        if isinstance(native_threshold_raw, bool) or (native_threshold := int(native_threshold_raw)) <= 0:
            raise ValueError
    except (TypeError, ValueError):
        logger.warning("Invalid compression.codex_responses_compact_threshold=%r; using 200000.", native_threshold_raw)
        native_threshold = 200_000
    agent.codex_responses_compact_threshold = native_threshold
    # Absence restores the agent_init/config default (0 = disabled).
    with contextlib.suppress(TypeError, ValueError):
        agent.compression_idle_compact_after_seconds = max(0, int(compression.get("idle_compact_after_seconds", 0) or 0))
    cc = getattr(agent, "context_compressor", None)
    if cc is None:
        return
    from agent.context_compressor import ContextCompressor
    # External context engines (e.g. LCM) own compaction policy, so every write below that
    # reaches into ContextCompressor internals is skipped for them (agent_init #44439 pattern;
    # construction-time model_thresholds/update_model stay untouched). ``model.context_length``
    # is NOT one of those: it is an agent-level pin, so the engine branch still adopts it below.
    is_compressor = isinstance(cc, ContextCompressor)
    if not is_compressor:
        _apply_live_context_length_pin(agent, cfg, None)
        return
    # tail_mode: unknown/absent values land on the ctor default ("lean"), matching agent_init.
    default_tail = str(_compressor_ctor_default("tail_mode", "lean"))
    mode = str(compression.get("tail_mode", default_tail) or default_tail).strip().lower()
    cc.tail_mode = mode if mode in ("legacy", "lean") else default_tail
    for key, fallback, min_value in _COMPRESSION_INT_KEYS:
        default = int(_compressor_ctor_default(key, fallback))
        raw = compression.get(key, default)
        if key.startswith("proactive_prune_") and raw is not None:
            # agent_init's parser for these keys: a bool is never a count (YAML `true` is not a 1-token trigger).
            from agent.agent_init import _parse_config_int
            raw = _parse_config_int(raw, default)
        with contextlib.suppress(TypeError, ValueError):
            setattr(cc, key, max(min_value, default if raw is None else int(raw or default) if key == "proactive_prune_min_result_chars" else int(raw)))
    with contextlib.suppress(TypeError, ValueError):
        ratio_raw = compression.get("target_ratio", _compressor_ctor_default("summary_target_ratio", 0.20))
        cc.summary_target_ratio = max(0.10, min(float(ratio_raw), 0.80))
    # Absent or invalid shape (agent_init treats both as empty): stale overrides must stop steering.
    raw_thresholds = compression.get("model_thresholds")
    cc.model_thresholds = {
        str(k): float(v) for k, v in raw_thresholds.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    } if isinstance(raw_thresholds, dict) else {}
    # threshold: present value wins; absence derives via the agent_init resolution (default + autoraise).
    # resolve_model_threshold returns ``pct`` unchanged when model_thresholds is empty.
    from agent.context_compressor import resolve_model_threshold
    pct: float | None = None
    if isinstance(compression, dict) and "threshold" in compression:
        with contextlib.suppress(TypeError, ValueError):
            pct = float(compression["threshold"])
    if pct is None:
        pct = _derived_default_threshold_percent(agent, compression)
    cc._config_threshold_percent = cc._configured_threshold_percent = pct
    base = cc._base_threshold_percent = resolve_model_threshold(
        getattr(agent, "model", "") or "", cc.model_thresholds, pct, getattr(agent, "provider", "") or "",
    )
    try:
        cc.threshold_percent = cc._effective_threshold_percent(cc.context_length, base)
    except Exception:
        cc.threshold_percent = pct
    _apply_live_context_length_pin(agent, cfg, cc)
    cc.threshold_tokens_cap = cc._coerce_threshold_tokens_cap(
        compression.get("threshold_tokens", _default_threshold_tokens_cap())
    )
    # Invalidate the cached trigger so the next preflight re-derives from percent/window, then the cap.
    cc._threshold_tokens = cc._tail_token_budget = None


def _apply_live_context_length_pin(agent: Any, cfg: dict | None, cc: Any) -> None:
    """Adopt the ``model.context_length`` pin on a live session. Same scoping rule as construction
    and the switch path: the pin describes the configured default route, so a session that
    /model-switched elsewhere must not have it re-applied on a config save (None = absent,
    invalid, or scoped out).

    The pin is cached on the AGENT (read by the switch path, the @-reference budget and every
    display surface) and, when there is a ContextCompressor, on the compressor for its own
    re-resolution. Writing only one copy left the other stale, so the session showed a pinned
    ceiling while compressing against a different window (#116467). ``cc`` is None for an
    external context engine, which has no window cache of ours to keep in step — the agent
    half is still the authoritative pin there.
    """
    from agent.agent_init import config_context_length_for_runtime, set_config_context_length

    agent._compression_pin_sync_failed = False
    new_ctx = config_context_length_for_runtime(agent, cfg)
    if new_ctx is None:
        # Construction and /model also honor provider-specific model context pins, across both
        # the legacy custom_providers list and v12 providers: (get_compatible_custom_providers
        # merges them); mirror that resolution here.
        try:
            from hermes_cli.config import get_compatible_custom_providers, get_custom_provider_context_length

            cp_entries = get_compatible_custom_providers(cfg)
            if cp_entries:
                new_ctx = get_custom_provider_context_length(
                    model=getattr(agent, "model", "") or "",
                    base_url=getattr(agent, "base_url", "") or "",
                    custom_providers=cp_entries,
                )
        except Exception:
            # A throwing resolver must not erase the pin it cannot re-read, and must not
            # abort the rest of the live apply mid-function either: keep the last
            # known-good pin (skip only the pin writes), still finish the apply, and leave
            # the signature unlatched so the sync retries next turn.
            agent._compression_pin_sync_failed = True
            logger.warning(
                "Could not re-read custom_providers context_length for %r; keeping the existing pin",
                getattr(agent, "model", None),
                exc_info=True,
            )
            return
    if new_ctx is not None:
        if cc is None:
            agent._config_context_length = new_ctx
            return
        # Both cached copies: the compressor's (its own re-resolution) and the agent's
        # (switch/fallback + every display surface). Writing one left the other stale, so the
        # session showed a pinned ceiling while compressing against a different window (#116467).
        set_config_context_length(agent, new_ctx)
        with contextlib.suppress(Exception):
            cc.context_length = new_ctx
    elif cc is None:
        if getattr(agent, "_config_context_length", None) is not None:
            agent._config_context_length = None
    elif getattr(cc, "_config_context_length", None) is not None:
        # model.context_length removed: drop the override and force re-inference from model metadata on
        # next access (construction's deferred resolution); re-applies the small-context floor too.
        set_config_context_length(agent, None)
        cc._resolved_context_length = None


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
        logger.warning("Could not apply live compression config for %s: %s", sid, e)
    else:
        # Latch only on success: a failed apply must retry next turn. A resolver throw keeps the
        # pin but still leaves this apply incomplete, so it must not latch either.
        if getattr(agent, "_compression_pin_sync_failed", False):
            agent._compression_pin_sync_failed = False
        else:
            session["config_compression_seen"] = signature


def _apply_pending_model_switch(sid: str, session: dict) -> None:
    """Apply a model switch queued (``session["pending_model_switch"]``) while a turn was running. Runs on
    the TURN thread at turn start — nothing in flight — so the in-place swap (client rebuild) is safe. A
    failed switch keeps the current model and never blocks the turn.

    A dropped pick is a warning notice, not an ``error``: clients paint ``error`` as a failed turn
    (Desktop's red retry card under the user's message) while this turn runs normally on the old model.
    The session.info re-sync moves the pill off the pick the session never adopted."""
    pending = session.pop("pending_model_switch", None)
    if not pending or session.get("agent") is None:
        return
    model = pending.get("display_model") or pending["raw"]
    try:
        result = _apply_model_switch(sid, session, pending["raw"], confirm_expensive_model=bool(pending.get("confirm_expensive_model")))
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
    except Exception as e:
        logger.warning("Queued model switch to %s failed for session %s: %s", model, sid, e)
        text = f"Could not switch model: {e}"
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
        session.pop("_notif_turn_claim", None)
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
    ``/compress``; the shared core (``agent.conversation_compression_manual``) parses boundary forms
    (``here [N]``, ``up to here``, ``--keep N``) so a partial compress triggers on EVERY route instead of a
    FULL compress focused on the literal text. ``--preview`` returns without touching history."""
    from agent.conversation_compression import finalize_context_engine_compression_notification
    from agent.conversation_compression_manual import (
        AGGRESSIVE_UNSUPPORTED, MIN_MESSAGES, compress_now, parse_compress_args)
    agent = session["agent"]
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
            # External mutation during compaction — drop the result so we don't clobber concurrent edits.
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
    session["session_key"] = new_session_id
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
