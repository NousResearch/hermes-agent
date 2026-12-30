"""When the compression feasibility probe runs: after a main-runtime change, once a request first reaches
the smallest summariser window, and again when a warm agent meets a compression route other than the one
it probed. The probe itself is ``check_compression_model_feasibility`` in ``agent.compaction.conversation_compression``.

Kept in its own module, re-exported by ``agent.compaction.attempt``: a process updated in place may
already hold its pre-update ``attempt`` in ``sys.modules``, without these names, so every caller imports
them from here, a module no older release had, which such a process loads fresh from disk.
Every non-stdlib import stays at call time, as ``attempt`` (which light modules import) requires.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from agent.compaction.route_plan import RouteCompactionPlan

logger = logging.getLogger("agent.compaction.conversation_compression")


def _probe(agent: Any) -> None:
    from agent.compaction.conversation_compression import check_compression_model_feasibility
    check_compression_model_feasibility(agent)


def _mark_checked(agent: Any, route: tuple) -> None:
    """Latch the probe as done for *route*, the compression route read before the probe ran: an edit that
    lands during the probe is then a moved route on the next request, not a measured one."""
    agent._compression_feasibility_checked = True
    agent._compression_feasibility_route = route


def compression_route_identity() -> tuple:
    """The configured compression route a probe measures: the task's provider, model, URL and context
    length, the URL of a ``providers:`` / ``custom_providers:`` entry the task names, and the context pin
    a provider entry sets for the compression model at the route's URL. A config this
    cannot read yields ``("unreadable",)``: the main request carries on and the probe reports the problem."""
    try:
        return _route_identity()
    except Exception:
        logger.debug("Compression route unreadable for the feasibility latch", exc_info=True)
        return ("unreadable",)


def _route_identity() -> tuple:
    from agent.auxiliary_task_config import _get_auxiliary_task_config
    cfg = _get_auxiliary_task_config("compression")
    route = tuple(str(cfg.get(k) or "") for k in ("provider", "model", "base_url", "context_length"))
    provider = route[0].strip()
    from hermes_cli.config import get_custom_provider_context_length
    if route[2]:
        url, model, named = route[2], route[1], ()
    elif not provider or provider in ("auto", "main", "custom"):
        return route
    else:
        from hermes_cli.runtime_provider_custom import _get_named_custom_provider
        entry = _get_named_custom_provider(provider, resolve_credentials=False) or {}
        url, model = str(entry.get("base_url") or ""), route[1] or str(entry.get("model") or "")
        named = (url, str(entry.get("model") or ""))
    # The context pin the probe reads for this model at this URL (a matching entry's per-model, else entry-level).
    pin = get_custom_provider_context_length(model=model, base_url=url) if url and model else None
    return route + named + (str(pin or ""),)


@runtime_checkable
class _AuxCeilingHolder(Protocol):
    """An engine carrying the summariser ceiling ``_lower_threshold_to_aux_context`` installed."""

    _aux_context_ceiling: Optional[int]


@runtime_checkable
class _AuxWindowHolder(Protocol):
    """An engine recording a separate summariser's resolved window (None: inherits main; 0: defaulted)."""

    _aux_context_window: Optional[int]


def _drop_stale_ceiling(agent: Any) -> None:
    """A warm agent met a compression route other than the one it probed: the ceiling it installed and
    any failure cooldown belong to the old summariser, so the trigger returns to the main window and the
    cooldown is cleared (in memory and in the session row) before the new probe."""
    agent._compression_feasibility_checked = False
    from agent.compaction.protocols import CooldownEngine
    compressor = agent.context_compressor
    if isinstance(compressor, CooldownEngine):
        compressor._clear_compression_failure_cooldown()
    if isinstance(compressor, _AuxWindowHolder):
        compressor._aux_context_window = None
    # ``_lower_threshold_to_aux_context`` installs the ceiling on any engine, so any engine holding one drops it.
    if isinstance(compressor, _AuxCeilingHolder) and compressor._aux_context_ceiling is not None:
        compressor._aux_context_ceiling = None
        compressor.update_model(compressor.model, compressor.context_length, base_url=compressor.base_url,
                                api_key=compressor.api_key, provider=compressor.provider,
                                api_mode=compressor.api_mode)


def revalidate_compression_feasibility(agent: Any) -> None:
    """Re-run the aux feasibility probe after the main runtime changed (model switch, fallback activation,
    primary restore). ``update_model()`` already voided the previous ceiling; probing now clamps the trigger
    before the first compaction on the new window rather than after it (#114707). A probe failure leaves the
    latch unset so the lazy probe at the next compaction re-raises hard rejections."""
    agent._compression_feasibility_checked = False
    if not agent.context_compressor:
        return
    route = compression_route_identity()
    try:
        _probe(agent)
    except Exception as exc:
        logger.debug("Compression feasibility re-check deferred to the next compaction: %s", exc, exc_info=True)
        return
    _mark_checked(agent, route)


def ensure_compression_feasibility_checked(agent: Any, estimated_tokens: int) -> None:
    """Run the deferred aux feasibility probe once a request first reaches ``MINIMUM_CONTEXT_LENGTH`` — the
    smallest window any summariser may have — so an aux clamp lands before the first compaction fires on the
    main-window threshold instead of after it (#114707). Below that size no summariser can be too small, so
    short sessions keep the probe-free cold start (#28957). A probe failure leaves the latch unset for the
    lazy probe in ``compress_context`` to re-raise hard rejections. A warm agent whose compression route moved
    since its last probe (side tasks follow the profile's config.yaml) probes again."""
    if not agent.context_compressor:
        return
    route = compression_route_identity()
    if agent._compression_feasibility_checked:
        probed = agent._compression_feasibility_route
        if probed is None or route == probed:
            return
        _drop_stale_ceiling(agent)
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
    if int(estimated_tokens or 0) < MINIMUM_CONTEXT_LENGTH:
        return
    try:
        _probe(agent)
    except Exception as exc:
        logger.debug("Compression feasibility probe deferred to the first compaction: %s", exc, exc_info=True)
        return
    _mark_checked(agent, route)


def lazy_compression_feasibility_check(agent: Any) -> None:
    """The probe ``compress_context`` runs when nothing probed yet, or the route moved since the probe
    that recorded one; a hard rejection propagates to the caller. A latch with no recorded route (set
    before route tracking, or by a caller marking the agent checked) is trusted as it always was."""
    route = compression_route_identity()
    if agent._compression_feasibility_checked:
        probed = agent._compression_feasibility_route
        if probed is None or route == probed:
            return
        _drop_stale_ceiling(agent)
    _probe(agent)
    _mark_checked(agent, route)


def _direct_messages_for_pre_compress_memory(messages: Any) -> list[dict[str, Any]]:
    """Return direct user/assistant evidence safe for memory checkpointing.
    Summaries, tool rows and system messages are omitted; assistant prose is kept with ``tool_calls``
    stripped, and pure tool-call wrappers are dropped."""
    # Deferred import: context_compressor → turn_context → this module would form an import cycle.
    from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY
    direct_messages: list[dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        if role not in {"user", "assistant"} or message.get(COMPRESSED_SUMMARY_METADATA_KEY):
            continue
        if role == "assistant" and message.get("tool_calls"):
            content = message.get("content")
            has_prose = bool(content.strip() if isinstance(content, str) else content)
            if not has_prose:
                continue
            message = {k: v for k, v in message.items() if k != "tool_calls"}
        direct_messages.append(message)
    return direct_messages


def _emit_feasibility_notice(agent: Any, msg: str) -> None:
    """Store + emit a feasibility verdict once per distinct text: every main-runtime change re-probes, and an
    unchanged verdict must not re-warn on each `/model --once` restore or fallback cycle (#114707)."""
    if agent._last_feasibility_notice == msg:
        return
    agent._last_feasibility_notice = msg
    agent._compression_warning = msg
    agent._emit_warning(msg)


def _lower_threshold_to_aux_context(
    agent: Any, *, aux_model: str, aux_context: int, aux_provider: str, aux_base_url: str
) -> None:
    """Lower the live threshold to the aux model's window and tell the user how to fix config.
    The summariser sends one user prompt (no system/tools), so threshold == aux_context is safe.
    Retention is recalibrated through its selected policy: lean is window-relative;
    only legacy follows the lowered threshold."""
    compressor = agent.context_compressor
    old_threshold = compressor.threshold_tokens
    new_threshold = compressor.threshold_tokens = aux_context
    # Durable ceiling: update_model() recomputes threshold_tokens from the main model on every window
    # correction and re-applies this through _apply_threshold_tokens_cap() (#114707).
    compressor._aux_context_ceiling = aux_context
    from agent.compaction.context_compressor import ContextCompressor as _CC
    # Tail retention is a built-in policy: an external engine owns its own.
    if isinstance(compressor, _CC):
        if compressor.tail_mode == "lean":
            # Keep the window-relative policy owned by the compressor property.
            compressor._tail_token_budget = None
        elif isinstance(compressor.summary_target_ratio, (int, float)):
            compressor.tail_token_budget = int(new_threshold * compressor.summary_target_ratio)
    main_ctx = compressor.context_length
    if main_ctx:
        compressor.threshold_percent = new_threshold / main_ctx
    safe_pct = int((aux_context / main_ctx) * 100) if main_ctx else 50
    # Mirror the compressor's threshold math (percent floor, output reservation, 64K floor): a suggestion it
    # would override is silently ignored and this warning reappears every session. External engines: keep it plain.
    # The "lower the threshold" suggestion must survive the built-in trigger recomputation (#67422):
    # _effective_threshold_percent() raises sub-75% values back up for main windows under 512K, and
    # _compute_threshold_tokens() further applies the output-token reservation, the 64K floor, and the
    # degenerate-window guard. Recommending a value those would override is silently ignored and this
    # warning would reappear every session — so mirror the compressor's own math and only offer the option
    # when the recomputed trigger actually fits the auxiliary model's context.
    recomputed_threshold = None
    if main_ctx and isinstance(compressor, _CC):
        recomputed_threshold = _CC._compute_threshold_tokens(
            main_ctx, _CC._effective_threshold_percent(main_ctx, safe_pct / 100),
            compressor.max_tokens,
        )
    threshold_suggestion_viable = recomputed_threshold is None or recomputed_threshold <= aux_context
    # "model (provider)" labels for both sides; empty/"auto" provider falls back to the client's base_url hostname.
    _main_model = agent.model or "?"
    _main_provider = agent.provider or ""
    _aux_provider_label = aux_provider if aux_provider and aux_provider != "auto" else ""
    if not _aux_provider_label:
        try:
            from urllib.parse import urlparse
            _aux_provider_label = urlparse(aux_base_url).hostname or aux_base_url
        except Exception:
            _aux_provider_label = aux_base_url or "auto"
    _main_label = f"{_main_model} ({_main_provider})" if _main_provider else _main_model
    _aux_label = f"{aux_model} ({_aux_provider_label})"
    msg = (
        f"⚠ Compression model {_aux_label} context is {aux_context:,} tokens, but the main model "
        f"{_main_label}'s compression threshold was {old_threshold:,} tokens. "
        f"Auto-lowered this session's threshold to {new_threshold:,} tokens so compression can run.\n"
    )
    if threshold_suggestion_viable:
        msg += (
            f"  To make this permanent, edit config.yaml — either:\n  1. Use a larger compression model:\n"
            f"       auxiliary:\n         compression:\n           model: <model-with-{old_threshold:,}+-context>\n"
            f"  2. Lower the compression threshold:\n       compression:\n         threshold: 0.{safe_pct:02d}"
        )
    else:
        msg += (
            f"  To make this permanent, use a larger compression model in config.yaml:\n       auxiliary:\n"
            f"         compression:\n           model: <model-with-{old_threshold:,}+-context>\n"
            f"  (Lowering compression.threshold cannot help here — with {_main_label}'s {main_ctx:,}-token window, "
            f"Hermes's small-context floor and output reservation would recompute the trigger to "
            f"{recomputed_threshold:,} tokens, still above the compression model's {aux_context:,}.)"
        )
    _emit_feasibility_notice(agent, msg)
    logger.warning(
        "Auxiliary compression model %s has %d token context, below the main model's compression threshold of %d "
        "tokens — auto-lowered session threshold to %d to keep compression working.", aux_model, aux_context,
        old_threshold, new_threshold,
    )


def _aux_inherits_main_route(agent: Any, aux_model: str, aux_base_url: str) -> bool:
    """True when the auxiliary compression client is the main model on the main endpoint."""
    from hermes_cli.route_identity import normalize_route_base_url
    if str(aux_model or "").strip().lower() != str(agent.model or "").strip().lower():
        return False
    main_base = normalize_route_base_url(str(agent.base_url or ""))
    return not main_base or normalize_route_base_url(aux_base_url) == main_base


def _configured_compression_context_length(agent: Any) -> Optional[int]:
    """``auxiliary.compression.context_length`` as configured now (a session's side tasks follow its
    profile, so the value captured at agent start can belong to an earlier summariser)."""
    try:
        from agent.auxiliary_task_config import _get_auxiliary_task_config
        raw = _get_auxiliary_task_config("compression").get("context_length")
    except Exception:
        logger.debug("Compression context_length unreadable; using the value from agent start", exc_info=True)
        return agent._aux_compression_context_length_config
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _configured_custom_providers(agent: Any) -> Optional[list]:
    """The provider entries as configured now, for measuring the compression model (a side task reads
    them from config.yaml); the list captured at agent start inside a bypass session (its side tasks
    never read the profile) or when config cannot be read."""
    from agent.auxiliary_task_config import _SESSION_AUXILIARY
    if _SESSION_AUXILIARY.get() is not None:
        return agent._custom_providers
    try:
        from hermes_cli.config import get_compatible_custom_providers, load_config_readonly
        return get_compatible_custom_providers(load_config_readonly())
    except Exception:
        logger.debug("Provider entries unreadable; using the ones from agent start", exc_info=True)
        return agent._custom_providers


def aux_window_below_trigger(agent: Any, aux_context: int, *, plan: Optional[RouteCompactionPlan] = None) -> bool:
    """Whether a summariser window of *aux_context* tokens is below the route plan's trigger (the one
    preflight compacts at; *plan* when the caller already resolved it). Disabled compaction has none."""
    from agent.compaction.route_plan import route_plan_for_agent

    plan = plan if plan is not None else route_plan_for_agent(agent)
    return plan.strategy != "disabled" and aux_context < plan.threshold_tokens


def _has_separate_configured_aux_model(main_model: str, main_base_url: str) -> bool:
    """True when ``auxiliary.compression`` explicitly points at a different provider/model/endpoint than main."""
    try:
        from agent.auxiliary_task_config import _get_auxiliary_task_config
        from hermes_cli.route_identity import normalize_route_base_url

        cfg = _get_auxiliary_task_config("compression")
        provider = str(cfg.get("provider") or "").strip().lower()
        model = str(cfg.get("model") or "").strip().lower()
        base_url = str(cfg.get("base_url") or "").strip()
        if provider and provider not in ("auto", "main"):
            if not model or model != str(main_model or "").strip().lower():
                return True
            if base_url and normalize_route_base_url(base_url) != normalize_route_base_url(str(main_base_url or "")):
                return True
        if model and model != str(main_model or "").strip().lower():
            return True
        if base_url and normalize_route_base_url(base_url) != normalize_route_base_url(str(main_base_url or "")):
            return True
        return False
    except Exception:
        logger.debug("Could not inspect auxiliary.compression config for separate model check", exc_info=True)
        return False


def check_compression_model_feasibility(agent: Any) -> None:
    """Warn at session start if the aux compression context is below the threshold.
    Called from ``AIAgent.__init__`` (CLI sees it via ``_vprint``); the gateway wires ``status_callback``
    later, so ``replay_compression_warning`` resends it."""
    from agent.compaction.route_plan import route_plan_for_agent

    if not agent.compression_enabled:
        return
    try:
        # Resolving reads the engine (and has a plugin engine adopt a capped trigger first, so the
        # summariser below is compared with the trigger compaction really fires at).
        plan = route_plan_for_agent(agent)
    except Exception as exc:  # a broken engine read is not a reason to refuse the session
        logger.debug("Compression feasibility check failed (non-fatal): %s", exc, exc_info=True)
        return
    if plan.strategy == "disabled":
        return
    try:
        from agent.auxiliary_client import (
            _resolve_task_provider_model, _try_configured_fallback_for_unavailable_client,
            get_text_auxiliary_client,
        )
        from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, get_model_context_length
        # Provider may be "auto"; fall back to the client's base_url hostname so the
        # user can tell where the compression model is actually called.
        try:
            _aux_cfg_provider, _, _, _, _ = _resolve_task_provider_model("compression")
        except Exception:
            _aux_cfg_provider = ""
        client, aux_model = get_text_auxiliary_client("compression", main_runtime=agent._current_main_runtime())
        if client is None or not aux_model:
            fb_client, fb_model, fb_label = _try_configured_fallback_for_unavailable_client(
                "compression", _aux_cfg_provider
            )
            if fb_client is not None and fb_model:
                client, aux_model = fb_client, fb_model
                if "(" in fb_label and fb_label.endswith(")"):
                    _aux_cfg_provider = fb_label.rsplit("(", 1)[1][:-1]
        if client is None or not aux_model:
            if isinstance(agent.context_compressor, _AuxWindowHolder):
                agent.context_compressor._aux_context_window = (
                    0 if _has_separate_configured_aux_model(agent.model, agent.base_url) else None
                )
            if _aux_cfg_provider and _aux_cfg_provider != "auto":
                msg = (
                    f"⚠ Configured auxiliary compression provider '{_aux_cfg_provider}' is unavailable, "
                    "so older messages in long chats will be cut without a summary. Sign in to that "
                    "provider again, or change auxiliary.compression in your config."
                )
            else:
                msg = (
                    "⚠ No auxiliary LLM provider configured: Hermes has no helper model for summarising "
                    "long chats, so older messages will be cut without a summary. Run `hermes setup` to add one."
                )
            _emit_feasibility_notice(agent, msg)
            logger.warning("No auxiliary LLM provider for compression — summaries will be unavailable.")
            return
        aux_base_url = str(client.base_url)
        # client.api_key may be a callable (Entra bearer); the resolver only needs a key
        # for live catalogue probes, so pass "" rather than mint a JWT for a lookup.
        _raw_aux_key = client.api_key
        aux_api_key = "" if (callable(_raw_aux_key) and not isinstance(_raw_aux_key, str)) else str(_raw_aux_key or "")
        # Resolve each model with its own provider so provider-specific paths (Bedrock table, OpenRouter API)
        # hit the correct client, not the main model's.
        _aux_provider = (
            _aux_cfg_provider if _aux_cfg_provider and _aux_cfg_provider != "auto" else agent.provider
        )
        _aux_cfg_ctx = _configured_compression_context_length(agent)
        inherits_main = _aux_cfg_ctx is None and _aux_inherits_main_route(agent, aux_model, aux_base_url)
        aux_defaulted = False
        if inherits_main:
            # Same model on the same route: reuse the main model's already-resolved window (which honours
            # model.context_length / provider pins). Re-resolving from scratch lost the pin and auto-lowered
            # the session threshold to a catch-all catalog value (#89500, #45519).
            aux_context = plan.context_window
        else:
            from agent.context_default_record import last_defaulted_context_length, was_context_defaulted
            aux_context = get_model_context_length(
                aux_model, base_url=aux_base_url, api_key=aux_api_key, config_context_length=_aux_cfg_ctx,
                provider=_aux_provider, custom_providers=_configured_custom_providers(agent),
            )
            aux_defaulted = (
                last_defaulted_context_length() == aux_context
                or was_context_defaulted(aux_context, aux_model, aux_base_url)
            )
        # Aux model must meet MINIMUM_CONTEXT_LENGTH like the main model, else it cannot summarise a full window.
        if aux_context and aux_context < MINIMUM_CONTEXT_LENGTH:
            raise ValueError(
                f"Auxiliary compression model {aux_model} has a context "
                f"window of {aux_context:,} tokens, which is below the "
                f"minimum {MINIMUM_CONTEXT_LENGTH:,} required by Hermes "
                f"Agent.  Choose a compression model with at least "
                f"{MINIMUM_CONTEXT_LENGTH // 1000}K context (set "
                f"auxiliary.compression.model in config.yaml), or set "
                f"auxiliary.compression.context_length to override the "
                f"detected value if it is wrong."
            )
        # Sizes the summary request. Main window is read live (inherits_main -> None); a defaulted separate aux
        # window stores 0 so summarizer caps stay on the safe baseline instead of scaling on a guess.
        if isinstance(agent.context_compressor, _AuxWindowHolder):
            agent.context_compressor._aux_context_window = None if inherits_main else (0 if aux_defaulted else aux_context)
        if aux_window_below_trigger(agent, aux_context, plan=plan):
            _lower_threshold_to_aux_context(
                agent, aux_model=aux_model, aux_context=aux_context, aux_provider=_aux_cfg_provider,
                aux_base_url=aux_base_url,
            )
        elif agent._last_feasibility_notice is not None:
            # Symmetric un-clamp: the summariser fits again, so the stale "auto-lowered" notice must not be
            # replayed (``replay_compression_warning``) for a session that is no longer clamped (#114707).
            agent._last_feasibility_notice = None
            agent._compression_warning = None
    except ValueError:
        # Hard rejections (aux below minimum context) must propagate so the session refuses to start.
        raise
    except Exception as exc:
        if isinstance(agent.context_compressor, _AuxWindowHolder) and _has_separate_configured_aux_model(
            agent.model, agent.base_url
        ):
            agent.context_compressor._aux_context_window = 0
        logger.debug("Compression feasibility check failed (non-fatal): %s", exc)


def replay_compression_warning(agent: Any) -> None:
    """Re-send the stored compression warning through ``status_callback``.
    Called once at the start of the first ``run_conversation()``, when the gateway callback (absent during
    ``__init__``) is finally wired."""
    msg = agent._compression_warning
    if msg and agent.status_callback:
        # Replayed as a classified diagnostic so every sink applies its own policy snapshot.
        from gateway.warning_notifications import DiagnosticText
        with contextlib.suppress(Exception):
            agent.status_callback("lifecycle", DiagnosticText(msg))


def resolve_aux_context_window_for_runtime(
    main_runtime: dict[str, Any], *, custom_providers: Optional[list] = None,
) -> Optional[int]:
    """Best-effort ``_aux_context_window`` for one-off compressors (gateway ``/compress``) that skip
    ``check_compression_model_feasibility``. Returns ``None`` when main summarizes or on error, ``0`` when a
    separate aux model's window was defaulted, else the confirmed separate aux window."""
    try:
        from agent.auxiliary_client import _resolve_task_provider_model, get_text_auxiliary_client
        from agent.auxiliary_task_config import _get_auxiliary_task_config
        from agent.context_default_record import last_defaulted_context_length, was_context_defaulted
        from agent.model_metadata import get_model_context_length
        from hermes_cli.route_identity import normalize_route_base_url

        try:
            aux_cfg_provider, _, _, _, _ = _resolve_task_provider_model("compression")
        except Exception:
            logger.debug("Could not resolve auxiliary compression provider; falling back to auto", exc_info=True)
            aux_cfg_provider = ""
        client, aux_model = get_text_auxiliary_client("compression", main_runtime=main_runtime)
        if client is None or not aux_model:
            return (
                0 if _has_separate_configured_aux_model(
                    str(main_runtime.get("model") or ""), str(main_runtime.get("base_url") or ""),
                ) else None
            )
        aux_base_url = str(client.base_url)
        raw_cfg_ctx = _get_auxiliary_task_config("compression").get("context_length")
        try:
            aux_cfg_ctx = int(raw_cfg_ctx) if raw_cfg_ctx is not None else None
        except (TypeError, ValueError):
            aux_cfg_ctx = None
        same_model = str(aux_model or "").strip().lower() == str(main_runtime.get("model") or "").strip().lower()
        main_base = normalize_route_base_url(str(main_runtime.get("base_url") or ""))
        same_base = not main_base or normalize_route_base_url(aux_base_url) == main_base
        if aux_cfg_ctx is None and same_model and same_base:
            return None
        raw_key = client.api_key
        aux_api_key = "" if (callable(raw_key) and not isinstance(raw_key, str)) else str(raw_key or "")
        aux_provider = aux_cfg_provider if aux_cfg_provider and aux_cfg_provider != "auto" else str(main_runtime.get("provider") or "")
        aux_context = get_model_context_length(
            aux_model, base_url=aux_base_url, api_key=aux_api_key, config_context_length=aux_cfg_ctx,
            provider=aux_provider, custom_providers=custom_providers,
        )
        aux_defaulted = (
            last_defaulted_context_length() == aux_context
            or was_context_defaulted(aux_context, aux_model, aux_base_url)
        )
        return 0 if aux_defaulted else aux_context
    except Exception:
        logger.debug("One-off aux context window resolution failed (non-fatal)", exc_info=True)
        return (
            0 if _has_separate_configured_aux_model(
                str(main_runtime.get("model") or ""), str(main_runtime.get("base_url") or ""),
            ) else None
        )

