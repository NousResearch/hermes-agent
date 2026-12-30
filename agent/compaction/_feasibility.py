"""When the compression feasibility probe runs: after a main-runtime change, once a request first reaches
the smallest summariser window, and again when a warm agent meets a compression route other than the one
it probed. The probe itself is ``check_compression_model_feasibility`` below.

Kept in its own module, re-exported by ``agent.compaction.attempt``: a process updated in place may
already hold its pre-update ``attempt`` in ``sys.modules``, without these names, so every caller imports
them from here, a module no older release had, which such a process loads fresh from disk.
Every non-stdlib import stays at call time, as ``attempt`` (which light modules import) requires.
"""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, assert_never

if TYPE_CHECKING:
    from agent.compaction.route_plan import RouteCompactionPlan

logger = logging.getLogger("agent.compaction.conversation_compression")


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


def _drop_stale_ceiling(agent: Any) -> None:
    """A warm agent met a compression route other than the one it probed: the ceiling it installed and
    any failure cooldown belong to the old summariser, so the trigger returns to the main window and the
    cooldown is cleared (in memory and in the session row) before the new probe."""
    agent._compression_feasibility_checked = False
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.protocols import CooldownEngine
    compressor = agent.context_compressor
    if isinstance(compressor, CooldownEngine):
        compressor._clear_compression_failure_cooldown()
    if isinstance(compressor, ContextCompressor) and compressor._aux_context_ceiling is not None:
        compressor._aux_context_ceiling = None
        compressor.update_model(compressor.model, compressor.context_length, base_url=compressor.base_url,
                                api_key=compressor.api_key, provider=compressor.provider,
                                api_mode=compressor.api_mode)


def _already_probed(agent: Any, route: tuple) -> bool:
    """Whether the last probe still stands for *route*. A latch with no recorded route (set before route tracking, or
    by a caller marking the agent checked) is trusted as it always was; one for another route is dropped here."""
    if not agent._compression_feasibility_checked:
        return False
    if agent._compression_feasibility_route in (None, route):
        return True
    _drop_stale_ceiling(agent)
    return False


def _probe_now(agent: Any, route: tuple, deferred: str) -> None:
    """Probe and latch *route*. A failure leaves the latch unset, so the lazy probe at the next compaction re-raises
    a hard rejection."""
    try:
        check_compression_model_feasibility(agent)
    except Exception as exc:
        logger.debug(deferred, exc, exc_info=True)
        return
    _mark_checked(agent, route)


def revalidate_compression_feasibility(agent: Any) -> None:
    """Re-run the aux feasibility probe after the main runtime changed (model switch, fallback activation,
    primary restore). ``update_model()`` already voided the previous ceiling; probing now clamps the trigger
    before the first compaction on the new window rather than after it (#114707)."""
    agent._compression_feasibility_checked = False
    if agent.context_compressor:
        _probe_now(agent, compression_route_identity(),
                   "Compression feasibility re-check deferred to the next compaction: %s")


def ensure_compression_feasibility_checked(agent: Any, estimated_tokens: int) -> None:
    """Run the deferred aux feasibility probe once a request first reaches ``MINIMUM_CONTEXT_LENGTH`` — the
    smallest window any summariser may have — so an aux clamp lands before the first compaction fires on the
    main-window threshold instead of after it (#114707). Below that size no summariser can be too small, so
    short sessions keep the probe-free cold start (#28957). A warm agent whose compression route moved
    since its last probe (side tasks follow the profile's config.yaml) probes again."""
    if not agent.context_compressor:
        return
    route = compression_route_identity()
    if _already_probed(agent, route):
        return
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
    if int(estimated_tokens or 0) >= MINIMUM_CONTEXT_LENGTH:
        _probe_now(agent, route, "Compression feasibility probe deferred to the first compaction: %s")


def lazy_compression_feasibility_check(agent: Any) -> None:
    """The probe ``compress_context`` runs when nothing probed yet, or the route moved since the probe
    that recorded one; a hard rejection propagates to the caller."""
    route = compression_route_identity()
    if _already_probed(agent, route):
        return
    check_compression_model_feasibility(agent)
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
    """Lower the built-in threshold to the aux model's window and tell the user how to fix config.
    The summariser sends one user prompt (no system/tools), so threshold == aux_context is safe.
    Retention is recalibrated through its selected policy: lean is window-relative;
    only legacy follows the lowered threshold."""
    compressor = agent.context_compressor
    old_threshold = compressor.threshold_tokens
    main_ctx = compressor.context_length
    new_threshold = aux_context
    from agent.compaction.context_compressor import ContextCompressor as _CC
    # Only the built-in summariser needs the whole window in one prompt. Plugins may summarise in pieces.
    if isinstance(compressor, _CC):
        compressor.threshold_tokens = new_threshold
        # Durable ceiling: update_model() recomputes threshold_tokens from the main model on every window
        # correction and re-applies this through _apply_threshold_tokens_cap() (#114707).
        compressor._aux_context_ceiling = aux_context
        # Tail retention is a built-in policy: an external engine owns its own.
        if compressor.tail_mode == "lean":
            # Keep the window-relative policy owned by the compressor property.
            compressor._tail_token_budget = None
        elif isinstance(compressor.summary_target_ratio, (int, float)):
            compressor.tail_token_budget = int(new_threshold * compressor.summary_target_ratio)
        if main_ctx:
            compressor.threshold_percent = new_threshold / main_ctx
    safe_pct = int((aux_context / main_ctx) * 100) if main_ctx else 50
    # Suggest lowering the threshold only when it would work (#67422): the built-in compressor recomputes the trigger
    # from it (percent floor under 512K, output reservation, 64K floor), and a value that math overrides is silently
    # ignored, so this warning would reappear every session. External engines keep the plain suggestion.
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
    if not isinstance(compressor, _CC):
        msg = (
            f"⚠ Compression model {_aux_label} context is {aux_context:,} tokens, below the context engine's "
            f"{old_threshold:,}-token trigger for {_main_label}. The context engine's threshold is unchanged."
        )
        _emit_feasibility_notice(agent, msg)
        logger.warning(
            "Auxiliary compression model %s has %d token context, below the context engine's threshold of %d "
            "tokens — the engine keeps its own threshold.", aux_model, aux_context, old_threshold,
        )
        return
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


@dataclass(frozen=True, slots=True)
class _Summarizer:
    """The auxiliary client that will write this session's summaries."""

    client: Any
    model: str
    provider: str  # as configured (may be "" or "auto"), or the fallback entry that answered


@dataclass(frozen=True, slots=True)
class _NoSummarizer:
    """No auxiliary model answers for compression; *provider* is the configured one."""

    provider: str


def _resolve_summarizer(agent: Any) -> _Summarizer | _NoSummarizer:
    from agent.auxiliary_client import (
        _resolve_task_provider_model, _try_configured_fallback_for_unavailable_client, get_text_auxiliary_client,
    )
    try:
        provider, *_ = _resolve_task_provider_model("compression")
    except Exception:  # health: allow BLE001 -- the provider only names the summariser; the client lookup below decides
        provider = ""
    client, model = get_text_auxiliary_client("compression", main_runtime=agent._current_main_runtime())
    if client is not None and model:
        return _Summarizer(client, model, provider)
    client, model, label = _try_configured_fallback_for_unavailable_client("compression", provider)
    if client is None or not model:
        return _NoSummarizer(provider)
    if "(" in label and label.endswith(")"):
        provider = label.rsplit("(", 1)[1][:-1]
    return _Summarizer(client, model, provider)


def _report_no_summarizer(agent: Any, provider: str) -> None:
    if provider and provider != "auto":
        msg = (
            f"⚠ Configured auxiliary compression provider '{provider}' is unavailable, "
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


def _summarizer_window(agent: Any, summarizer: _Summarizer, base_url: str, main_window: int) -> int:
    """The summariser's context window, resolved with its own provider so provider-specific paths (Bedrock table,
    OpenRouter API) hit the correct client, not the main model's."""
    from agent.model_metadata import get_model_context_length
    # client.api_key may be a callable (Entra bearer); the resolver only needs a key
    # for live catalogue probes, so pass "" rather than mint a JWT for a lookup.
    raw_key = summarizer.client.api_key
    api_key = "" if (callable(raw_key) and not isinstance(raw_key, str)) else str(raw_key or "")
    provider = summarizer.provider if summarizer.provider and summarizer.provider != "auto" else agent.provider
    configured = _configured_compression_context_length(agent)
    if configured is None and _aux_inherits_main_route(agent, summarizer.model, base_url):
        # Same model on the same route: reuse the main model's already-resolved window (which honours
        # model.context_length / provider pins). Re-resolving from scratch lost the pin and auto-lowered
        # the session threshold to a catch-all catalog value (#89500, #45519).
        return main_window
    return get_model_context_length(
        summarizer.model, base_url=base_url, api_key=api_key, config_context_length=configured,
        provider=provider, custom_providers=_configured_custom_providers(agent),
    )


def _fit_trigger_to_summarizer(agent: Any, summarizer: _Summarizer, plan: RouteCompactionPlan) -> None:
    """Refuse a summariser below the minimum window (``ValueError``), lower the trigger to one below it, and
    withdraw the notice of an earlier lowering once the summariser fits again."""
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
    base_url = str(summarizer.client.base_url)
    window = _summarizer_window(agent, summarizer, base_url, plan.context_window)
    if window and window < MINIMUM_CONTEXT_LENGTH:
        raise ValueError(
            f"Auxiliary compression model {summarizer.model} has a context "
            f"window of {window:,} tokens, which is below the "
            f"minimum {MINIMUM_CONTEXT_LENGTH:,} required by Hermes "
            f"Agent.  Choose a compression model with at least "
            f"{MINIMUM_CONTEXT_LENGTH // 1000}K context (set "
            f"auxiliary.compression.model in config.yaml), or set "
            f"auxiliary.compression.context_length to override the "
            f"detected value if it is wrong."
        )
    if aux_window_below_trigger(agent, window, plan=plan):
        _lower_threshold_to_aux_context(
            agent, aux_model=summarizer.model, aux_context=window, aux_provider=summarizer.provider,
            aux_base_url=base_url,
        )
    elif agent._last_feasibility_notice is not None:
        # A stale "auto-lowered" notice must not be replayed (``replay_compression_warning``) for a session that
        # is no longer clamped (#114707).
        agent._last_feasibility_notice = None
        agent._compression_warning = None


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
        match _resolve_summarizer(agent):
            case _NoSummarizer(provider):
                _report_no_summarizer(agent, provider)
            case _Summarizer() as summarizer:
                _fit_trigger_to_summarizer(agent, summarizer, plan)
            case unreachable:
                assert_never(unreachable)
    except ValueError:
        # Hard rejections (aux below minimum context) must propagate so the session refuses to start.
        raise
    except Exception as exc:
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

