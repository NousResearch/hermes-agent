"""Read-only gateway introspection commands: /status, /context, /usage, /agents, /insights, /topup.
Bound onto ``GatewayRunner`` through ``GatewaySlashCommandsMixin``."""

from __future__ import annotations

import logging
import asyncio
import enum
import hashlib
import json
import os
import re
import time
from typing import TYPE_CHECKING, Any

from agent.account_usage import fetch_account_usage, render_account_usage_lines
from agent.i18n import t
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.slash_access import is_private_chat, policy_for_runner_source
from gateway.session_transcript import TranscriptReadError
from hermes_cli.status_report import STATUS_STAMP, build_status_fields
from persistence.core.errors import FenceStale

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from gateway.session import SessionSource

# Log-record parity with gateway/run.py and the origin module.
logger = logging.getLogger("gateway.run")

_LIST_CAP = 12  # /agents shows at most this many rows per section


def _recorded_wait(admissions, session_id: str):
    """The first recorded network wait among the conversation's started or unknown admissions, else ``None``."""
    for record in admissions.list(session_id=session_id):
        if record.status in ("started", "unknown"):
            wait = admissions.wait(admission_id=record.admission_id)
            if wait is not None:
                return wait
    return None


def _clean_str(value: Any) -> str:
    """Strip and return a non-empty string value, or empty string."""
    return value.strip() if isinstance(value, str) and value.strip() else ""


def _int_value(value: Any) -> int:
    """Safely coerce to int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _n(obj, attr: str):
    return getattr(obj, attr, 0) or 0


def _fmt(n) -> str:
    return f"{n:,}"


def _pct(used, total) -> float:  # clamped occupancy percentage; 0 for an unknown window
    return min(100, used / total * 100) if total else 0


def _clip(text: str, limit: int) -> str:
    return text[: limit - 3] + "..." if len(text) > limit else text


def _transcript_estimate(history) -> tuple[int, int]:
    """``(approx_tokens, message_count)`` over the user/assistant messages of a transcript."""
    from agent.model_metadata import estimate_messages_tokens_rough
    msgs = [m for m in history if m.get("role") in {"user", "assistant"} and m.get("content")]
    return estimate_messages_tokens_rough(msgs), len(msgs)


def _lookup_failure_reply(result) -> str | None:
    """The one /billing verdict for a billing lookup (credits view or subscription state): an outage →
    retry, a refused/missing credential → sign in again, else None (render the result). ``None`` is a
    crash inside the lookup, which is not a logout."""
    from hermes_cli.nous_billing import BillingLookupFailure
    if result is None or result.failure is BillingLookupFailure.RETRYABLE:
        return t("gateway.topup.billing_unreachable")
    return None if result.logged_in else t("gateway.credits.not_logged_in")


async def _quiet(call, default=None):
    """Await ``call()`` fail-open: any exception (sync or in the awaitable) yields *default*."""
    try:
        return await call()
    except Exception:
        return default


# English source for the transcript-read-failure reply; callers render ``history_unreadable()``
# (``gateway.shared.history_unreadable``) so the active language applies.
HISTORY_UNREADABLE = ("⚠️ I can't read this conversation's history right now (your earlier messages "
                      "exist but cannot be loaded). Run `hermes doctor --fix` on the host, or use /new "
                      "to start fresh.")


def history_unreadable() -> str:
    return t("gateway.shared.history_unreadable")


def _quiet_sync(call, default=None):
    """Sync twin of ``_quiet``."""
    try:
        return call()
    except Exception:
        return default


class _AccountView(enum.Enum):
    """How much account detail a reply may carry under ``privacy.private_account_usage``."""

    OPEN = "open"            # setting off: everything, as before
    OWNER = "owner"          # setting on, owner's private chat: everything, missing data said so
    WITHHELD = "withheld"    # setting on, anywhere else: session stats only plus a DM invite


# The session-row fields /status reads: the route fallback, the token total and the title.
_STATUS_ROW_FIELDS = ("model", "billing_provider", "title", "input_tokens", "output_tokens", "cache_read_tokens",
                      "cache_write_tokens", "reasoning_tokens", "model_config")


def _route_usage_row(usage) -> dict:
    """A ``RouteUsage`` as the persisted-route dict /status and /usage read."""
    return {"model": usage.route.model, "billing_provider": usage.route.billing_provider,
            "billing_base_url": usage.route.billing_base_url, "billing_mode": usage.route.billing_mode,
            "api_call_count": usage.api_call_count}


def _row_runtime_for_model(session_row: dict[str, Any], model_name: str) -> tuple[str, str]:
    """``(provider, base_url)`` a NULL ``billing_provider`` can borrow from the row's runtime.

    ``model_config`` may hold a ``gateway_runtime`` route (dict, or the JSON text older rows
    wrote). It is only borrowed for the model it belongs to: the first accounted call rewrites the
    model column to whatever served it — a turn-scoped fallback included — without touching
    ``model_config``, so a route stamped with another model must not be attached to this one
    (``persistence/gateway/routing.py``, ``resume_route``). A legacy runtime from before the model
    stamp pairs with the column it was written under (kept as ``_recorded_model`` when
    ``_routes_for_default`` rewrites the row), or with the saved pick when that column was empty;
    a route whose associated model is empty or differs from the displayed model is not borrowed.
    Anything unparsable reads as absent.
    """
    raw = session_row.get("model_config")
    if not raw:
        return "", ""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return "", ""
    runtime = raw.get("gateway_runtime") if isinstance(raw, dict) else None
    if not isinstance(runtime, dict) or not _clean_str(runtime.get("provider")):
        return "", ""
    runtime_model = _clean_str(runtime.get("model"))
    if not runtime_model:
        column = (session_row["_recorded_model"] if "_recorded_model" in session_row
                  else session_row.get("model"))
        runtime_model = _clean_str(column) or _clean_str(raw.get("model"))
    if not runtime_model or runtime_model != _clean_str(model_name):
        return "", ""
    return _clean_str(runtime.get("provider")), _clean_str(runtime.get("base_url"))


def _status_model_route(
    status_agent, active_override: dict, persisted_route: dict, session_row: dict, session_entry
):
    """``(model, provider, context_used, context_total, route)`` for /status.

    Order: live/cached agent route -> active session override -> persisted recent route ->
    SessionDB row -> gateway config (only loaded when something is still missing). ``route`` carries
    the ``provider`` / ``base_url`` / ``api_key`` of the winning source only, so a later context-window
    lookup queries the endpoint that serves the displayed model (never a losing route's endpoint);
    a winner without a ``base_url`` leaves the lookup on the default runtime route.
    """
    from gateway.run import _AGENT_PENDING_SENTINEL, _load_gateway_config, _resolve_gateway_model
    context_used = context_total = 0
    routes: list[tuple[str, str, dict]] = []
    if status_agent is not None and status_agent is not _AGENT_PENDING_SENTINEL:
        routes.append((_clean_str(getattr(status_agent, "model", "")),
                       _clean_str(getattr(status_agent, "provider", "")),
                       {"base_url": _clean_str(getattr(status_agent, "base_url", "")),
                        "api_key": _clean_str(getattr(status_agent, "api_key", ""))}))
        ctx = getattr(status_agent, "context_compressor", None)
        if ctx is not None:
            context_used = max(0, _int_value(getattr(ctx, "last_prompt_tokens", 0)))
            context_total = _int_value(getattr(ctx, "context_length", 0))
    routes.append((_clean_str(active_override.get("model")),
                   _clean_str(active_override.get("provider")),
                   {"base_url": _clean_str(active_override.get("base_url")),
                    "api_key": _clean_str(active_override.get("api_key"))}))
    routes.append((_clean_str(persisted_route.get("model")),
                   _clean_str(persisted_route.get("billing_provider")), {}))
    row_route = (_clean_str(session_row.get("model")), _clean_str(session_row.get("billing_provider")), {})
    # First fully-resolved (model AND provider) route wins; the SessionDB row is used even if partial.
    model_name, provider_name, route = next((r for r in routes if r[0] and r[1]), row_route)
    if not provider_name:
        # An already-persisted row can lack ``billing_provider`` (older or incomplete accounting
        # rows); the session's saved ``gateway_runtime`` is then the remaining record of its
        # route, and it beats a config default that may have moved since. Only for the model it
        # belongs to — see _row_runtime_for_model.
        runtime_provider, runtime_base_url = _row_runtime_for_model(session_row, model_name)
        if runtime_provider:
            provider_name = runtime_provider
            if runtime_base_url:
                route = {**route, "base_url": runtime_base_url}
    context_used = context_used or _int_value(getattr(session_entry, "last_prompt_tokens", 0))
    user_config: dict[str, Any] = {}
    if not model_name or not provider_name:
        user_config = _quiet_sync(_load_gateway_config, {})
    model_cfg = user_config.get("model", {}) if isinstance(user_config, dict) else {}
    model_cfg = model_cfg if isinstance(model_cfg, dict) else {}
    model_name = model_name or _resolve_gateway_model(user_config)
    provider_name = provider_name or _clean_str(model_cfg.get("provider"))
    # No raw ``model.context_length`` pin here: the resolver applies it only while the displayed
    # route still matches the configured one (a session /model switch must not inherit it).
    return model_name, provider_name, context_used, context_total, {"provider": provider_name, **route}


def _routes_for_default(default_route: tuple[str, str], persisted_route: dict, session_row: dict):
    """``(persisted_route, session_row)`` with any recorded route that disagrees with the chat's
    default ``(model, provider)`` replaced by that default (#130572). A recorded route agrees when
    the model matches and so does the provider (when the default names one)."""
    model, provider = default_route
    if not model:
        return persisted_route, session_row

    def _agrees(row_model, row_provider) -> bool:
        return _clean_str(row_model) == model and (not provider or _clean_str(row_provider) == provider)

    if not _agrees(persisted_route.get("model"), persisted_route.get("billing_provider")):
        persisted_route = {}
    if not _agrees(session_row.get("model"), session_row.get("billing_provider")):
        # Keep the column model the row was written under: a legacy ``gateway_runtime`` without
        # its own model stamp pairs with it (``resume_route``), so the borrow can still tell
        # whose provider it would be attaching to the rewritten default model.
        session_row = {**session_row, "model": model, "billing_provider": provider,
                       "_recorded_model": _clean_str(session_row.get("model"))}
    return persisted_route, session_row


def _fallback_suffix(agent, shown_model: str) -> str:
    """`` — fallback for `primary` `` when *agent* runs *shown_model* on a provider fallback (#133993).

    ``/model`` reports the configured/session route, so without the label a turn-scoped fallback
    makes /status and /usage name a model the user never picked. ``_provider_fallback_active``, not
    ``_fallback_activated``: a planned route change (a voice-note turn) sets the latter too. A
    same-model fallback on another provider names the primary's provider."""
    if getattr(agent, "_provider_fallback_active", False) is not True:
        return ""
    if _clean_str(getattr(agent, "model", "")) != shown_model:
        return ""
    rt = getattr(agent, "_primary_runtime", None) or {}
    primary, primary_provider = _clean_str(rt.get("model")), _clean_str(rt.get("provider"))
    if primary == shown_model and primary_provider:
        primary = f"{primary} ({primary_provider})"
    return t("gateway.shared.fallback_model_suffix", primary=primary) if primary else ""


def _context_compressor_lines(agent, ctx, used: int) -> list[str]:
    """/context full view: auto-compression threshold/headroom, compression count + last savings,
    and cumulative throughput (labelled as throughput, NOT context size)."""
    lines: list[str] = []
    from agent.context_breakdown import context_display_source
    mark = "~" if context_display_source(ctx) != "provider_usage" else ""
    threshold = _n(ctx, "threshold_tokens")
    threshold_pct = f"{_n(ctx, 'threshold_percent') * 100:.0f}"
    if threshold > 0:
        if used >= threshold:
            lines.append(t("gateway.context.over_threshold", threshold=_fmt(threshold),
                           threshold_pct=threshold_pct))
        else:
            lines.append(t("gateway.context.threshold", threshold=_fmt(threshold),
                           threshold_pct=threshold_pct, to_go=mark + _fmt(threshold - used)))
    compressions = _n(ctx, "compression_count")
    lines.append(t("gateway.context.compressions", count=compressions))
    savings = getattr(ctx, "_last_compression_savings_pct", None) if compressions else None
    if savings is not None:
        lines.append(t("gateway.context.last_savings", savings=f"{savings:.0f}"))
    lines += [
        "",
        t("gateway.context.totals_header", calls=_n(agent, "session_api_calls")),
        t("gateway.context.totals_line",
          input=_fmt(_n(agent, "session_input_tokens")),
          output=_fmt(_n(agent, "session_output_tokens")),
          reasoning=_fmt(_n(agent, "session_reasoning_tokens"))),
        t("gateway.context.total_billed", total=_fmt(_n(agent, "session_total_tokens"))),
        t("gateway.context.throughput_note"),
    ]
    return lines


def _agents_delegation_lines(d: dict) -> list[str]:
    """/agents rows for one background delegation. Live per-child activity comes from the
    registry's progress sampler: api calls, current tool, seconds since last activity."""
    goal = _clip(" ".join(str(d.get("goal") or "").split()), 70)
    status = d.get("status", "?")
    row = f"- `{d.get('delegation_id', '?')}` · {status}"
    quiet = d.get("stalled_after_quiet_seconds")
    if status == "stalling" and quiet is not None:
        row += t("gateway.agents.no_progress", seconds=f"{quiet:.0f}")
    elif status != "stalling" and d.get("seconds_since_progress", 0) >= 60:
        row += t("gateway.agents.quiet_for", seconds=f"{d['seconds_since_progress']:.0f}")
    if goal:
        row += f" · {goal}"
    lines = [row]
    for i, child in enumerate(d.get("children_activity") or []):
        if not isinstance(child, dict):
            continue
        tool = child.get("current_tool")
        doing = f"`{tool}`" if tool else t("gateway.agents.between_turns")
        part = t("gateway.agents.child_row", index=i + 1, calls=child.get("api_calls", "?"), doing=doing)
        idle = child.get("seconds_since_activity")
        lines.append(part + (t("gateway.agents.active_ago", seconds=f"{idle:.0f}") if idle is not None else ""))
    return lines


def _usage_agent_stats_lines(agent, *, include_rate_limits: bool = True) -> list[str]:
    """/usage session block for a live agent: rate limits, token breakdown (matches the CLI),
    context window and compression count. *include_rate_limits* False drops the provider's cached
    account rate-limit line (account detail ``privacy.private_account_usage`` withholds)."""
    lines: list[str] = []
    rl_state = agent.get_rate_limit_state() if include_rate_limits else None
    if rl_state and rl_state.has_data:
        from agent.rate_limit_tracker import format_rate_limit_compact
        lines += [t("gateway.usage.rate_limits", state=format_rate_limit_compact(rl_state)), ""]
    lines += [
        t("gateway.usage.header_session"),
        t("gateway.usage.label_model", model=agent.model) + _fallback_suffix(agent, _clean_str(agent.model)),
        t("gateway.usage.label_input_tokens", count=_fmt(_n(agent, "session_input_tokens"))),
        t("gateway.usage.label_output_tokens", count=_fmt(_n(agent, "session_output_tokens"))),
        t("gateway.usage.label_total", count=_fmt(agent.session_total_tokens)),
        t("gateway.usage.label_api_calls", count=agent.session_api_calls),
    ]
    ctx = agent.context_compressor
    if ctx.last_prompt_tokens > 0:
        pct = _pct(ctx.last_prompt_tokens, ctx.context_length)
        from agent.context_breakdown import context_display_source
        from agent.context_pin import agent_context_suffix
        mark = "~" if context_display_source(ctx) != "provider_usage" else ""
        lines.append(t("gateway.usage.label_context", used=mark + _fmt(ctx.last_prompt_tokens),
                       total=_fmt(ctx.context_length), pct=f"{mark}{pct:.0f}") + agent_context_suffix(agent))
    if ctx.compression_count:
        lines.append(t("gateway.usage.label_compressions", count=ctx.compression_count))
    from agent.prompt_cache_clock import render_prompt_cache_state
    from gateway.session_usage import safe_warm_until
    if state := render_prompt_cache_state(safe_warm_until(agent)):
        lines.append(t("gateway.usage.label_prompt_cache", state=state))
    return lines


def _capped_rows(items: list, render) -> list[str]:
    """Render up to ``_LIST_CAP`` items via *render* (list of lines each) plus an overflow line."""
    lines: list[str] = []
    for item in items[:_LIST_CAP]:
        lines.extend(render(item))
    if len(items) > _LIST_CAP:
        lines.append(t("gateway.agents.more", count=len(items) - _LIST_CAP))
    return lines


class GatewayStatusCommandsMixin:
    """Read-only gateway introspection commands: /status, /context, /usage, /agents, /insights, /topup."""

    if TYPE_CHECKING:
        def _profile_scope_for_source(self, source: SessionSource) -> AbstractContextManager: ...

    async def _handle_status_command(self, event: MessageEvent) -> str:
        """Handle /status command. A caller granted ``status-egress`` without ``status`` gets only the
        egress proxy status (what /egress showed), never the session's status."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        source = event.source
        if self._check_slash_access(source, "status") and not self._check_slash_access(source, "status-egress"):
            return await asyncio.to_thread(self._egress_status_text, source)
        session_entry = await self.async_session_store.get_or_create_session(source)
        session_key = session_entry.session_key
        # Keep the sentinel distinct: a starting/pending run is not a usable agent for
        # model/context display, but it still occupies the session slot.
        agent = self._running_agents.get(session_key)
        is_running = agent is not None and agent is not _AGENT_PENDING_SENTINEL
        # Pending /queue follow-ups (slot + overflow).
        adapter = self.adapters.get(source.platform) if source else None
        queue_depth = self._queue_depth(session_key, adapter=adapter)
        title, session_row, db_total_tokens, persisted_route = await self._status_session_db_facts(
            session_entry.session_id
        )
        # Prefer the live or cached agent (actual runtime route + context compressor); fall back
        # to an active /model override, then SessionDB metadata + last_prompt_tokens so /status
        # stays useful between turns. Rehydrate first so this precedence survives gateway restarts.
        status_agent = agent if is_running else self._cached_agent_for(session_key)
        self._rehydrate_session_model_override(session_key)
        active_override = self._session_model_override(session_key) or {}
        if (status_agent is None or status_agent is _AGENT_PENDING_SENTINEL) and not active_override.get("model"):
            # Nothing resident and no /model pin: the next turn runs the channel/config default, so a
            # SessionDB route recorded under an older default is history, not the current model.
            default_route = await asyncio.to_thread(self._status_next_turn_route, source, session_key)
            persisted_route, session_row = _routes_for_default(default_route, persisted_route, session_row)
        model_name, provider_name, context_used, context_total, route = _status_model_route(
            status_agent, active_override, persisted_route, session_row, session_entry
        )
        if not context_total and model_name:
            # Same resolver /context uses (off-loop: it can probe /models). A window the resolver only
            # invented (unknown model → DEFAULT_FALLBACK_CONTEXT) stays hidden rather than being shown
            # as a real limit; the occupancy-only line below is honest for that case.
            resolved = await self._resolve_route_context(source, model_name, route)
            if resolved is not None and resolved.context_source != "default":
                context_total = _int_value(resolved.context_length)

        fields = build_status_fields(
            session_entry.session_id, None, session_row, title=title, model=model_name, provider=provider_name,
            created=session_entry.created_at, last_activity=session_entry.updated_at,
            tokens=db_total_tokens, agent_running=is_running,
        )
        lines = [t("gateway.status.header"), "",
                 t("gateway.status.session_id", session_id=fields["session_id"])]
        if fields["title"]:
            lines.append(t("gateway.status.title", title=fields["title"]))
        lines += [t("gateway.status.created", timestamp=fields["created"]),
                  t("gateway.status.last_activity", timestamp=fields["last_activity"])]
        fallback = _fallback_suffix(status_agent, fields["model"])
        if fields["model"] and fields["provider"]:
            lines.append(t("gateway.status.model_provider", model=fields["model"], provider=fields["provider"]) + fallback)
        elif fields["model"]:
            lines.append(t("gateway.status.model", model=fields["model"]) + fallback)
        from agent.context_breakdown import context_display_source
        mark = "~" if context_display_source(getattr(status_agent, "context_compressor", None)) != "provider_usage" else ""
        if context_total:
            pct = min(100, round((context_used / context_total) * 100))
            from agent.context_pin import agent_context_suffix  # (pinned) / (fallback) for the agent's own window
            compressor_total = _n(getattr(status_agent, "context_compressor", None), "context_length")
            suffix = agent_context_suffix(status_agent) if compressor_total and compressor_total == context_total else ""
            lines.append(t("gateway.status.context", used=mark + _fmt(context_used), total=_fmt(context_total),
                           pct=f"{mark}{pct}") + suffix)
        elif context_used:
            lines.append(t("gateway.status.context_used", used=mark + _fmt(context_used)))
        state = t("gateway.status.state_yes") if fields["agent_running"] else t("gateway.status.state_no")
        lines += [t("gateway.status.tokens", tokens=fields["tokens"]),
                  t("gateway.status.agent_running", state=state)]
        if queue_depth:
            lines.append(t("gateway.status.queued", count=queue_depth))
        if source.platform == Platform.TELEGRAM:  # the only platform whose turns record a network wait
            lines += await asyncio.to_thread(self._status_wait_lines, session_entry.session_id)
        if source.platform == Platform.MATRIX:
            scope = getattr(self.adapters.get(Platform.MATRIX), "_matrix_session_scope",
                            os.getenv("MATRIX_SESSION_SCOPE", "auto"))
            lines += [
                "",
                t("gateway.status.matrix_scope_header"),
                t("gateway.status.matrix_scope_room", room=source.chat_name or source.chat_id),
                t("gateway.status.matrix_scope_room_id", room_id=source.chat_id),
                t("gateway.status.matrix_scope_thread", thread_id=source.thread_id or t("gateway.shared.none_value")),
                t("gateway.status.matrix_scope_mode", scope=scope),
                t("gateway.status.matrix_scope_key",
                  session_key=self._redact_matrix_session_key(session_key)),
            ]
        lines += ["", t("gateway.status.platforms", platforms=', '.join(p.value for p in self.adapters))]
        lines += await asyncio.to_thread(self._status_account_usage_lines, source, fields["provider"])
        lines += await asyncio.to_thread(self._status_egress_lines, source)
        return "\n".join(lines)

    def _status_wait_lines(self, session_id) -> list[str]:
        """A recorded wait is historical evidence, not a live connectivity check."""
        from gateway.session_authorities import active_authority
        from gateway.session_persistence import authority_persistence
        authority = active_authority(self)
        if authority is None or not session_id:
            return []
        try:
            wait = _recorded_wait(authority_persistence(authority).admissions, authority.logical_owner(session_id))
        except Exception as exc:  # health: allow BLE001 -- /status is fail-open; the log is the only sign the read failed
            level = logging.DEBUG if isinstance(exc, FenceStale) else logging.WARNING
            logger.log(level, "status: network wait evidence unreadable", exc_info=True)
            return []
        if wait is None:
            return []
        def stamp(value):
            try:
                return time.strftime(STATUS_STAMP, time.localtime(value))
            except (OSError, OverflowError, ValueError):  # a finite deadline can still be past localtime's range
                return "?"
        since = stamp(wait.first_observed_at)
        if wait.claim_status == "started":
            return [t("gateway.status.network_wait", since=since, deadline=stamp(wait.deadline_at))]
        return [t("gateway.status.network_wait_interrupted", since=since)]

    def _declares_usage_policy(self, source, provider: str) -> bool:
        """Whether *provider*'s profile, as the owning profile resolves it, declares an
        ``account_usage_policy()``. Fail-open: False keeps the built-in /usage path."""
        from agent.account_usage import declared_account_usage_policy
        try:
            with self._profile_scope_for_source(source):
                return declared_account_usage_policy(provider) is not None
        except Exception:  # health: allow BLE001 -- an unresolvable profile keeps the built-in /usage path
            logger.debug("usage policy lookup failed", exc_info=True)
            return False

    def _status_account_usage_lines(self, source, provider: str) -> list[str]:
        """The provider's account usage when its ``account_usage_policy()`` sets ``show_in_status``,
        read under the owning profile (its plugins and login). Fail-open: never breaks /status."""
        if not provider or self._account_usage_view(source) is _AccountView.WITHHELD:
            return []
        from hermes_cli.status_report import account_usage_status_lines
        try:
            with self._profile_scope_for_source(source):
                return account_usage_status_lines(provider)
        except Exception:  # health: allow BLE001 -- optional /status section; a provider failure stays out of /status
            logger.debug("status account usage section failed", exc_info=True)
            return []

    def _status_egress_lines(self, source) -> list[str]:
        """What /egress shows, under the owning profile (slash dispatch does not bind it on a
        multiplexed runner); empty when that profile never set the egress proxy up or the caller
        lacks the ``status-egress`` permission."""
        from hermes_cli.status_report import egress_status_lines
        if self._check_slash_access(source, "status-egress"):
            return []
        try:
            with self._profile_scope_for_source(source):
                return egress_status_lines()
        except Exception:
            logger.debug("/status egress section failed", exc_info=True)
            return []

    def _egress_status_text(self, source) -> str:
        """The egress proxy status under the owning profile: /status's answer to a caller admitted by
        ``status-egress`` alone (what /egress showed)."""
        from hermes_cli.proxy_cli import format_status_text
        with self._profile_scope_for_source(source):
            return format_status_text()

    def _status_next_turn_route(self, source, session_key) -> tuple[str, str]:
        """``(model, provider)`` the next turn resolves for this session, from the turn's own resolver
        (``_resolve_session_agent_runtime``: a LOCAL session's frozen launch policy, channel_overrides
        incl. provider-only ones, then the profile's config) inside the owning profile's scope, which
        slash dispatch does not bind on a multiplexed runner. ``("", "")`` when it cannot resolve: the
        recorded route is then left as is rather than replaced by a guess."""
        try:
            with self._profile_scope_for_source(source):
                # record_notice=False: the runner's fallback notice is another turn's one-shot slot.
                model, runtime = self._resolve_session_agent_runtime(
                    source=source, session_key=session_key, fallback=False, record_notice=False)
        except Exception:  # health: allow BLE001 -- /status is fail-open; the turn reports the error
            logger.debug("/status could not resolve the next turn's route", exc_info=True)
            return "", ""
        # The agent records its runtime provider as the usage row's billing_provider.
        return _clean_str(model), _clean_str(runtime.get("provider"))

    async def _status_session_db_facts(self, session_id: str):
        """``(title, session_row, db_total_tokens, persisted_route)`` for /status; each fail-open.

        Token totals come from the SQLite session DB, not SessionStore: run_agent.py persists per-turn
        token deltas into sessions_db, never into SessionEntry (its total_tokens is always 0).
        """
        store = self.persistence
        if store is None:
            return None, {}, 0, {}
        title = await _quiet(lambda: store.aio.sessions.get_title(session_id))
        row = await _quiet(lambda: store.aio.sessions.get(session_id))
        session_row = ({field: getattr(row, field, None) for field in _STATUS_ROW_FIELDS}
                      if row is not None else {})
        db_total_tokens = sum(
            _int_value(session_row.get(k))
            for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")
        )
        route = await _quiet(lambda: store.aio.usage.recent_route(session_id))
        return title, session_row, db_total_tokens, _route_usage_row(route) if route is not None else {}

    @staticmethod
    def _redact_matrix_session_key(session_key: str) -> str:
        """Return a stable Matrix session-key fingerprint for shared room status."""
        digest = hashlib.sha256(str(session_key or "").encode("utf-8")).hexdigest()[:12]
        return f"sha256:{digest}"

    async def _handle_context_command(self, event: MessageEvent) -> str:
        """Handle /context — the deep context-window view (/status has the one-line summary).

        Gauge, auto-compression threshold/headroom, compression count + last savings, and cumulative
        throughput (labelled as throughput, NOT context size). Resolution: running agent -> cached
        agent -> SessionStore/SessionDB metadata -> transcript estimate. ``all`` adds listings.
        """
        source = event.source
        session_entry = await self.async_session_store.get_or_create_session(source)
        expanded = event.get_command_args().strip().lower() in {"all", "full", "details"}
        # Running agent first (mid-turn), then cached agent (between turns).
        agent = self._resident_agent_for(self._session_key_for_source(source)) or None
        ctx = getattr(agent, "context_compressor", None) if agent else None
        used, context_length, model_name, window_suffix = await self._resolve_context_figures(
            agent, ctx, session_entry, source
        )
        from agent.context_breakdown import context_display_source
        mark = "~" if context_display_source(ctx) != "provider_usage" else ""
        # Gauge path: preserve the provenance of the selected occupancy figure.
        if used > 0 and context_length > 0:
            pct = _pct(used, context_length)
            filled = round(pct / 100 * 24)
            lines = [
                t("gateway.context.header"), "",
                t("gateway.context.model", model=model_name or "?"),
                t("gateway.context.window", total=_fmt(context_length)) + window_suffix,
                t("gateway.context.in_use", used=mark + _fmt(used), total=_fmt(context_length), pct=f"{mark}{pct:.0f}"),
                t("gateway.context.bar", bar="█" * max(0, filled) + "░" * max(0, 24 - filled)),
                t("gateway.context.headroom", headroom=mark + _fmt(max(0, context_length - used))),
                "",
            ]
            # Full view — compression / throughput need the live agent.
            lines += _context_compressor_lines(agent, ctx, used) if ctx is not None else [
                t("gateway.context.detail_after_first")]
            # Per-category estimated breakdown (+ optional expanded listings). Same chars/4 engine
            # the desktop popover and /usage use; plain text (monospace isn't guaranteed on
            # messaging platforms). Fail-open: rendering errors never break /context.
            breakdown = await asyncio.to_thread(self._context_breakdown_block, agent, source, expanded) if agent else []
            return "\n".join(lines + ([""] + breakdown if breakdown else []))
        # Last resort: rough estimate from transcript
        try:
            history = await self.async_session_store.load_transcript(session_entry.session_id)
        except TranscriptReadError:
            return history_unreadable()
        if not history:
            return t("gateway.context.no_data")
        approx, count = _transcript_estimate(history)
        return "\n".join([
            t("gateway.context.header"), "",
            t("gateway.context.estimated", count=_fmt(approx), messages=count),
            t("gateway.context.detail_after_first"),
        ])

    async def _resolve_context_figures(self, agent, ctx, session_entry, source):
        """``(used, context_length, model_name, window_suffix)`` for /context: used = compressor -> SessionStore;
        model = agent -> SessionDB row; window = compressor -> gateway model route -> model metadata. The suffix
        is `` (pinned)`` / `` (fallback)`` from whichever source supplied the window."""
        from agent.context_pin import agent_context_suffix, context_window_suffix
        used = max(0, _n(ctx, "last_prompt_tokens")) or max(0, _int_value(getattr(session_entry, "last_prompt_tokens", 0)))
        context_length = _n(ctx, "context_length")
        suffix = agent_context_suffix(agent) if context_length else ""
        model_name = _clean_str(getattr(agent, "model", "")) if agent is not None else ""
        if not model_name and (store := self.persistence) is not None:
            row = await _quiet(lambda: store.aio.sessions.get(session_entry.session_id))
            model_name = _clean_str(row.model or "") if row is not None else ""
        if not context_length:
            resolved = await self._resolve_route_context(source, model_name)
            if resolved is not None:
                model_name = model_name or resolved.model
                context_length = _int_value(resolved.context_length)
                suffix = {"config": " (pinned)", "default": " (fallback)"}.get(resolved.context_source, "")
        if not context_length and model_name:
            from agent.model_metadata import get_model_context_length
            context_length = _int_value(
                await _quiet(lambda: asyncio.to_thread(get_model_context_length, model_name))
            )
            suffix = context_window_suffix(context_length, None, model=model_name)
        return used, context_length, model_name, suffix

    async def _resolve_route_context(self, source, model_name: str, route: dict | None = None):
        """``_resolve_gateway_model_context`` for a non-resident session, run off the event loop inside
        the profile serving ``source`` (multiplex). Fail-open: None on any error."""
        from gateway.run import _profile_runtime_scope, _resolve_gateway_model_context

        def _resolve():
            if getattr(getattr(self, "config", None), "multiplex_profiles", False):
                with _profile_runtime_scope(self._resolve_profile_home_for_source(source)):
                    return _resolve_gateway_model_context(model_name or None, route)
            return _resolve_gateway_model_context(model_name or None, route)
        return await _quiet(lambda: asyncio.to_thread(_resolve))

    async def _handle_agents_command(self, event: MessageEvent) -> str:
        """Handle /agents command - list active agents and running tasks."""
        from gateway.run import _AGENT_PENDING_SENTINEL
        from terminal_backends.process_registry import format_uptime_short, process_registry
        now = time.time()
        current_session_key = self._session_key_for_source(event.source)
        agent_rows: list[dict] = []
        for session_key, agent in (getattr(self, "_running_agents", {}) or {}).items():
            pending = agent is _AGENT_PENDING_SENTINEL
            _started_state = self._peek_session_state(session_key)
            agent_rows.append({
                "session_key": session_key,
                "elapsed": max(0, int(now - float((_started_state.turn.started_ts if _started_state else 0.0) or now))),
                "state": t("gateway.agents.state_starting") if pending else t("gateway.agents.state_running"),
                "session_id": "" if pending else str(getattr(agent, "session_id", "") or ""),
                "model": "" if pending else str(getattr(agent, "model", "") or ""),
            })
        agent_rows.sort(key=lambda row: row["elapsed"], reverse=True)
        procs = _quiet_sync(process_registry.list_sessions, [])
        running_processes = [p for p in procs if p.get("status") == "running"]
        background_tasks = [task for task in (getattr(self, "_background_tasks", set()) or set())
                            if hasattr(task, "done") and not task.done()]

        # Background (async) delegations — delegate_task(background=true).
        # Live per-child activity comes from the registry's progress sampler (#51690): api calls, current
        # tool, seconds since last activity.
        from agent.subagents.background import list_async_delegations
        delegations = [d for d in _quiet_sync(list_async_delegations, [])
                       if d.get("status") in ("running", "stalling", "finalizing")]

        def _agent_row(idx_row):
            idx, row = idx_row
            current = t("gateway.agents.this_chat") if row["session_key"] == current_session_key else ""
            sid = f" · `{row['session_id']}`" if row["session_id"] else ""
            model = f" · `{row['model']}`" if row["model"] else ""
            return [f"{idx}. `{row['session_key']}` · {row['state']} · "
                    f"{format_uptime_short(row['elapsed'])}{sid}{model}{current}"]

        def _proc_row(proc):
            cmd = _clip(" ".join(str(proc.get("command", "")).split()), 90)
            return [f"- `{proc.get('session_id', '?')}` · "
                    f"{format_uptime_short(int(proc.get('uptime_seconds', 0)))} · `{cmd}`"]

        lines = [t("gateway.agents.header"), "", t("gateway.agents.active_agents", count=len(agent_rows))]
        lines += _capped_rows(list(enumerate(agent_rows, 1)), _agent_row)
        lines += ["", t("gateway.agents.running_processes", count=len(running_processes))]
        lines += _capped_rows(running_processes, _proc_row)
        lines += ["", t("gateway.agents.async_jobs", count=len(background_tasks))]
        if delegations:
            lines += ["", t("gateway.agents.background_delegations", count=len(delegations))]
            lines += _capped_rows(delegations, _agents_delegation_lines)
        if not (agent_rows or running_processes or background_tasks or delegations):
            lines += ["", t("gateway.agents.none")]
        return "\n".join(lines)

    async def _handle_topup_command(self, event: MessageEvent) -> str:
        """Handle /topup -- show the Nous balance and hand off to the portal. Does NOT charge, confirm,
        or track payment (that happens in the browser; the next /topup shows the new balance)."""
        if (withheld := await self._billing_withheld_reply(event, "/topup")) is not None:
            return withheld
        from agent.account_usage_nous import build_credits_view
        view = await _quiet(lambda: asyncio.to_thread(build_credits_view, markdown=True))
        if (reply := _lookup_failure_reply(view)) is not None:
            return reply
        # Drop the helper's 📈 header; we print our own.
        lines = [t("gateway.topup.header")] + [ln for ln in view.balance_lines if not ln.lstrip().startswith("📈")]
        if view.identity_line:
            lines += ["", view.identity_line]
        if view.topup_url:
            lines += ["", t("gateway.topup.portal_link", url=view.topup_url), t("gateway.topup.hint")]
        return "\n".join(lines)

    async def _handle_billing_command(self, event: MessageEvent) -> str:
        """Handle /billing: bare and ``topup`` are /topup; ``upgrade`` links the plan page (a chat has no plan screen)."""
        sub = (event.get_command_args() or "").strip().lower()
        routes = {"": self._handle_topup_command, "topup": self._handle_topup_command,
                  "upgrade": self._billing_upgrade_reply}
        route = routes.get(sub)
        return t("gateway.topup.billing_usage") if route is None else await route(event)

    async def _billing_withheld_reply(self, event: MessageEvent, command: str) -> str | None:
        """The private-chat pointer to *command* when ``privacy.private_account_usage`` withholds the
        Nous balance and plan from this chat (shared, or a non-owner DM); None to show them. Fetches nothing."""
        view = await asyncio.to_thread(self._account_usage_view, getattr(event, "source", None))
        return t("gateway.usage.private_only", command=command) if view is _AccountView.WITHHELD else None

    async def _billing_upgrade_reply(self, event: MessageEvent) -> str:
        if (withheld := await self._billing_withheld_reply(event, "/billing upgrade")) is not None:
            return withheld
        from agent.subscription_view import build_subscription_state, subscription_manage_url
        state = await _quiet(lambda: asyncio.to_thread(build_subscription_state))
        if (reply := _lookup_failure_reply(state)) is not None:
            return reply
        if state.context == "team":  # team plans belong to the org; there is no personal plan to change
            org = state.org_name or t("cli.subscription.a_team_org")
            return "\n".join((t("cli.subscription.team_header"), t("gateway.topup.team_account", org=org),
                              t("cli.subscription.personal_note")))
        url = subscription_manage_url(state)
        return t("gateway.topup.upgrade_link", url=url) if url else t("gateway.credits.not_logged_in")

    def _context_breakdown_block(self, agent, source, expanded: bool) -> list[str]:
        """/context per-category block (plain text, chars/4 estimate, same engine as /usage).
        Runs in a thread; returns [] and never raises."""
        try:
            from agent.context_breakdown import compute_context_details, render_context_breakdown_lines
            try:
                payload = self._session_context_breakdown(agent, source)
            except TranscriptReadError:
                return [history_unreadable()]  # a read failure is not an empty transcript
            if not (payload.get("categories") or []):
                return []
            details = _quiet_sync(lambda: compute_context_details(agent), {"skills": [], "toolsets": []}) if expanded else None
            from agent.context_file_sources import context_file_sources_for_agent, render_context_file_lines
            file_lines = _quiet_sync(lambda: render_context_file_lines(context_file_sources_for_agent(agent)), [])
            return render_context_breakdown_lines(payload, details=details, grid=False) + ([""] + file_lines if file_lines else [])
        except Exception:
            return []

    def _session_context_breakdown(self, agent, source) -> dict:
        """Per-category context estimate (chars/4) for *agent* over the session transcript (sync).
        Raises ``TranscriptReadError`` (unreadable rows must not pass as an empty transcript)."""
        from agent.context_breakdown import compute_session_context_breakdown
        store = self.session_store
        try:
            history = store.load_transcript(store.get_or_create_session(source).session_id) or []
        except TranscriptReadError:
            raise
        except Exception:
            history = []
        return compute_session_context_breakdown(agent, history)

    def _context_breakdown_lines(self, agent, source) -> list[str]:
        """/usage per-category context breakdown (chars/4 estimate). Returns [] and never raises."""
        try:
            try:
                payload = self._session_context_breakdown(agent, source)
            except TranscriptReadError:
                return [history_unreadable()]
            categories = payload.get("categories") or []
            if not categories:
                return []
            total = payload.get("estimated_total") or 0
            out = [t("gateway.usage.breakdown_header")]
            for cat in categories:
                tokens = int(cat.get("tokens") or 0)
                if tokens <= 0:
                    continue
                cat_id = str(cat.get("id") or "")
                label = t(f"gateway.usage.breakdown_cat_{cat_id}")
                if label.endswith(f"breakdown_cat_{cat_id}"):  # missing key: t() echoes it back
                    label = str(cat.get("label") or cat_id)
                pct = round(tokens / total * 100) if total else 0
                out.append(t("gateway.usage.breakdown_line", label=label, count=_fmt(tokens), pct=f"~{pct}"))
            return out if len(out) > 1 else []
        except Exception:
            return []

    async def _handle_usage_command(self, event: MessageEvent) -> str:
        """Handle /usage -- token usage for the current session (live or cached agent) plus
        account/credit blocks; ``/usage reset [--force]`` redeems a banked Codex reset credit."""
        source = event.source
        session_key = self._session_key_for_source(source)
        raw_args = event.get_command_args().strip()
        args = [a.lower() for a in raw_args.split()] if raw_args else []
        wants_reset = bool(args) and args[0] == "reset"
        if args and not wants_reset:
            return t("gateway.usage.unknown_subcommand", args=raw_args)

        # Running agent first (mid-turn), then cached agent (between turns).
        agent = self._resident_agent_for(session_key)

        # Opt-in (privacy.private_account_usage): plan, spend and resets go only to the owner in a
        # private chat; elsewhere nothing account-side is fetched and the owner is invited to a DM.
        view = await asyncio.to_thread(self._account_usage_view, source)
        withheld = view is _AccountView.WITHHELD
        if withheld:
            if wants_reset:
                return t("gateway.usage.private_only", command="/usage")
            account_lines, credits_lines = [], [t("gateway.usage.private_only", command="/usage")]
        else:
            blocks = await self._usage_account_blocks(source, session_key, agent, args if wants_reset else None,
                                                      mark_unknown=view is _AccountView.OWNER)
            if isinstance(blocks, str):
                return blocks
            account_lines, credits_lines = blocks

        def _with_account_blocks(lines: list[str]) -> str:
            # Each block is preceded by a blank divider only when something precedes it.
            for block in (account_lines, credits_lines):
                if block:
                    if lines:
                        lines.append("")
                    lines.extend(block)
            return "\n".join(lines)
        if agent and hasattr(agent, "session_total_tokens") and agent.session_api_calls > 0:
            lines = _usage_agent_stats_lines(agent, include_rate_limits=not withheld)
            # Per-category breakdown (chars/4 estimate, same engine as the desktop popover): prompt
            # / tools / skills / memory off the live agent, conversation from the transcript.
            breakdown_lines = await asyncio.to_thread(self._context_breakdown_lines, agent, source)
            if breakdown_lines:
                lines += [""] + breakdown_lines
            return _with_account_blocks(lines)

        # No agent at all -- rough count from session history
        session_entry = await self.async_session_store.get_or_create_session(source)
        try:
            history = await self.async_session_store.load_transcript(session_entry.session_id)
        except TranscriptReadError:
            return history_unreadable()
        if history:
            approx, count = _transcript_estimate(history)
            return _with_account_blocks([
                t("gateway.usage.header_session_info"),
                t("gateway.usage.label_messages", count=count),
                t("gateway.usage.label_estimated_context", count=_fmt(approx)),
                t("gateway.usage.detailed_after_first"),
            ])
        if account_lines or credits_lines:
            return _with_account_blocks([])
        return t("gateway.usage.no_data")

    async def _usage_account_blocks(self, source, session_key, agent, reset_args, *, mark_unknown=False):
        """The /usage account blocks ``(account_lines, credits_lines)``, or the ``/usage reset`` reply
        (a str) when *reset_args* is given. *mark_unknown*: say so when the provider reports nothing."""
        # Provider/base_url/api_key for the account-usage fetch: live agent first, else persisted
        # billing data on the SessionDB row so `/usage` still returns account info between turns.
        provider, base_url, api_key = (
            getattr(agent, k, None) if agent else None for k in ("provider", "base_url", "api_key")
        )
        if not provider and getattr(self, "persistence", None) is not None:
            provider, base_url = await self._persisted_billing_route(source)
        if not provider:
            # Fresh or evicted session with no persisted route (e.g. /usage right after login): the
            # route its first turn resolves (``provider: auto`` is the saved login), so account limits
            # such as Codex subscription windows render from on-disk credentials (#15167).
            # The runner composes this from run_turn_prepare's mixin, which ty cannot see from here.
            _model, route = await _quiet(lambda: asyncio.to_thread(
                self._resolve_session_agent_runtime,  # ty: ignore[missing-attribute]
                source=source, session_key=session_key, fallback=False,
            ), (None, {}))
            provider, base_url, api_key = (route.get(k) or None for k in ("provider", "base_url", "api_key"))
        if reset_args is not None:
            if str(provider or "").strip().lower() != "openai-codex":
                return t("gateway.usage.reset_wrong_provider")
            from agent.account_usage import redeem_codex_reset_credit
            result = await asyncio.to_thread(
                redeem_codex_reset_credit, base_url=base_url, api_key=api_key, force="--force" in reset_args[1:],
            )
            return result.message

        # Account usage off the event loop so slow provider APIs don't block the gateway;
        # failures are non-fatal (account_lines stays []).
        if provider and await asyncio.to_thread(self._declares_usage_policy, source, provider):
            # A provider that declares account_usage_policy() is read under its owning profile
            # (its plugin and login), bound inside the worker thread.
            # Rendering reads the same declared policy, so it runs in that scope too.
            def plugin_usage_lines() -> list[str]:
                with self._profile_scope_for_source(source):
                    snapshot = fetch_account_usage(provider, base_url=base_url, api_key=api_key)
                    return render_account_usage_lines(snapshot, markdown=True) if snapshot else []

            account_lines = await _quiet(lambda: asyncio.to_thread(plugin_usage_lines), [])
        else:
            account_snapshot = provider and await _quiet(
                lambda: asyncio.to_thread(fetch_account_usage, provider, base_url=base_url, api_key=api_key)
            )
            account_lines = (
                render_account_usage_lines(account_snapshot, markdown=True) if account_snapshot else []
            )

        # The Nous section (shared with CLI/TUI) after the provider's block, whenever Nous is signed in;
        # its top-up lines only on a Nous route. Fail-open: never break /usage.
        from agent.account_usage_nous import nous_usage_lines
        from agent.billing_links import is_nous_inference_route
        credits_state = getattr(agent, "_credits_state", None) if agent else None
        nous_route = is_nous_inference_route(provider or "", base_url or "")
        credits_lines = await _quiet(lambda: asyncio.to_thread(
            nous_usage_lines, nous_route=nous_route, markdown=True, credits_state=credits_state), [])
        # Window plans: a chat's /topup has no Keep going control, so point the setting at the Portal.
        from agent.plan_limits import portal_wording
        credits_lines = [portal_wording(line) for line in credits_lines]

        if mark_unknown and not account_lines:
            account_lines = [t("gateway.usage.account_unknown", provider=provider or "?")]
        return account_lines, credits_lines

    def _account_usage_view(self, source) -> _AccountView:
        """How much account detail (plan, spend, resets, rate limits) a reply to *source* may carry."""
        if not self._private_account_usage_on(source):
            return _AccountView.OPEN
        return _AccountView.OWNER if self._is_private_owner_chat(source) else _AccountView.WITHHELD

    def _private_account_usage_on(self, source) -> bool:
        """``privacy.private_account_usage`` of the profile that owns *source*. An absent file or key is
        off; a config that cannot be read (user file, managed overlay or config backend) or a
        non-boolean value fails closed (on), so a broken config never exposes account detail in a
        shared chat."""
        from gateway.run import _gateway_config_home
        from hermes_cli import managed_scope
        from hermes_cli.config_backend import ConfigBackendUnavailable
        from hermes_cli.config_effective import load_user_config_effective

        try:
            with self._profile_scope_for_source(source):
                # The effective loader drops a malformed managed overlay silently; an administrator's
                # pinned setting must not vanish with it, so the managed file is read strictly first.
                managed_scope.load_managed_config(strict=True)
                config = load_user_config_effective(_gateway_config_home() / "config.yaml",
                                                    fail_closed=True, backup=False)
            privacy = config.get("privacy")
            value = privacy.get("private_account_usage") if isinstance(privacy, dict) else None
        # ConfigBackendUnavailable is a SystemExit, which ``except Exception`` would let escape.
        except (ConfigBackendUnavailable, Exception):  # health: allow BLE001 -- any unreadable config withholds
            logger.warning("privacy.private_account_usage unreadable; withholding account usage", exc_info=True)
            return True
        if value is None or isinstance(value, bool):
            return value is True
        logger.warning("privacy.private_account_usage is not a boolean (%r); withholding account usage", value)
        return True

    def _is_private_owner_chat(self, source) -> bool:
        """A one-to-one chat with the bot's owner: admin when slash gating is on, any allowed user otherwise."""
        return is_private_chat(source) and policy_for_runner_source(self, source).is_admin(
            getattr(source, "user_id", None))

    async def _persisted_billing_route(self, source):
        """``(provider, base_url)`` from the SessionDB row / most recent route when no agent is resident."""
        async def _rows():
            entry = await self.async_session_store.get_or_create_session(source)
            store = self.persistence
            return await store.aio.sessions.get(entry.session_id), await store.aio.usage.recent_route(entry.session_id)
        persisted, recent = await _quiet(_rows, (None, None))
        if recent is not None and recent.route.billing_provider:
            return recent.route.billing_provider, recent.route.billing_base_url
        return (persisted.billing_provider, persisted.billing_base_url) if persisted is not None else (None, None)

    async def _handle_insights_command(self, event: MessageEvent) -> str:
        """Handle /insights [N | --days N] [--source S] -- usage insights and analytics."""
        # Normalize Unicode dashes (Telegram/iOS auto-converts -- to em/en dash)
        args = re.sub(r'[\u2012\u2013\u2014\u2015](days|source)', r'--\1', event.get_command_args().strip())
        days, source = 30, None
        parts = args.split()
        i = 0
        while i < len(parts):
            flag, value = parts[i], parts[i + 1] if i + 1 < len(parts) else None
            if flag == "--days" and value is not None:
                try:
                    days = int(value)
                except ValueError:
                    return t("gateway.insights.invalid_days", value=value)
                i += 2
            elif flag == "--source" and value is not None:
                source, i = value, i + 2
            else:
                days = int(flag) if flag.isdigit() else days
                i += 1
        try:
            from agent.insights import InsightsEngine

            def _run_insights():
                from persistence_assembly import open_persistence, profile_scope
                store = open_persistence(profile_scope(), eager=True)
                try:
                    engine = InsightsEngine(store, persistence=store)
                    return engine.format_gateway(engine.generate(days=days, source=source))
                finally:
                    store.close()

            # Not a bare hop: ``profile_scope()`` resolves ``get_hermes_home()`` at call time, a
            # contextvar set by ``_profile_runtime_scope``; a default-executor hop starts with an
            # EMPTY context and would read the DEFAULT profile's state.db.
            return await self._run_in_executor_with_context(_run_insights)
        except Exception as e:
            logger.error("Insights command error: %s", e, exc_info=True)
            return t("gateway.insights.error", error=e)
