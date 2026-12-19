"""Read-only gateway introspection commands: /status, /context, /usage, /agents, /insights, /topup.
Bound onto ``GatewayRunner`` through ``GatewaySlashCommandsMixin``."""

from __future__ import annotations

import logging
import asyncio
import hashlib
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from agent.account_usage import fetch_account_usage, render_account_usage_lines
from agent.i18n import t
from agent.secret_scope import get_secret_str
from gateway.config import Platform
from gateway.platforms.event import MessageEvent
from gateway.session_identity import identity_of
from gateway.session_policy import profile_target
from gateway.session_stall import resolve_session_idle_seconds_from_activity
from gateway.session_transcript import TranscriptReadError
from hermes_cli.status_report import STATUS_STAMP, build_status_fields
from persistence.core.errors import FenceStale

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    from gateway.run import GatewayRunner
    from gateway.session import SessionEntry, SessionSource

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


# The session-row fields /status reads: the route fallback, the token total and the title.
_STATUS_ROW_FIELDS = ("model", "billing_provider", "title", "input_tokens", "output_tokens", "cache_read_tokens",
                      "cache_write_tokens", "reasoning_tokens")


def _route_usage_row(usage) -> dict:
    """A ``RouteUsage`` as the persisted-route dict /status and /usage read."""
    return {"model": usage.route.model, "billing_provider": usage.route.billing_provider,
            "billing_base_url": usage.route.billing_base_url, "billing_mode": usage.route.billing_mode,
            "api_call_count": usage.api_call_count}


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
        session_row = {**session_row, "model": model, "billing_provider": provider}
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


def _status_model_lines(model: str, provider: str, agent=None) -> list[str]:
    if not model:
        return []
    label = (t("gateway.status.model_provider", model=model, provider=provider) if provider
             else t("gateway.status.model", model=model))
    return [label + _fallback_suffix(agent, model)]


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


@dataclass(frozen=True)
class _ChatActivity:
    route: str
    work_routes: frozenset[str]
    entry: SessionEntry | None
    agent: Any
    owners: frozenset[str]
    worker_sessions: dict[str, str]
    lines: list[str]


def _elapsed(started: float | None) -> str:
    from terminal_backends.process_registry import format_uptime_short
    if not started or started <= 0:
        return ""
    return " · " + format_uptime_short(int(time.time() - started))


def _worker_line(agent, started, *, index=None) -> str:
    """Only structured telemetry. Descriptions can contain tool arguments or private model text."""
    from gateway.run import _AGENT_PENDING_SENTINEL
    if agent is _AGENT_PENDING_SENTINEL:
        return t("gateway.agents.state_starting") + _elapsed(started)
    summary = _quiet_sync(lambda: agent.get_activity_summary())
    if not isinstance(summary, dict):
        summary = {}
    tool = _clean_str(summary.get("current_tool"))
    doing = t("gateway.agents.state_running")
    if re.fullmatch(r"[A-Za-z0-9_.:-]+(?:, [A-Za-z0-9_.:-]+)*", tool):
        doing = t("gateway.busy.running_tool", tool=f"`{_clip(tool, 100)}`")
    if index is not None:
        calls = summary.get("api_call_count")
        doing = t("gateway.agents.child_row", index=index, calls=calls if isinstance(calls, int) else "?", doing=doing)
    idle = resolve_session_idle_seconds_from_activity(summary)
    line = doing + _elapsed(started)
    if idle is not None:
        line += t("gateway.agents.active_ago", seconds=f"{idle:.0f}")
    return line


def _delegation_line(unit: dict) -> str:
    status = unit["status"]
    row = f"- `{unit['delegation_id']}` · {status}" + _elapsed(unit["dispatched_at"])
    quiet = unit["stalled_after_quiet_seconds"]
    if status == "stalling" and quiet is not None:
        row += t("gateway.agents.no_progress", seconds=f"{quiet:.0f}")
    elif status == "running" and unit["progress_at"] and (age := time.time() - unit["progress_at"]) >= 60:
        row += t("gateway.agents.quiet_for", seconds=f"{age:.0f}")
    return row


def _usage_agent_stats_lines(agent) -> list[str]:
    """/usage session block for a live agent: rate limits, token breakdown (matches the CLI),
    context window and compression count."""
    lines: list[str] = []
    rl_state = agent.get_rate_limit_state()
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

    async def _handle_status_command(self: GatewayRunner, event: MessageEvent) -> str:
        """Handle /status command. A caller granted ``status-egress`` without ``status`` gets only the
        egress proxy status (what /egress showed), never the session's status."""
        source = event.source
        if self._check_slash_access(source, "status") and not self._check_slash_access(source, "status-egress"):
            return await asyncio.to_thread(self._egress_status_text, source)
        # Authorization is the receiving bot's; persistence and live workers belong to the routed profile.
        async with await asyncio.to_thread(self._async_profile_scope_for_source, source):
            return await self._session_status(source, await self._chat_activity(source))

    def _first_contact_route(self: GatewayRunner, source: SessionSource) -> tuple[str, str]:
        """Show the bound profile's configured route without requiring a provider runtime."""
        from gateway.run import _load_gateway_config, _resolve_gateway_model
        from hermes_cli.model_switch import resolve_effective_model

        config = _load_gateway_config()
        channel = self._channel_override_for(source)
        model = resolve_effective_model(None, channel, _resolve_gateway_model(config))
        _, provider = profile_target(config)
        return model, (channel and channel.provider) or provider

    async def _status_details(
        self: GatewayRunner, source: SessionSource, snapshot: _ChatActivity,
    ) -> tuple[list[str], str]:
        from gateway.run import _AGENT_PENDING_SENTINEL
        session_key, session_entry = snapshot.route, snapshot.entry
        agent, activity = snapshot.agent, snapshot.lines
        lines = [t("gateway.status.header"), ""]
        if session_entry is None:
            model, provider = await asyncio.to_thread(self._first_contact_route, source)
            lines += _status_model_lines(model, provider)
            lines.append(t("gateway.status.agent_running", state=t("gateway.status.state_no")))
            return lines, provider
        is_running = agent is not None and agent is not _AGENT_PENDING_SENTINEL
        title, session_row, db_total_tokens, persisted_route = await self._status_session_db_facts(
            session_entry.session_id
        )
        # Prefer the live or cached agent (actual runtime route + context compressor); fall back
        # to an active /model override, then SessionDB metadata + last_prompt_tokens so /status
        # stays useful between turns. Never install a persisted pin just to display it.
        status_agent = agent if is_running else self._cached_agent_for(session_key)
        sid = _clean_str(getattr(status_agent, "session_id", None))
        if sid and sid not in snapshot.owners:
            status_agent = None
        active_override = self._session_model_override(session_key)
        if not activity and active_override is None:
            active_override = await asyncio.to_thread(self._load_session_model_override, session_key)
        active_override = active_override or {}
        if not activity and status_agent is None and not active_override.get("model"):
            # Nothing resident and no /model pin: the next turn runs the channel/config default, so a
            # SessionDB route recorded under an older default is history, not the current model.
            default_route = await asyncio.to_thread(self._status_next_turn_route, source, session_key)
            persisted_route, session_row = _routes_for_default(default_route, persisted_route, session_row)
        model_name, provider_name, context_used, context_total, route = _status_model_route(
            status_agent, active_override, persisted_route, session_row, session_entry
        )
        if not activity and not context_total and model_name:
            # Same resolver /context uses (off-loop: it can probe /models). A window the resolver only
            # invented (unknown model → DEFAULT_FALLBACK_CONTEXT) stays hidden rather than being shown
            # as a real limit; the occupancy-only line below is honest for that case.
            resolved = await self._resolve_route_context(source, model_name, route)
            if resolved is not None and resolved.context_source != "default":
                context_total = _int_value(resolved.context_length)

        fields = build_status_fields(
            session_entry.session_id, None, session_row, title=title, model=model_name, provider=provider_name,
            created=session_entry.created_at, last_activity=session_entry.updated_at,
            tokens=db_total_tokens, agent_running=is_running or bool(snapshot.worker_sessions),
        )
        lines.append(t("gateway.status.session_id", session_id=fields["session_id"]))
        if fields["title"]:
            lines.append(t("gateway.status.title", title=fields["title"]))
        lines += [t("gateway.status.created", timestamp=fields["created"]),
                  t("gateway.status.last_activity", timestamp=fields["last_activity"])]
        lines += _status_model_lines(fields["model"], fields["provider"], status_agent)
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
        if agent is _AGENT_PENDING_SENTINEL:
            state = t("gateway.agents.state_starting")
        lines += [t("gateway.status.tokens", tokens=fields["tokens"]),
                  t("gateway.status.agent_running", state=state)]
        lines += activity
        return lines, fields["provider"]

    async def _session_status(self: GatewayRunner, source: SessionSource, snapshot: _ChatActivity) -> str:
        if snapshot.entry is None and snapshot.lines:
            # The turn can already be starting before its session row exists.
            return "\n".join([t("gateway.status.header"), *snapshot.lines])
        adapter = self._delivery_adapter_for(source)
        queue_depth = self._queue_depth(snapshot.route, adapter=adapter)
        lines, provider = await self._status_details(source, snapshot)
        if queue_depth:
            lines.append(t("gateway.status.queued", count=queue_depth))
        if source.platform == Platform.TELEGRAM:  # the only platform whose turns record a network wait
            lines += await asyncio.to_thread(self._status_wait_lines, session_entry.session_id)
        if source.platform == Platform.MATRIX:
            scope = getattr(adapter, "_matrix_session_scope", get_secret_str("MATRIX_SESSION_SCOPE", "auto"))
            lines += [
                "",
                t("gateway.status.matrix_scope_header"),
                t("gateway.status.matrix_scope_room", room=source.chat_name or source.chat_id),
                t("gateway.status.matrix_scope_room_id", room_id=source.chat_id),
                t("gateway.status.matrix_scope_thread", thread_id=source.thread_id or t("gateway.shared.none_value")),
                t("gateway.status.matrix_scope_mode", scope=scope),
                t("gateway.status.matrix_scope_key",
                  session_key=self._redact_matrix_session_key(snapshot.route)),
            ]
        identity = identity_of(source)
        profile = identity.runtime_profile if identity else source.profile
        adapters = await asyncio.to_thread(self._adapters_for_profile, profile)
        lines += ["", t("gateway.status.platforms", platforms=", ".join(str(p.value) for p in adapters))]
        # Do not wait on optional network or Docker probes while reporting a live turn.
        if not snapshot.lines:
            lines += await asyncio.to_thread(self._status_account_usage_lines, source, provider)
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
        if not provider:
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
        session_row = {field: getattr(row, field) for field in _STATUS_ROW_FIELDS} if row is not None else {}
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

    async def _chat_activity(self: GatewayRunner, source: SessionSource) -> _ChatActivity:
        """Snapshot the routed conversation. A chat key survives /new; only compression keeps ownership."""
        from agent.subagents.background import live_gateway_delegations
        from agent.subagents.registry import live_workers
        from gateway.run import _AGENT_PENDING_SENTINEL
        from gateway.session_ancillary import turn_lineage
        from gateway.session_detached import chat_running_key, detached_key
        from hermes_constants import hermes_home_key
        from persistence_assembly import Persistence

        route = self._session_key_for_source(source)
        entry = await self.async_session_store.lookup_by_session_key(route)
        target = entry.session_id if entry else None
        key = route
        if target and not self._is_session_running(route):
            key = await asyncio.to_thread(chat_running_key, self, route, entry)
        owners = frozenset({target}) if target else frozenset()
        if target and isinstance(store := self.persistence, Persistence):
            running = self._peek_session_state(key)
            live_id = getattr(running.turn.agent, "session_id", None) if running else None
            owners = await asyncio.to_thread(turn_lineage, store, target, live_id)
        # The slot can change while reading the lineage. Only show the current occupant.
        state = self._peek_session_state(key)
        agent = state.turn.agent if state else None
        sid = _clean_str(getattr(agent, "session_id", None))
        if sid and sid not in owners:
            agent = None
        parent = None if agent is _AGENT_PENDING_SENTINEL else agent
        home_key = hermes_home_key()
        # Work started while detached keeps that key even after /resume and parent completion.
        work_routes = frozenset({route, *(detached_key(route, owner) for owner in owners)})
        units = live_gateway_delegations(home_key=home_key, session_keys=work_routes, owners=owners)
        workers = live_workers(parent, home_key=home_key, unit_ids={u["delegation_id"] for u in units})
        lines = []
        if agent is not None and state is not None:
            lines.append(_worker_line(agent, state.turn.started_ts) + t("gateway.agents.this_chat"))
        children = {}
        for index, worker in enumerate(workers, 1):
            line = _worker_line(worker.agent, worker.started_at, index=index)
            children.setdefault(worker.unit_id, []).append(line)
        lines += children.get(None, [])
        if units:
            lines.append(t("gateway.agents.background_delegations", count=len(units)))
            for unit in units:
                lines.append(_delegation_line(unit))
                lines += children.get(unit["delegation_id"], [])
        worker_sessions = {w.subagent_id: _clean_str(getattr(w.agent, "session_id", None)) for w in workers}
        return _ChatActivity(route, work_routes, entry, agent, owners, worker_sessions,
                             _capped_rows(lines, lambda line: [line]))

    async def _handle_agents_command(self: GatewayRunner, event: MessageEvent) -> str:
        """Show only this conversation's active agents and processes, never commands or goals."""
        from gateway.session_ancillary import _compression_lineage
        from persistence_assembly import Persistence
        from terminal_backends.hosted_scope import sandbox_visible
        from terminal_backends.process_registry import process_registry

        async with await asyncio.to_thread(self._async_profile_scope_for_source, event.source):
            snapshot = await self._chat_activity(event.source)
            # list_sessions also refreshes detached processes and writes checkpoints. Read live owners only.
            owners = snapshot.worker_sessions.keys() | snapshot.owners
            process_keys = snapshot.work_routes | snapshot.owners
            processes = []
            for owner in owners:
                owned = process_registry.running_owned_by(owner)
                # A nested handoff keeps the recipient's stored ID even when that worker compresses.
                sid = snapshot.worker_sessions.get(owner)
                keys = process_keys | {sid} if sid else process_keys
                if sid and any(p.session_key not in keys for p in owned):
                    store = self.persistence
                    if isinstance(store, Persistence):
                        keys |= await asyncio.to_thread(_compression_lineage, store, sid)
                processes.extend(p for p in owned if p.session_key in keys and sandbox_visible(p.sandbox_key))
        count = int(snapshot.agent is not None) + len(snapshot.worker_sessions)
        lines = [t("gateway.agents.header"), "", t("gateway.agents.active_agents", count=count), *snapshot.lines]
        lines += ["", t("gateway.agents.running_processes", count=len(processes))]
        lines += _capped_rows(processes, lambda p: [f"- `{p.id}`" + _elapsed(p.started_at)])
        if not (snapshot.lines or processes):
            lines += ["", t("gateway.agents.none")]
        return "\n".join(lines)

    async def _handle_topup_command(self, event: MessageEvent) -> str:
        """Handle /topup -- show the Nous balance and hand off to the portal. Does NOT charge, confirm,
        or track payment (that happens in the browser; the next /topup shows the new balance)."""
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

    async def _billing_upgrade_reply(self, event: MessageEvent) -> str:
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
            _model, route = await _quiet(lambda: asyncio.to_thread(
                self._resolve_session_agent_runtime, source=source, session_key=session_key, fallback=False,
            ), (None, {}))
            provider, base_url, api_key = (route.get(k) or None for k in ("provider", "base_url", "api_key"))
        if wants_reset:
            if str(provider or "").strip().lower() != "openai-codex":
                return t("gateway.usage.reset_wrong_provider")
            from agent.account_usage import redeem_codex_reset_credit
            result = await asyncio.to_thread(
                redeem_codex_reset_credit, base_url=base_url, api_key=api_key, force="--force" in args[1:],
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

        def _with_account_blocks(lines: list[str]) -> str:
            # Each block is preceded by a blank divider only when something precedes it.
            for block in (account_lines, credits_lines):
                if block:
                    if lines:
                        lines.append("")
                    lines.extend(block)
            return "\n".join(lines)
        if agent and hasattr(agent, "session_total_tokens") and agent.session_api_calls > 0:
            lines = _usage_agent_stats_lines(agent)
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
