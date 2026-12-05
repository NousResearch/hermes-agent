"""Approval context: who is asking, from where, under which policy.

Session identity and observability contextvars, the interactive/gateway/cron/
unattended predicates, and the ``approvals.*`` config readers used by every
gate in :mod:`approval.gate`.
"""

import contextvars
import logging
import os
from dataclasses import dataclass
from agent.i18n import t
from agent.turn_lineage import launched_by_hermes_turn
from gateway.session_context import bound_turn_origin
from gateway.session_finite import finite_turn_required, hermes_launched_turn
from hermes_cli.config import cfg_get
from utils import env_var_enabled, is_truthy_value

logger = logging.getLogger("approval.gate")


def _ctx(name: str, default: str | None = "") -> contextvars.ContextVar:
    return contextvars.ContextVar(name, default=default)


# Per-thread/per-task gateway session identity: gateway runs agent turns concurrently in executor threads, so a
# process-global env var is racy (the env fallback stays for legacy single-threaded callers).
_approval_session_key: contextvars.ContextVar[str] = _ctx("approval_session_key")
_approval_turn_id: contextvars.ContextVar[str] = _ctx("approval_turn_id")
_approval_tool_call_id: contextvars.ContextVar[str] = _ctx("approval_tool_call_id")
# Hermes session id (observability identity, distinct from the gateway routing session_key), forwarded to approval
# hooks so observer plugins attach marks to the REAL session scope — otherwise they fall back to a synthetic "default"
# session whose scope never closes, so close-time exporters never ship them.
_approval_session_id: contextvars.ContextVar[str] = _ctx("approval_session_id")
# Interactive-CLI flag. Concurrent ACP sessions share a ThreadPoolExecutor, so mutating
# os.environ["HERMES_INTERACTIVE"] races: one session's `finally` restore can clobber another's set mid-run, dropping
# it onto the non-interactive auto-approve path so a dangerous command runs without the approval callback firing
# (GHSA-96vc-wcxf-jjff). None = unset → env fallback.
_hermes_interactive_ctx: contextvars.ContextVar[str | None] = _ctx("hermes_interactive", None)


def set_hermes_interactive_context(interactive: bool) -> contextvars.Token:
    """Bind interactive mode for the current context instead of mutating os.environ."""
    return _hermes_interactive_ctx.set("1" if interactive else "")


def reset_hermes_interactive_context(token: contextvars.Token) -> None:
    """Restore the prior value from :func:`set_hermes_interactive_context`."""
    _hermes_interactive_ctx.reset(token)


def _is_interactive_cli() -> bool:
    """True for an interactive CLI/ACP session (contextvar first, env fallback)."""
    ctx_val = _hermes_interactive_ctx.get()
    return is_truthy_value(ctx_val) if ctx_val is not None else env_var_enabled("HERMES_INTERACTIVE")


def _fire_approval_hook(hook_name: str, **kwargs) -> None:
    """Invoke a plugin lifecycle hook (pre_approval_request / post_approval_response).

    Lazy-imports the plugin manager (approval.py is imported long before plugins
    are discovered). Never raises: approval flow is safety-critical, plugin
    observability is not.
    """
    try:
        from hermes_cli.lifecycle import invoke_hook
    except Exception:
        return  # plugin system unavailable (bare tool-only imports, minimal tests)
    try:
        kwargs.setdefault("turn_id", _approval_turn_id.get())
        kwargs.setdefault("tool_call_id", _approval_tool_call_id.get())
        if _approval_session_id.get():
            kwargs.setdefault("session_id", _approval_session_id.get())
        invoke_hook(hook_name, **kwargs)
    except Exception as exc:
        # invoke_hook() swallows per-callback errors; this is the dispatch layer itself failing.
        logger.debug("Approval hook %s dispatch failed: %s", hook_name, exc)


def gateway_approval_surface() -> str:
    """Surface a gateway-rendered approval reports: ``cli`` for a classic CLI session's turn (main
    prompted those in the CLI process), else ``gateway``."""
    from hermes_cli.plugin_session import session_surface
    return "cli" if session_surface() == "cli" else "gateway"


# Launch sources of a local session whose viewer answers per-command prompts (classic CLI, TUI, Desktop, ACP editor).
_LOCAL_INTERACTIVE_SOURCES = frozenset({"cli", "tui", "gui", "acp"})


def is_local_interactive_session() -> bool:
    """True for a classic CLI, TUI, Desktop or ACP session's turn, read from the launch policy the gateway
    froze at ``session.create`` (never a per-turn client flag). Kanban, cron and forwarded routes keep
    their own sources and stay out."""
    try:
        from gateway.session_policy import active_policy
    except ImportError:  # install without the gateway package: no local session can be running
        return False
    policy = active_policy()
    return policy is not None and policy.source in _LOCAL_INTERACTIVE_SOURCES


def is_viewer_turn_with_approver() -> bool:
    """True while the executing turn is one its session's viewer submitted through ``session.submit`` (as the
    gateway's FIFO drain recorded for this admission) and a viewer that can answer approvals is attached now:
    a subscriber holding ``session:approve``, the only answer the gateway's approval resolver accepts. A plugin
    ``inject_message`` turn, a delegation completion, a background-process or watch notice, a /loop tick, a
    heartbeat or a hosted-room task is never a viewer turn."""
    try:
        from gateway.session_ingress import viewer_turn
    except ImportError:  # install without the gateway package: no admission is executing
        return False
    live = viewer_turn.get()
    if live is None:
        return False
    with live.event_stream.lock:
        return any("session:approve" in member.capabilities for member in live.subscribers.values())


def set_current_session_key(session_key: str) -> contextvars.Token[str]:
    """Bind the active approval session key to the current context."""
    return _approval_session_key.set(session_key or "")


def reset_current_session_key(token: contextvars.Token[str]) -> None:
    """Restore the prior approval session key context."""
    _approval_session_key.reset(token)


_Tokens = tuple[contextvars.Token[str], contextvars.Token[str], contextvars.Token[str]]


def set_current_observability_context(*, turn_id: str = "", tool_call_id: str = "", session_id: str = "") -> _Tokens:
    """Bind active tool correlation IDs to approval hooks."""
    return (_approval_turn_id.set(turn_id or ""), _approval_tool_call_id.set(tool_call_id or ""),
            _approval_session_id.set(session_id or ""))


def reset_current_observability_context(tokens: _Tokens) -> None:
    """Restore prior approval hook correlation IDs."""
    turn_token, tool_token, session_token = tokens
    _approval_session_id.reset(session_token)
    _approval_tool_call_id.reset(tool_token)
    _approval_turn_id.reset(turn_token)


def get_current_session_key(default: str = "default") -> str:
    """Return the active session key: approval contextvar → session_context → os.environ."""
    if session_key := _approval_session_key.get():
        return session_key
    from gateway.session_context import get_session_env
    return get_session_env("HERMES_SESSION_KEY", default)


def _session_env(name: str) -> str:
    """Session-scoped env value, contextvar-first so one cron/-q job cannot taint
    unrelated gateway/API/TUI turns in the same process; process env is the
    fallback for CLI tests and older entrypoints."""
    try:
        from gateway.session_context import get_session_env
        return get_session_env(name, "") or ""
    except Exception:
        return os.getenv(name, "") or ""


def prompt_authority(requester_id: str | None = None, requester_name: str | None = None,
                     chat_type: str | None = None) -> dict:
    """Who may answer a chat prompt raised now (``gateway.approval_actor.may_answer``): its requester,
    ``approvals.approvers`` read here in the caller's profile scope (click callbacks run off-turn), and
    the chat type picking the admin scope. Omitted fields are the current turn's ACTOR (who asked):
    empty once another sender's input joined the turn, which leaves only approvers and admins."""
    approvers = _get_approval_config().get("approvers")
    return {"requester_id": str(_session_env("HERMES_SESSION_ACTOR_ID") if requester_id is None else requester_id),
            "requester_name": str(_session_env("HERMES_SESSION_ACTOR_NAME") if requester_name is None else requester_name),
            "chat_type": str(_session_env("HERMES_SESSION_CHAT_TYPE") if chat_type is None else chat_type),
            "approvers": ["*"] if approvers is None else approvers}


def _get_session_platform() -> str:
    """Return the current gateway platform from contextvars/env fallback."""
    return _session_env("HERMES_SESSION_PLATFORM")


def _is_cron_approval_context() -> bool:
    """True when the current approval decision is running inside cron."""
    return is_truthy_value(_session_env("HERMES_CRON_SESSION"))


# Programmatic/unattended platforms: no human can answer a prompt and the adapter has no ``send_exec_approval`` /
# ``/approve`` surface. Governed by ``approvals.unattended_mode`` (default deny), mirroring ``cron_mode`` — never an
# interactive round-trip that blocks for the full timeout with nobody to answer.
_UNATTENDED_APPROVAL_PLATFORMS = frozenset({"webhook", "msgraph_webhook", "api_server"})


def _is_unattended_platform_approval_context() -> bool:
    """True when the session platform is a programmatic/unattended surface.

    Webhook, msgraph_webhook, and api_server sessions bind ``HERMES_SESSION_PLATFORM`` like chat gateways
    do, but there is no human who can resolve a pending approval. Treating them as gateway approval contexts
    blocks the session for the full approval timeout (60-300s) and then fails closed anyway — the deadlock
    in #37284/#87509.
    """
    return _get_session_platform() in _UNATTENDED_APPROVAL_PLATFORMS


# Platforms where a *registered* gateway notify callback still does not mean a human can answer:
# the generic TurnRunner lane registers one for every inbound turn
# (``_run_conversation_with_approval`` registers unconditionally, no platform branch), while the
# adapter renders no ``send_exec_approval``/``/approve`` surface and the inbound lane is a
# fire-and-forget ``POST -> 202`` with no reader. Notifier presence is only a meaningful
# "someone can answer" discriminator on api_server, whose turn paths choose whether to register one.
_NOTIFIER_BLIND_APPROVAL_PLATFORMS = frozenset({"webhook", "msgraph_webhook"})


# ``MessageEvent.turn_origin`` values: turns Hermes starts by itself, with no person's input and
# nobody known to be waiting (#60056): a Kanban card's terminal event waking its subscriber, a
# background process's notification, an async delegation's result. A prompt in that chat may have
# no one to answer it, so the turn resolves from ``approvals.unattended_mode`` like a webhook turn.
# All three, or an unattended turn launders a refused write through a background process or a
# delegation whose result turn would run it. A person's steer joining the turn clears its origin.
_UNATTENDED_TURN_STARTERS = {"kanban_wake": "a Kanban notification",
                             "process_notification": "a background process notification",
                             "delegation_result": "a background delegation's result"}


def _unattended_turn_starter() -> str | None:
    """What started the running gateway turn when Hermes started it by itself, else None."""
    return _UNATTENDED_TURN_STARTERS.get(bound_turn_origin())


def _is_unattended_turn_approval_context() -> bool:
    """True inside a gateway turn Hermes started by itself (a Kanban wake, a process or delegation result)."""
    return _unattended_turn_starter() is not None


def _is_single_query_approval_context() -> bool:
    """True for a single-query (-q) session: ``hermes chat -q`` exports
    ``HERMES_INTERACTIVE=1`` (so sudo password prompts work) but nobody is waiting
    to answer approvals; without this marker the gate would wait the full timeout,
    fail closed and push the agent toward workarounds (e.g. execute_code).
    ``approvals.single_query_mode`` makes the path deterministic. A gateway-admitted turn
    carries the same fact as the submission's ``finite`` flag (``hermes -z`` / ``chat -q``
    over the daemon): the viewer detaches on the first prompt, so nobody answers there either."""
    try:
        from gateway.session_finite import finite_turn_required
    except ImportError:  # install without the gateway package: no admitted turn to carry the flag
        pass
    else:
        if finite_turn_required() is True:
            return True
    return is_truthy_value(_session_env("HERMES_SINGLE_QUERY_SESSION"))


def _is_hermes_launched_single_query() -> bool:
    """True when a Hermes turn, not a person, started this single-query run: its ``hermes chat -q`` ran
    under the terminal tool (a Kanban wake's command, a background process, a delegate) or it is a
    Kanban worker. A gateway-admitted turn reads the admission (``hermes_launched``, which the CLI sends
    from :mod:`agent.turn_lineage`); an in-process ``-q`` reads that lineage directly."""
    if finite_turn_required() is not None:
        return hermes_launched_turn()
    return launched_by_hermes_turn()


def _no_user_can_answer() -> bool:
    """True in single-query (-q), cron and unattended-platform sessions. `hermes chat -q` still registers the
    CLI panel callback, so a prompt that only checks for a callback would wait the full timeout for nobody."""
    return (_is_single_query_approval_context() or _is_cron_approval_context()
            or _is_unattended_platform_approval_context())


def _is_gateway_approval_context() -> bool:
    """True inside a gateway/API session that can answer an approval.

    Legacy integrations set HERMES_GATEWAY_SESSION; concurrent paths bind
    HERMES_SESSION_PLATFORM via contextvars. Cron is NEVER a gateway approval
    context even when it originated from a platform (cron binds the platform for
    delivery routing): falling through would submit a pending approval with no
    listener and block the job indefinitely; unattended platforms likewise.

    Unattended programmatic platforms (webhook, msgraph_webhook, api_server) are excluded for the same
    reason: those adapters have no ``send_exec_approval`` and no way to receive ``/approve`` replies.
    Submitting a pending approval there blocks the session for the full approval timeout (60-300 s) with no
    human who can resolve it (#37284, 87509). Their dangerous-command handling is governed by
    ``approvals.unattended_mode`` config (default deny), mirroring cron.
    """
    if _is_cron_approval_context() or _is_unattended_platform_approval_context():
        return False
    return env_var_enabled("HERMES_GATEWAY_SESSION") or bool(_get_session_platform())


def _resolve_cli_approval_callback(approval_callback=None):
    """Explicit callback, else the per-thread one from ``terminal_tool.set_approval_callback``."""
    if approval_callback is not None:
        return approval_callback
    try:
        from tools.terminal_tool import _get_approval_callback
        return _get_approval_callback()
    except Exception:
        return None


def _should_fall_through_to_cli_approval(*, is_cli: bool, approval_callback, notify_cb) -> bool:
    """Prefer the CLI Dangerous Command panel over a silent pending approval:
    ``HERMES_EXEC_ASK`` (or a platform marker) can leak into an interactive CLI
    process (historically via ``import gateway.run``), and without a gateway notify
    listener the ask branch used to return ``pending_approval`` immediately and
    skip the panel the user can actually answer."""
    return bool(is_cli and approval_callback is not None and notify_cb is None)


_VALID_MODES = ("manual", "smart", "off")


def _normalize_approval_mode(mode) -> str:
    """Normalize approval mode values loaded from YAML/config. YAML 1.1 parses a
    bare ``off`` as False, so ``mode: off`` arrives as a bool; treat it as the
    intended string mode. Unknown strings (e.g. 'auto') warn and fall back to
    'manual' instead of silently failing every mode check."""
    if isinstance(mode, bool):
        return "off" if mode is False else "manual"
    if isinstance(mode, str):
        normalized = mode.strip().lower()
        if normalized in _VALID_MODES:
            return normalized
        if normalized:
            logger.warning("Unknown approvals.mode %r — defaulting to 'manual'. "
                           "Valid values: %s", mode, ", ".join(_VALID_MODES))
    return "manual"


def _get_approval_config() -> dict:
    """Read the approvals config block: the LIVE config-cache sub-dict
    (load_config_readonly contract) — callers must not mutate it or any nested structure."""
    try:
        from hermes_cli.config import load_config_readonly
        return load_config_readonly().get("approvals", {}) or {}
    except Exception as e:
        logger.warning("Failed to load approval config: %s", e)
        return {}


def _get_approval_mode() -> str:
    """Return 'manual', 'smart', or 'off' (a hosted-room policy overrides config).

    A subagent routed to another profile runs as that profile, but the room policy was signed for the
    room MEMBER's profile: under the profile route's own mark the stricter of the two modes governs.
    The routed profile's own mode is never loosened by the member's, and a turn another installation
    dispatched never runs at ``off`` (the catalog refuses an ``off`` room policy for that reason)."""
    mode = None
    try:
        from gateway.hosted_room_execution_policy import current_room_execution_policy, profile_routed
        if (room_policy := current_room_execution_policy()) is not None:
            if not profile_routed():
                return room_policy.approval_mode
            mode = room_policy.approval_mode
    except Exception:
        pass
    own = _normalize_approval_mode(_get_approval_config().get("mode", "manual"))
    return own if mode is None else min(mode, own, key=_VALID_MODES.index)


def _get_approval_timeout() -> int:
    """Read ``approvals.timeout`` (default 300s: gateway push notifications may
    not be seen for minutes; 60s failed closed before Telegram taps landed).
    Clamped to ``agent.deadline.MAX_SAFE_TIMEOUT_S`` (~1 year): a larger value
    overflows ``time_t`` inside ``Thread.join`` / ``Lock.acquire`` on macOS and
    crashed every parallel tool batch; clamping at the single config-read site
    keeps every consumer platform-safe at once."""
    try:
        raw = int(_get_approval_config().get("timeout", 300))
    except (ValueError, TypeError):
        return 300
    try:
        from agent.deadline import MAX_SAFE_TIMEOUT_S
        safe_cap = int(MAX_SAFE_TIMEOUT_S)
    except Exception:
        safe_cap = 300  # dependency failure must keep the safe default
    if raw > safe_cap:
        logger.warning("approvals.timeout=%s exceeds the platform-safe maximum; clamping to %ss", raw, safe_cap)
    return min(raw, safe_cap)


def format_approval_window(seconds: int) -> str:
    """The ONE human wording for an approval timeout window, shared by the CLI timeout notice,
    the tool result's ``user_summary`` and the gateway card copy so every surface agrees:
    300 → "5 minutes", 90 → "90 seconds", 7200 → "2 hours"."""
    seconds = max(int(seconds or 0), 0)
    if seconds and seconds % 3600 == 0:
        count, unit = seconds // 3600, "hour"
    elif seconds and seconds % 60 == 0:
        count, unit = seconds // 60, "minute"
    else:
        count, unit = seconds, "second"
    return t(f"approval.window.{unit}_one" if count == 1 else f"approval.window.{unit}_other", count=count)


def approval_timeout_notice_kwargs() -> dict:
    """``{waited, suggested}`` for the ``approval.timeout`` copy: how long we waited (``5 minutes`` /
    ``90 seconds``) and a tripled ``approvals.timeout`` value the user can paste into ``hermes config set``."""
    seconds = _get_approval_timeout()
    return {"waited": format_approval_window(seconds), "suggested": seconds * 3}


def _binary_approval_mode(key: str) -> str:
    """Read ``approvals.<key>`` as 'approve' or 'deny' (default deny)."""
    try:
        from hermes_cli.config import load_config_readonly
        mode = str(cfg_get(load_config_readonly(), "approvals", key, default="deny")).lower().strip()
        return "approve" if mode in {"approve", "off", "allow", "yes"} else "deny"
    except Exception:
        return "deny"


def _get_cron_approval_mode() -> str:
    """Read the cron approval mode from config. Returns 'deny' or 'approve'."""
    return _binary_approval_mode("cron_mode")


def _get_single_query_approval_mode() -> str:
    """Read the single-query (-q) approval mode from config. Returns 'deny' or 'approve'."""
    return _binary_approval_mode("single_query_mode")


def _get_unattended_approval_mode() -> str:
    """Approval mode for webhook / msgraph_webhook / api_server sessions; default
    deny — an unattended session never silently runs a flagged action unless the
    operator explicitly trusts it."""
    return _binary_approval_mode("unattended_mode")


@dataclass(frozen=True)
class _TransportConfigSnapshot:
    """One validated parse of the ``security.approval`` transport section.

    The gate's jurisdiction judgment and the transport dispatch both read
    through this shape, so validity is decided once, here: a malformed
    section cannot read as "unset" to one consumer and "set" to another.
    ``patterns_valid`` is False when ``transport_patterns`` is present but
    malformed (or the config could not be read at all). A section in
    either state is a configuration failure (see
    :func:`_transport_config_failure`): the gate refuses before any
    dispatch instead of silently degrading to the guardian's word.
    """

    selected: str  # transport name, "builtin", or "config-error"
    fallback: str | None  # "builtin" or None
    patterns: tuple[str, ...]
    patterns_valid: bool
    timeout: int | None  # transport_timeout when a positive int, else None


def _parse_transport_patterns(raw) -> tuple[tuple[str, ...], bool]:
    """Normalize ``transport_patterns`` to (keys, valid). A bare string is
    one key; a list/tuple of strings is taken as-is (blank entries drop).
    Anything else — a mapping, a set, a non-string entry — is malformed:
    the operator's routing intent cannot be recovered from it."""
    if raw is None:
        return (), True
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return (), False
    patterns = []
    for item in raw:
        if not isinstance(item, str):
            return (), False
        key = item.strip().lower()
        if key:
            patterns.append(key)
    return tuple(patterns), True


def _parse_transport_timeout(raw) -> int | None:
    """``transport_timeout`` in seconds when a positive value, else None
    (the transport path then uses ``approvals.timeout``). Clamped to the
    same platform-safe cap as :func:`_get_approval_timeout`."""
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    if value <= 0:
        return None
    from agent.deadline import MAX_SAFE_TIMEOUT_S  # health: allow PLC0415 -- lazy, as in _get_approval_timeout: the deadline layer stays off this module's import path
    return min(value, int(MAX_SAFE_TIMEOUT_S))


def _get_transport_snapshot() -> _TransportConfigSnapshot:
    """Read and validate the ``security.approval`` transport section once."""
    try:
        from hermes_cli.config import load_config_readonly  # health: allow PLC0415 -- lazy, as in every config reader in this module: the config loader is resolved at call time, not import time
        cfg = ((load_config_readonly() or {}).get("security") or {}).get("approval") or {}
        selected = str(cfg.get("transport") or "builtin").strip().lower() or "builtin"
        fallback = str(cfg.get("transport_fallback") or "").strip().lower()
        patterns, patterns_valid = _parse_transport_patterns(cfg.get("transport_patterns"))
        timeout = _parse_transport_timeout(cfg.get("transport_timeout"))
    except Exception:
        # An unreadable/malformed selection must not silently materialize a
        # prompt on a built-in surface the operator may not be watching, and
        # must not read as "nothing configured" to the jurisdiction check
        # either: both consumers fail closed on "config-error".
        logger.exception(
            "security.approval transport config could not be read; failing closed")
        return _TransportConfigSnapshot("config-error", None, (), False, None)
    return _TransportConfigSnapshot(
        selected, "builtin" if fallback == "builtin" else None,
        patterns, patterns_valid, timeout)


def _get_approval_transport_config() -> tuple[str, str | None]:
    """Return explicitly selected transport and fail-closed fallback mode."""
    snap = _get_transport_snapshot()
    return snap.selected, snap.fallback


def _get_transport_patterns() -> list[str]:
    """Pattern keys the operator routed to the selected approval transport
    (``security.approval.transport_patterns``, default []). Matching is
    case-insensitive on the whole key; entries are pattern keys as the
    detectors name them (e.g. "delete in root path"). A malformed value
    reads as [] here; the snapshot's validity flag is what distinguishes
    "malformed" from "intentionally empty", and
    :func:`_transport_config_failure` turns the former into a refusal."""
    snap = _get_transport_snapshot()
    return list(snap.patterns) if snap.patterns_valid else []


def _get_transport_timeout() -> int | None:
    """``security.approval.transport_timeout`` in seconds when set to a
    positive value, else None (the transport path then uses
    ``approvals.timeout`` like every other surface)."""
    return _get_transport_snapshot().timeout


def _transport_config_failure(snapshot: _TransportConfigSnapshot | None = None) -> str | None:
    """Why the transport section is a configuration failure, or None when
    the section is usable. The three cases are distinct:

    - the section could not be read at all (the snapshot's selection is
      the distinguishable ``config-error``);
    - a non-builtin transport is selected but ``transport_patterns`` is
      malformed, so the operator's routing intent cannot be recovered;
    - an intentionally empty pattern list is NOT a failure — it is the
      default, and means the operator routed nothing externally.

    With the builtin transport selected the patterns key is inert (nothing
    was delegated, so nothing can be misrouted) and never a failure here.
    A failure refuses in the gate BEFORE any dispatch: neither the
    selected transport nor a fallback surface is consulted, because an
    answer obtained under a configuration the operator did not intend is
    not the authority's answer to the intended question — a healthy
    transport approving under a malformed pattern list would still be an
    approval nobody configured."""
    snap = snapshot if snapshot is not None else _get_transport_snapshot()
    if snap.selected == "builtin":
        return None
    if snap.selected == "config-error":
        return "the security.approval transport configuration could not be read"
    if not snap.patterns_valid:
        return "security.approval.transport_patterns is malformed"
    return None


def _transport_has_jurisdiction(pattern_keys, snapshot: _TransportConfigSnapshot | None = None) -> bool:
    """True when a smart-mode guardian APPROVE for *pattern_keys* must
    escalate to the selected approval transport instead of finally
    approving: a non-builtin transport is selected AND a key is listed in
    ``security.approval.transport_patterns`` — the operator gave that
    pattern class to the external authority.

    Jurisdiction is a property of a VALID section only. A configuration
    failure (an unreadable section, or malformed patterns under a
    non-builtin selection) is not jurisdiction and answers False here:
    the gate refuses on :func:`_transport_config_failure` before any
    dispatch, so a broken section never routes around itself to the very
    transport whose routing it garbled. An empty list (the default) or
    the builtin transport leaves the guardian's word final, exactly as
    stock."""
    snap = snapshot if snapshot is not None else _get_transport_snapshot()
    if snap.selected == "builtin" or not snap.patterns_valid or not snap.patterns:
        return False
    return any(str(key).strip().lower() in snap.patterns for key in pattern_keys or ())
