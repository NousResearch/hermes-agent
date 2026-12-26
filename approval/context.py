"""Approval context: who is asking, from where, under which policy.

Session identity and observability contextvars, the interactive/gateway/cron/
unattended predicates, and the ``approvals.*`` config readers used by every
gate in :mod:`approval.gate`.
"""

import contextvars
import logging
import os
import re
from typing import Any

from agent.i18n import t
from agent.turn_lineage import launched_by_hermes_turn
from gateway.session_context import bound_turn_origin
from gateway.session_finite import finite_turn_required, hermes_launched_turn
from hermes_cli.config import cfg_get, get_config_path
from hermes_cli.config_backend import get_config_backend
from hermes_cli.config_read_errors import FailedConfigRead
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
_approval_tool_name: contextvars.ContextVar[str] = _ctx("approval_tool_name")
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
        if _approval_tool_name.get():
            kwargs.setdefault("tool_name", _approval_tool_name.get())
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


# ``is_local_interactive_session``'s default: judge the policy bound to this turn. Any other value,
# ``None`` included, is the policy to judge, so a caller's "no policy" never falls back to a bound one.
BOUND_POLICY = object()


def is_local_interactive_session(policy: Any = BOUND_POLICY) -> bool:
    """True for a classic CLI, TUI, Desktop or ACP session's turn, read from the launch policy the gateway
    froze at ``session.create`` (never a per-turn client flag). Kanban, cron and forwarded routes keep
    their own sources and stay out. *policy*: judge that session's policy (``None``: none) instead of
    the bound one, for a caller running before the turn binds it."""
    if policy is BOUND_POLICY:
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


def is_unwatched_local_turn() -> bool:
    """True while a local session's turn runs that its viewer did not submit (a teammate bot's message, a
    relayed or background delivery) and nobody holding ``session:approve`` is attached now: a card raised
    there would wait out the whole approval timeout, holding the chat's later messages behind it."""
    try:
        from gateway.config import Platform  # health: allow PLC0415 -- the gateway package is optional
        from gateway.session_ingress import admitted_live, viewer_turn  # health: allow PLC0415 -- the gateway package is optional
    except ImportError:  # install without the gateway package: no admission is executing
        return False
    live = admitted_live.get()
    if live is None or viewer_turn.get() is not None or getattr(live.source, "platform", None) != Platform.LOCAL:
        return False
    with live.event_stream.lock:
        return not any("session:approve" in member.capabilities for member in live.subscribers.values())


def is_api_turn_without_approver() -> bool:
    """True while an api_server turn runs on the session authority with nobody to answer its approval.
    The TurnRunner registers a notifier for every such turn, but only a durable ``/v1/runs`` admission,
    a ``/v1/runs`` or streaming chat observer matching the executing admission (``observe_api_controls``),
    or a viewer holding ``session:approve`` can resolve the prompt; a non-streaming completion has none (#166970)."""
    try:
        from gateway.session_api_turn import api_execution  # health: allow PLC0415 -- gateway is optional here
    except ImportError:  # install without the gateway package: no API turn is executing
        return False
    exec_ctx = api_execution.get() or {}
    if exec_ctx.get("durable_approvals"):
        return False
    live = exec_ctx.get("live")
    if live is None:
        return False
    with live.event_stream.lock:
        cur_admission = (getattr(live.event_stream, "execution", None) or {}).get("admission_id")
        has_observer = any(
            getattr(obs, "_api_admission_id", None) in (None, cur_admission)
            for obs in live.event_stream.observers
        )
        return not has_observer and not any(
            "session:approve" in member.capabilities for member in live.subscribers.values())


def set_current_session_key(session_key: str) -> contextvars.Token[str]:
    """Bind the active approval session key to the current context."""
    return _approval_session_key.set(session_key or "")


def reset_current_session_key(token: contextvars.Token[str]) -> None:
    """Restore the prior approval session key context."""
    _approval_session_key.reset(token)


_Tokens = tuple[contextvars.Token[str], contextvars.Token[str], contextvars.Token[str], contextvars.Token[str]]


def set_current_observability_context(
    *, turn_id: str = "", tool_call_id: str = "", session_id: str = "", tool_name: str = "",
) -> _Tokens:
    """Bind the active tool call's name and correlation IDs to approval hooks."""
    return (_approval_turn_id.set(turn_id or ""), _approval_tool_call_id.set(tool_call_id or ""),
            _approval_session_id.set(session_id or ""), _approval_tool_name.set(tool_name or ""))


def current_tool_call_id() -> str:
    """The id of the model tool call being dispatched ('' outside one); a bridged ``tool_call`` reads
    its own id."""
    return _approval_tool_call_id.get()


def reset_current_observability_context(tokens: _Tokens) -> None:
    """Restore prior approval hook correlation IDs."""
    turn_token, tool_token, session_token, name_token = tokens
    _approval_tool_name.reset(name_token)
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


def exec_prompt_authority() -> dict:
    """:func:`prompt_authority` for a dangerous-command approval raised now, with the exec-only
    ``approvals.approvers_only`` policy pinned in, so a later config reload never changes who answers."""
    authority = prompt_authority()
    if _get_approval_config().get("approvers_only") is True:
        authority["approvers_only"] = True
    return authority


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
    (load_config_readonly contract) — callers must not mutate it or any nested structure.
    A :class:`FailedConfigRead` (same contents) when this read cannot vouch for ``approvals.deny``
    (:func:`_deny_rules_unverifiable`) or failed outright: the deny floor blocks on it, and every
    reader gets its answer from this one read (#165098)."""
    try:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly()
        approvals = config.get("approvals", {}) or {}
        if _deny_rules_unverifiable(config):
            return FailedConfigRead(approvals, error=RuntimeError("approvals.deny rules could not be read"))
        return approvals
    except Exception as e:
        logger.warning("Failed to load approval config: %s", e, exc_info=True)
        return FailedConfigRead(error=e)


# A ``deny`` mapping key in the usual YAML spellings (block, flow, quoted), comments included: a parse
# failure leaves only the raw text, and a false hit costs a block until the file is fixed. Escaped
# double-quoted keys (``"d\x65ny"``) and an explicit ``? deny`` key followed by a comment are missed.
_DENY_KEY_RE = re.compile(r"""(?<![\w-])["']?deny["']?\s*:""")
# The same for ``tools``, also a stock top-level key (Tool Search) and an MCP server's include list: a hit
# is cleared only when it provably sits under one of those two top-level keys (:func:`_may_declare_tool_rules`).
_TOOLS_KEY_RE = re.compile(r"""(?<![\w-])["']?tools["']?\s*:""")
# The only top-level keys whose ``tools`` keys are cleared: Tool Search's own block and the MCP server map.
_STOCK_TOOLS_PARENTS = frozenset({"tools", "mcp_servers"})
# Every YAML line break (1.1 included), so the line view below is the parser's.
_LINE_BREAK_RE = re.compile(r"\r\n?|[\x85\u2028\u2029]")
# A plain top-level mapping key: unquoted or simply quoted, no escapes, tags, ``?`` or anchors.
_TOP_KEY_RE = re.compile(r"""(["']?)([A-Za-z0-9_.-]+)\1[ \t]*:(?=[ \t]|$)""")
# A quoted scalar starting where a scalar can start (``Bob's`` is no quote); single-line only.
_QUOTED_SCALAR_RE = re.compile(r"""(?<![^\s\[{,:])(?:"[^"\\]*(?:\\.[^"\\]*)*"|'[^']*(?:''[^']*)*')""")
_STRAY_QUOTE_RE = re.compile(r"""(?<![^\s\[{,:])["']""")
_COMMENT_RE = re.compile(r"(?:^|(?<=\s))#.*")
# An anchor, which lets an alias or merge key elsewhere graft this content under ``approvals``.
_ANCHOR_RE = re.compile(r"(?<![^\s\[{,:])&[^\s\[\]{},&]")
_BLOCK_SCALAR_RE = re.compile(r"(?:^\s*(?:-\s+)?|:\s+)[|>][-+0-9]*\s*$")


def _may_declare_tool_rules(text: str) -> bool:
    """Whether raw config text could declare ``approvals.tools``. Every ``tools`` key the plain key check
    finds counts unless the line view proves it sits under the top-level ``tools`` (Tool Search) or
    ``mcp_servers`` key; comment lines and block-scalar text are no keys. Anything the line view cannot
    settle counts: a key split from its colon (``? tools`` / ``:``), a hit under any other top-level key or
    one that is not a plain name (escaped, tagged, explicit ``?``, a root indented under nothing), and every
    hit after a tab indent, an open flow collection or an unclosed quote, where the scan stops (so no later
    line reads as a comment or a block scalar); an anchor anywhere counts every hit. A block scalar's text
    is the lines indented deeper than its header's key, past any ``- `` entries (``- key: |``). Never true
    without a hit, so it only narrows what the ``tools`` key alone blocked. One pass over the lines."""
    text = _LINE_BREAK_RE.sub("\n", text)
    hits = list(_TOOLS_KEY_RE.finditer(text))
    if not hits:
        return False
    if any("\n" in hit.group() for hit in hits):
        return True
    hit_lines, line_no, pos = set(), 0, 0
    for hit in hits:
        line_no += text.count("\n", pos, hit.start())
        pos = hit.start()
        hit_lines.add(line_no)
    last_hit = line_no
    top_key: str | None = None
    scalar_key: int | None = None  # a block scalar's header: its text sits deeper than this column
    for index, line in enumerate(text.split("\n")):
        body = line.lstrip(" ")
        indent = len(line) - len(body)
        if scalar_key is not None:
            if not body.strip() or indent > scalar_key:
                continue  # block-scalar text: a string, never a key
            scalar_key = None
        if not body.strip() or body[0] == "#":
            continue
        if body[0].isspace():
            return last_hit >= index  # a tab (or other) indent: the nesting is unknown from here on
        if indent == 0:
            key = _TOP_KEY_RE.match(line)
            top_key = key.group(2) if key else None
        if index in hit_lines and top_key not in _STOCK_TOOLS_PARENTS:
            return True
        bare = _QUOTED_SCALAR_RE.sub('""', line)
        if _STRAY_QUOTE_RE.search(_COMMENT_RE.sub("", bare.replace('""', ""))):
            return last_hit > index  # a quoted scalar continues on later lines
        bare = _COMMENT_RE.sub("", bare)
        if _ANCHOR_RE.search(bare):
            return True
        depth = 0
        for ch in bare:
            depth += (ch in "[{") - (ch in "]}")
            if depth < 0:
                break
        if depth:
            return last_hit > index  # a flow collection spans lines
        if _BLOCK_SCALAR_RE.search(bare):
            scalar_key = len(line) - len(line.lstrip(" -"))  # the key's column, past any ``- `` entries
    return False


def _deny_rules_unverifiable(config) -> bool:
    """True when *config* (one loader result) cannot vouch for the operator's ``approvals.deny`` /
    ``approvals.tools`` rules: the loader served defaults for a config.yaml it could not read or parse (no
    last-known-good) whose text may declare rules. Those rules are documented as never bypassable,
    so a lost list must not read as an empty one. A file that cannot declare rules stays usable;
    one that cannot be read at all (EACCES, EIO), or a non-file backend, cannot be ruled out."""
    if not (isinstance(config, FailedConfigRead) and config.fallback == "defaults"):
        return False
    if not get_config_backend().supports_file_tooling():
        return True  # a non-file user layer leaves no text to inspect
    try:
        text = get_config_path().read_text(encoding="utf-8-sig", errors="replace")  # config-reader: ok — only raw text survives a failed parse
    except OSError:
        return True
    # NULs: UTF-16/32 (Windows PowerShell 5.1 ``>`` / ``Out-File`` writes UTF-16) or binary bytes, which the
    # loader cannot decode either and whose text hides a key from the checks.
    return "\x00" in text or _DENY_KEY_RE.search(text) is not None or _may_declare_tool_rules(text)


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


def _get_approval_transport_config() -> tuple[str, str | None]:
    """Return explicitly selected transport and fail-closed fallback mode."""
    try:
        from hermes_cli.config import load_config_readonly
        cfg = ((load_config_readonly() or {}).get("security") or {}).get("approval") or {}
        selected = str(cfg.get("transport") or "builtin").strip().lower()
        fallback = str(cfg.get("transport_fallback") or "").strip().lower()
    except Exception:
        # An unreadable/malformed selection must not silently materialize a
        # prompt on a built-in surface the operator may not be watching.
        return "config-error", None
    return selected or "builtin", "builtin" if fallback == "builtin" else None
