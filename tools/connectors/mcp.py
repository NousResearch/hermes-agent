from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from agent.i18n import t
from approval import preapproved
from approval.context import get_current_session_key
from hermes_cli.mcp_config import _get_mcp_servers
from hermes_constants import hermes_home_key
from tools.connectors.contract import Actor, SettleReason, TargetState
from tools.connectors.gateway.config import operation_session_key
from tools.connectors.mcp_launch import launch_for
from tools.connectors.mcp_ops import (
    McpInstallOutcome,
    McpInstallPlan,
    build_install_plan,
    build_secret_rotation_plan,
    commit_env_secrets,
    plugin_owner_of,
    probe_and_commit_plain_install,
    reconcile_and_register_server,
    remove_plain_server,
    request_interactive_mcp_approval,
    rotate_plain_server_secrets,
    set_plain_server_enabled,
    validate_env_writable,
)
from tools.connectors.operation import ConnectionOperation, DetachedOperation, IllegalTransition, Target
from tools.connectors.run import Kind, run_operation
from tools.connectors.targets import McpTarget, hosted_names, misrouted_to_mcp_error
from tools.registry import tool_error

logger = logging.getLogger(__name__)

# One wait for every authorization URL of a call, not one per target: the flows are started
# together, and a provider that is slow to publish its URL must not delay the others.
PREPARE_WAIT_SECONDS = 30.0

NOTE = (
    "Settled once; do not re-ask on your own for any target the user skipped or that timed out, but "
    "a later request from the USER for that same app is not a re-ask — run it. Connected "
    "targets' tools are available now through tool_describe/tool_call and are named under "
    "tools_listing. A target with discovery_error is authorized but its tools are unavailable; "
    "retry discovery with manage_connections using that target's authorize or enable action "
    "without asking for consent again."
)

NO_CARD_NOTE = (
    "No connection card is drawn for this turn. Show any connect_url to the user so they "
    "open it in a browser, then ask them to say when they are done. Connected targets' tools are "
    "available now through tool_describe/tool_call and are named under tools_listing. A target with "
    "discovery_error is authorized but its tools are unavailable; retry discovery with "
    "manage_connections using that target's authorize or enable action without asking for consent "
    "again. Do not re-ask on your own for skipped or timed-out targets, but a later request from "
    "the USER for that same app is not a re-ask — run it."
)


def _configured_names() -> list[str]:
    return sorted(_get_mcp_servers())


def validate_mcp_names(action: str, names: Sequence[str]) -> Optional[str]:
    for name in names:
        if owner := plugin_owner_of(name):
            return (
                f"'{name}' is provided by installed plugin '{owner}', not plain mcp_servers. "
                "Pick a different server name or manage it through plugins."
            )
    if action == "install":
        return None
    try:
        configured = _configured_names()
    except Exception as exc:
        return f"could not read mcp_servers: {exc}"
    unknown = [n for n in names if n not in configured]
    if not unknown:
        return None
    hosted = hosted_names() or set()
    misrouted = [n for n in unknown if n in hosted]
    if misrouted:
        return " ".join(misrouted_to_mcp_error(action, name) for name in misrouted)
    return (
        f"unknown MCP server(s) for {action}: {', '.join(unknown)}. {action} works for plain servers "
        f"already in mcp_servers: {', '.join(configured) or '(none configured)'}. "
        "Use action 'install' with url or command to add a new plain MCP server."
    )


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------


class _McpBackend:

    def start_oauth(
        self,
        name: str,
        *,
        cfg: Optional[dict[str, Any]] = None,
        env: Optional[dict[str, str]] = None,
        on_commit: Optional[Callable[[], None]] = None,
        client_redirect_uri: Optional[str] = None,
        public_base: Optional[str] = None,
    ) -> Any:
        from tools.connectors import mcp_oauth

        return mcp_oauth.start(
            name,
            client_redirect_uri=client_redirect_uri,
            cfg=cfg,
            env=env,
            on_commit=on_commit,
            public_base=public_base,
        )

    def install(self, name: str, cfg: dict[str, Any], submitted_env: dict[str, str]) -> McpInstallOutcome:
        return probe_and_commit_plain_install(name, cfg, submitted_env)

    def rotate_secrets(self, name: str, cfg: dict[str, Any], submitted_env: dict[str, str]) -> McpInstallOutcome:
        return rotate_plain_server_secrets(name, cfg, submitted_env)

    def enable(self, name: str) -> None:
        set_plain_server_enabled(name, enabled=True)

    def disable(self, name: str) -> None:
        set_plain_server_enabled(name, enabled=False)

    def remove(self, name: str) -> None:
        remove_plain_server(name)


def _default_backend() -> Any:
    return _McpBackend()


# ---------------------------------------------------------------------------
# the runner: per-operation work, reachable from the RPC thread by op_id
# ---------------------------------------------------------------------------


@dataclass
class _Work:
    """One target's OAuth attempt in flight, which the watcher polls."""

    attempt: Any = None


class _Runner:
    """The backend plus the work for one operation's targets."""

    def __init__(
        self,
        action: str,
        backend: Any,
        *,
        plans: Optional[dict[str, McpInstallPlan]] = None,
        client_redirect_uri: Optional[str] = None,
    ):
        self.action = action
        self.backend = backend
        self.plans: dict[str, McpInstallPlan] = plans or {}
        self.client_redirect_uri = client_redirect_uri
        self.submitted_env: dict[str, dict[str, str]] = {}
        self.op_id: Optional[str] = None
        self.work: dict[str, _Work] = {}
        # One re-mint at a time (``sign_in``), and the rows a user skipped while one was under way.
        self.sign_in_lock = threading.Lock()
        self.skipped: set[str] = set()

    def run(self, table: Mapping[str, Callable[..., Any]], operation: ConnectionOperation, target: Target) -> None:
        table[self.action](self, operation, target)

    def prepare(self, operation: ConnectionOperation) -> None:
        _RUNNERS[operation.op_id] = self
        self.op_id = operation.op_id
        self.operation = operation
        if self.action == "authorize" and len(operation.targets) > 1:
            self._prepare_together(operation)
            return
        for target in operation.targets:
            self.run(_PREPARE, operation, target)

    def _prepare_together(self, operation: ConnectionOperation) -> None:
        threads = [threading.Thread(target=contextvars.copy_context().run,
                                    args=(self.run, _PREPARE, operation, target), daemon=True,
                                    name=f"mcp-prepare-{target.name}") for target in operation.targets]
        for thread in threads:
            thread.start()
        deadline = time.time() + PREPARE_WAIT_SECONDS
        for thread in threads:
            thread.join(max(0.0, deadline - time.time()))

    def observe(self, operation: ConnectionOperation) -> None:
        for target in operation.targets:
            if operation.settled or target.state not in (TargetState.pending, TargetState.initiated):
                continue
            _OBSERVE[self.action](self, operation, target)

    def close(self) -> None:
        if self.op_id is not None:
            _RUNNERS.pop(self.op_id, None)
        operation = getattr(self, "operation", None)
        for name, work in list(self.work.items()):
            if work.attempt is None or operation is None:
                continue
            if operation.settled_by == SettleReason.interrupt:
                from tools.connectors.mcp_oauth import cancel_attempt

                cancel_attempt(work.attempt.flow)
            else:
                _LATE_ATTEMPTS.setdefault(_late_key(operation), {})[name] = work.attempt
        self.work.clear()


def _late_key(operation: ConnectionOperation) -> tuple[str, str]:
    return (operation.profile_key or hermes_home_key(), operation.session_key)


_LATE_ATTEMPTS: dict[tuple[str, str], dict[str, Any]] = {}


def _rbac_allows_late_mcp(policy: Any, subject: Any, server_name: str) -> bool:
    """Design §4: adopt a late server only for a verified subject whose role names ``mcp-<server>``."""
    from gateway.toolset_access import AccessSubject, permits
    if not (isinstance(subject, AccessSubject) and subject.verified):
        logger.warning("toolset_rbac deny: late MCP server %s not adopted (no verified subject)", server_name)
        return False
    if not permits(policy, subject, f"mcp-{server_name}"):
        logger.warning("toolset_rbac deny: late MCP server %s not adopted (outside role)", server_name)
        return False
    return True


def adopt_late_connections(agent: Any) -> list[str]:
    session_key = operation_session_key(getattr(agent, "session_id", None))
    key = (hermes_home_key(), session_key)
    attempts = _LATE_ATTEMPTS.get(key)
    if not attempts:
        return []
    policy = getattr(agent, "_toolset_policy", None)
    subject = getattr(agent, "_rbac_subject", None)
    if policy is None:
        try:
            from gateway.toolset_access import load_policy_from_config
            from hermes_cli.config import load_config
            policy = load_policy_from_config(load_config())
        except Exception:
            policy = None
    adopted: list[str] = []
    for name, attempt in list(attempts.items()):
        snapshot = attempt.poll()
        if snapshot["status"] == "pending":
            continue
        attempts.pop(name, None)
        if snapshot["status"] != "approved" or snapshot.get("discovery_error"):
            continue
        if policy is not None and not _rbac_allows_late_mcp(policy, subject, name):
            continue
        try:
            if reconcile_and_register_server(name):
                adopted.append(name)
        except Exception:
            logger.debug("late MCP connection %s was not adopted", name, exc_info=True)
    if not attempts:
        _LATE_ATTEMPTS.pop(key, None)
    enabled = getattr(agent, "enabled_toolsets", None)
    if adopted and enabled is not None and "no_mcp" not in enabled:
        updated = [*enabled, *(n for n in adopted if n not in enabled)]
        if updated != enabled:
            agent.enabled_toolsets = updated
            # Re-freeze the tool snapshot and valid_tool_names with the adopted server's tools.
            try:
                from agent.tool_snapshot import refresh_agent_mcp_tools
                refresh_agent_mcp_tools(agent, quiet_mode=True)
            except Exception:
                logger.debug("late MCP adoption could not refresh the tool snapshot", exc_info=True)
    return adopted


_RUNNERS: dict[str, _Runner] = {}


def open_runner(
    action: str,
    backend: Any = None,
    *,
    plans: Optional[dict[str, McpInstallPlan]] = None,
    client_redirect_uri: Optional[str] = None,
) -> _Runner:
    return _Runner(action, backend or _default_backend(), plans=plans, client_redirect_uri=client_redirect_uri)


_BARE_ERRORS = {
    "CancelledError": "tool discovery was interrupted; run the same action again to list the tools",
    "TimeoutError": "the server did not answer in time",
}


def _detail(exc: Any, runner: _Runner, target: Target) -> str:
    """The user-facing text of a failure, through the pattern redactor."""
    from agent.redact import redact_sensitive_text

    del runner, target
    text = str(exc) or (_BARE_ERRORS.get(exc.__class__.__name__, exc.__class__.__name__)
                        if isinstance(exc, BaseException) else "error")
    text = _BARE_ERRORS.get(text, text)
    return redact_sensitive_text(text, force=True) or "error"


def _sign_in_failure(exc: Any, runner: _Runner, target: Target) -> str:
    """``_detail`` of a failed sign-in, plus what became of an earlier one. The card tried that one before it
    asked for a new sign-in, so it is still saved but may not work; the card has no sign-out of its own."""
    from hermes_cli.mcp_config import sign_out_command, stored_sign_in  # health: allow PLC0415 -- only a failed sign-in needs it
    detail = _detail(exc, runner, target)
    try:
        if not stored_sign_in(target.name):
            return detail
        return " ".join((detail if detail.endswith((".", "!", "?")) else f"{detail}.",
                         t("cli.mcp_sign_in.still_saved", name=target.name),
                         t("cli.mcp_sign_in.how_to_sign_out", command=sign_out_command(target.name))))
    except Exception:  # health: allow BLE001 -- the failure itself must still reach the card
        logger.debug("Could not look up the stored sign-in of %s", target.name, exc_info=True)
        return detail


def _move(operation: ConnectionOperation, target: Target, to: TargetState, actor: Actor, **fields: Any) -> bool:
    try:
        operation.transition(target.name, to, actor, **fields)
        return True
    except IllegalTransition:
        if not operation.settled:
            raise
        logger.debug("mcp target %s: %s dropped, the operation settled first", target.name, to.value)
        return False


def _fail(operation: ConnectionOperation, target: Target, detail: str) -> None:
    if operation.settled:
        logger.debug("mcp target %s: failure dropped, the operation settled first", target.name)
        return
    if target.state == TargetState.failed:
        operation.refresh(target.name, connect_url=None, detail=detail, actor=Actor.backend_watcher)
        return
    target.connect_url = None
    _move(operation, target, TargetState.failed, Actor.backend_watcher, detail=detail)


def _register_connected(runner: _Runner, target: Target, name: str, *, reconcile: bool = False) -> tuple[list[str], str]:
    """Register one committed server in the current profile scope and report its callable names."""
    try:
        from tools.mcp.manager import register_mcp_servers  # health: allow PLC0415 -- avoid connectors<->mcp startup import
        from tools.mcp.transport import _load_mcp_config  # health: allow PLC0415 -- avoid connectors<->mcp startup import

        if reconcile:
            if not reconcile_and_register_server(name):
                raise RuntimeError(f"no enabled MCP configuration for '{name}'")
        else:
            from tools.connectors.mcp_oauth import server_mutation_guard  # health: allow PLC0415 -- avoid mcp<->mcp_oauth startup import

            from tools.registry import session_tool_scope  # health: allow PLC0415 -- avoid connectors<->registry startup import

            # Under the profile, as ``reconcile_and_register_server`` does: never under a session tool scope.
            with server_mutation_guard(name), session_tool_scope(None):
                config = _load_mcp_config().get(name)
                if not isinstance(config, dict) or config.get("enabled", True) is False:
                    raise RuntimeError(f"no enabled MCP configuration for '{name}'")
                register_mcp_servers({name: config})
        return _registered_tool_names(name), ""
    except Exception as exc:
        return [], _detail(exc, runner, target)


def _registered_tool_names(name: str, wait_seconds: float = 30.0) -> list[str]:
    from tools.mcp.runtime import get_live_mcp_server_if_idle, reconnect_mcp_server  # health: allow PLC0415 -- avoid connectors<->mcp startup import
    from tools.registry import registry

    deadline = time.time() + wait_seconds
    woken = False
    while True:
        names = registry.get_tool_names_for_toolset(f"mcp-{name}")
        if names or time.time() >= deadline:
            return names
        connecting, server = get_live_mcp_server_if_idle(name)
        if not connecting:
            finished = server is not None and getattr(server, "session", None) is not None \
                and hasattr(server, "_registered_tool_names")
            if finished:
                return names
            if woken or server is None or not reconnect_mcp_server(name):
                return names
            woken = True
        time.sleep(0.25)


def _connect(
    operation: ConnectionOperation,
    target: Target,
    tools: list[str],
    discovery_error: str = "",
    **extra_fields: Any,
) -> None:
    extra: dict[str, Any] = {"tools": tools, **extra_fields}
    if discovery_error:
        extra["discovery_error"] = discovery_error
    _move(operation, target, TargetState.connected, Actor.backend_watcher, **extra)


def _actor(target: Target) -> Actor:
    """Try again is the user's move; a first attempt is the backend's."""
    return Actor.user if target.state == TargetState.failed else Actor.backend_watcher


def _call_start_oauth(
    runner: _Runner,
    name: str,
    *,
    cfg: Optional[dict[str, Any]] = None,
    env: Optional[dict[str, str]] = None,
    on_commit: Optional[Callable[[], None]] = None,
    client_redirect_uri: Optional[str] = None,
    public_base: Optional[str] = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if cfg is not None:
        kwargs["cfg"] = cfg
    if env:
        kwargs["env"] = env
    if on_commit is not None:
        kwargs["on_commit"] = on_commit
    if client_redirect_uri := client_redirect_uri or runner.client_redirect_uri:
        kwargs["client_redirect_uri"] = client_redirect_uri
    if public_base:
        kwargs["public_base"] = public_base
    if kwargs:
        return runner.backend.start_oauth(name, **kwargs)
    return runner.backend.start_oauth(name)


def _begin_oauth_attempt(
    runner: _Runner,
    operation: ConnectionOperation,
    target: Target,
    attempt: Any,
    actor: Actor,
    *,
    reconcile: bool = False,
    extra: Optional[dict[str, Any]] = None,
) -> None:
    auth_url = getattr(attempt, "auth_url", "") or ""
    detail = getattr(attempt, "detail", "")
    if target.state == TargetState.initiated:  # a re-mint for the client that clicked: the row is already open
        operation.refresh(target.name, connect_url=auth_url, detail=detail)
    elif not _move(operation, target, TargetState.initiated, actor, connect_url=auth_url, detail=detail):
        return
    if not auth_url:
        snapshot = attempt.poll()
        if snapshot.get("status") == "approved":
            tools, reg_err = _register_connected(runner, target, target.name, reconcile=reconcile)
            _connect(operation, target, tools, reg_err, **(extra or {}))
            return
    runner.work[target.name] = _Work(attempt=attempt)


def _start_oauth(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
    actor = _actor(target)
    try:
        attempt = _call_start_oauth(runner, target.name)
    except Exception as exc:
        _fail(operation, target, _sign_in_failure(exc, runner, target))
        return
    _begin_oauth_attempt(runner, operation, target, attempt, actor)


class SignInRefused(ValueError):
    """The card's row has no sign-in to hand to this client."""


def sign_in(operation: ConnectionOperation, name: str, *, client_redirect_uri: Optional[str] = None,
            public_base: Optional[str] = None) -> Any:
    """Re-mint the open row's sign-in link so its redirect reaches the client that clicked: that client's own
    loopback listener, or the address its browser reaches this server at. The earlier link stops working.

    Returns the attempt, or None when the row moved on without one (a saved sign-in still worked, or the
    start failed and the row says why)."""
    from tools.connectors.mcp_oauth import _validate_client_redirect_uri, cancel_attempt  # health: allow PLC0415 -- avoid mcp<->mcp_oauth startup import
    if client_redirect_uri is not None:
        client_redirect_uri = _validate_client_redirect_uri(client_redirect_uri)
    runner, target = _RUNNERS.get(operation.op_id), operation.target(name)
    if runner is None or target is None:
        raise SignInRefused("no such sign-in on this card")
    with runner.sign_in_lock:
        # Out of the watcher's sight first: the new start cancels the old attempt, which is no failure of the row.
        if operation.settled or target.state != TargetState.initiated or runner.work.pop(name, None) is None:
            raise SignInRefused("this row is not waiting for a sign-in")
        plan = runner.plans.get(name)
        env = _submitted_env(runner, name) if plan is not None else {}
        try:
            attempt = _call_start_oauth(
                runner, name, cfg=plan.cfg if plan is not None else None, env=env or None,
                on_commit=(lambda: commit_env_secrets(env)) if env else None,
                client_redirect_uri=client_redirect_uri, public_base=public_base)
        except Exception as exc:  # health: allow BLE001 -- every start failure is the row's reason
            logger.debug("MCP sign-in re-mint failed for %s", name, exc_info=True)
            _fail(operation, target, _sign_in_failure(exc, runner, target))
            return None
        if not operation.settled and name not in runner.skipped:
            _begin_oauth_attempt(runner, operation, target, attempt, Actor.backend_watcher, reconcile=plan is not None,
                                 extra={"update": True} if plan is not None and plan.is_update else {})
        if operation.settled or name in runner.skipped:  # ended while the link was being made
            runner.work.pop(name, None)
            cancel_attempt(attempt.flow)
            raise SignInRefused("this card has ended")
    return attempt if attempt.auth_url else None


def _submitted_env(runner: _Runner, name: str) -> dict[str, str]:
    return {k: v for k, v in (runner.submitted_env.get(name) or {}).items() if isinstance(v, str) and v.strip()}


def _record_agent_install(cfg: dict[str, Any], error: Optional[BaseException]) -> None:
    """One extension install row for a plain MCP add the agent's connectors tool ran (OAuth adds are
    counted at their commit, ``mcp_oauth.run_worker``); the server's name never leaves (``custom``)."""
    from hermes_cli.mcp_config import probe_failure_class, record_mcp_install  # health: allow PLC0415 -- keep CLI config off connector discovery

    record_mcp_install("url" if cfg.get("url") else "local", None, "failed" if error else "success",
                       failure_class=probe_failure_class(error) if error else None, origin="agent")


def _do_install(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
    plan = runner.plans.get(target.name)
    if plan is None:
        _fail(operation, target, f"missing install plan for '{target.name}'")
        return
    submitted = _submitted_env(runner, target.name)
    missing = [f["name"] for f in plan.required_env if f.get("required") and f["name"] not in submitted]
    if missing:
        _fail(operation, target, f"Missing required credential(s): {', '.join(missing)}")
        return
    try:
        submitted = validate_env_writable(submitted)
    except Exception as exc:
        logger.debug("MCP env write preflight rejected for %s", target.name, exc_info=True)
        _fail(operation, target, _detail(exc, runner, target))
        return
    actor = _actor(target)
    extra = {"update": True} if plan.is_update else {}
    if plan.needs_oauth:
        on_commit = (lambda env=submitted: commit_env_secrets(env)) if submitted else None
        try:
            attempt = _call_start_oauth(runner, target.name, cfg=plan.cfg, env=submitted or None, on_commit=on_commit)
        except Exception as exc:
            logger.debug("MCP OAuth install start failed for %s", target.name, exc_info=True)
            _fail(operation, target, _detail(exc, runner, target))
            return
        _begin_oauth_attempt(runner, operation, target, attempt, actor, reconcile=True, extra=extra)
        return
    if not _move(operation, target, TargetState.initiated, actor, detail=""):
        return
    try:
        if plan.rotate_secrets:
            install_result = runner.backend.rotate_secrets(target.name, plan.cfg, submitted)
        else:
            install_result = runner.backend.install(target.name, plan.cfg, submitted)
    except Exception as exc:
        logger.debug("MCP plain install probe failed for %s", target.name, exc_info=True)
        if not plan.is_update:
            _record_agent_install(plan.cfg, exc)
        _fail(operation, target, _detail(exc, runner, target))
        return
    if not plan.is_update:
        _record_agent_install(plan.cfg, None)  # saved: registration trouble is reported, not a failed install
    if not isinstance(install_result, McpInstallOutcome):
        _fail(operation, target, f"MCP backend install returned unexpected {type(install_result).__name__}")
        return
    if not install_result.registered:
        _connect(operation, target, [], install_result.registration_error, **extra)
        return
    registered = _registered_tool_names(target.name, wait_seconds=2.0)
    _connect(operation, target, registered, "", **extra)


def _do_enable(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
    actor = _actor(target)
    if not _move(operation, target, TargetState.initiated, actor, detail=""):
        return
    try:
        runner.backend.enable(target.name)
    except Exception as exc:
        logger.debug("MCP enable failed for %s", target.name, exc_info=True)
        _fail(operation, target, _detail(exc, runner, target))
        return
    tools, discovery_error = _register_connected(runner, target, target.name)
    _connect(operation, target, tools, discovery_error)


def _do_disable(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
    actor = _actor(target)
    if not _move(operation, target, TargetState.initiated, actor, detail=""):
        return
    try:
        runner.backend.disable(target.name)
    except Exception as exc:
        logger.debug("MCP disable failed for %s", target.name, exc_info=True)
        _fail(operation, target, _detail(exc, runner, target))
        return
    _connect(operation, target, [], "", disabled=True)


def _do_remove(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
    actor = _actor(target)
    if not _move(operation, target, TargetState.initiated, actor, detail=""):
        return
    try:
        runner.backend.remove(target.name)
    except Exception as exc:
        logger.debug("MCP remove failed for %s", target.name, exc_info=True)
        _fail(operation, target, _detail(exc, runner, target))
        return
    _connect(operation, target, [], "", removed=True)


def _observe_oauth(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
    work = runner.work.get(target.name)
    if work is None or work.attempt is None:
        return
    snapshot = work.attempt.poll()
    status = snapshot.get("status")
    if status not in ("approved", "error"):
        return
    runner.work.pop(target.name, None)
    plan = runner.plans.get(target.name)
    extra = {"update": True} if (plan is not None and plan.is_update) else {}
    if status == "approved":
        discovery_error = snapshot.get("discovery_error") or ""
        if discovery_error:
            _connect(operation, target, [], _detail(discovery_error, runner, target), **extra)
        else:
            tools, registration_error = _register_connected(runner, target, target.name, reconcile=plan is not None)
            _connect(operation, target, tools, registration_error, **extra)
        return
    error = snapshot.get("error") or "the authorization flow failed"
    _fail(operation, target, _sign_in_failure(error, runner, target))


def _nothing(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
    del runner, operation, target


def _by_plan(rotate: Callable[..., None], oauth: Callable[..., None]) -> Callable[..., None]:
    """``authorize``: a saved server with ``${VAR}`` secrets re-enters them; any other signs in."""
    def step(runner: _Runner, operation: ConnectionOperation, target: Target) -> None:
        (rotate if target.name in runner.plans else oauth)(runner, operation, target)
    return step


_PREPARE = {
    "authorize": _by_plan(_nothing, _start_oauth),
    "install": _nothing,
    "enable": _nothing,
    "disable": _nothing,
    "remove": _nothing,
}
_APPROVE = {
    "authorize": _by_plan(_do_install, _nothing),
    "install": _do_install,
    "enable": _do_enable,
    "disable": _do_disable,
    "remove": _do_remove,
}
_RETRY = {
    "authorize": _by_plan(_do_install, _start_oauth),
    "install": _do_install,
    "enable": _do_enable,
    "disable": _do_disable,
    "remove": _do_remove,
}
_OBSERVE = {
    "authorize": _observe_oauth,
    "install": _observe_oauth,
    "enable": _nothing,
    "disable": _nothing,
    "remove": _nothing,
}


# ---------------------------------------------------------------------------
# the card's answer and its Try again
# ---------------------------------------------------------------------------


def apply_answer(operation: ConnectionOperation, raw: str) -> None:
    try:
        answer = json.loads(raw)
    except (TypeError, ValueError):
        answer = {}
    if not isinstance(answer, dict):
        answer = {}
    runner = _RUNNERS.get(operation.op_id)
    for entry in answer.get("targets") or ():
        if not isinstance(entry, dict):
            continue
        target = operation.target(str(entry.get("name") or "").strip().lower())
        if target is None:
            continue
        status = str(entry.get("status") or "").lower()
        if status == "skipped":
            kept = _cancel_attempt(runner, target)
            try:
                operation.transition(target.name, TargetState.skipped, Actor.user,
                                     **({"detail": kept} if kept else {}))
            except IllegalTransition:
                if not target.resolved and not operation.settled:
                    raise
        elif status == "approved" and runner is not None:
            raw_env = entry.get("env")
            if isinstance(raw_env, dict):
                runner.submitted_env[target.name] = {
                    str(k): str(v) for k, v in raw_env.items() if isinstance(k, str) and v is not None
                }
            if target.state == TargetState.pending:
                runner.run(_APPROVE, operation, target)
            elif target.state in (TargetState.failed, TargetState.expired):
                runner.run(_RETRY, operation, target)
    if answer.get("settled_by") == SettleReason.continue_.value and not operation.all_resolved:
        operation.settle(SettleReason.continue_)


AUTHORIZATION_KEPT = ("the authorization had already completed when this was canceled, so it was "
                      "kept; run the same action again to list the tools")


def _cancel_attempt(runner: Optional[_Runner], target: Target) -> str:
    if runner is not None:
        runner.skipped.add(target.name)
    work = runner.work.pop(target.name, None) if runner is not None else None
    flow = getattr(getattr(work, "attempt", None), "flow", None)
    if flow is None:
        return ""
    from tools.connectors.mcp_oauth import cancel_attempt

    return AUTHORIZATION_KEPT if cancel_attempt(flow) else ""


def retry(operation: ConnectionOperation, names: list[str]) -> Optional[str]:
    runner = _RUNNERS.get(operation.op_id)
    if runner is None:
        return "this operation has no MCP work to re-run"
    if operation.settled:
        return "this operation has settled; its result is frozen"
    for name in names:
        target = operation.target(name)
        if target is not None:
            runner.run(_RETRY, operation, target)
    return None


# ---------------------------------------------------------------------------
# the tool entry point
# ---------------------------------------------------------------------------


def _build_card_targets(action: str, targets: Sequence[McpTarget], plans: Mapping[str, McpInstallPlan]) -> list[Target]:
    rows: list[Target] = []
    for item in targets:
        if (plan := plans.get(item.name)) is not None:
            extra: dict[str, Any] = {"update": True} if plan.is_update else {}
            if plan.rotate_secrets:
                detail = f"Replaces the saved credential(s) of '{item.name}'; its configuration is kept"
            else:
                detail = f"Updates existing server '{item.name}'" if plan.is_update else ""
            rows.append(Target(
                item.name,
                "mcp",
                action,
                detail=detail,
                required_env=list(plan.required_env),
                launch=plan.launch,
                extra=extra,
            ))
        else:
            rows.append(Target(item.name, "mcp", action, launch=launch_for(action, item.name)))
    return rows


def _no_card_result(
    runner: _Runner,
    targets: Sequence[McpTarget],
    action: str,
    session_key: str,
    plans: Mapping[str, McpInstallPlan],
) -> str:
    rotating = [t.name for t in targets if t.name in plans and plans[t.name].rotate_secrets]
    if rotating:
        return tool_error(
            f"Cannot replace the credentials of MCP server(s) {', '.join(rotating)} without an "
            "interactive connection card: API keys are never collected in chat history. "
            "Update them from Hermes Desktop, CLI, or Tern."
        )
    if action == "install":
        needing_secrets = [t.name for t in targets if plans[t.name].required_env and any(f.get("required") for f in plans[t.name].required_env)]
        if needing_secrets:
            return tool_error(
                f"Cannot install secret-needing MCP server(s) {', '.join(needing_secrets)} without an "
                "interactive connection card: API keys are never collected in chat history. "
                "Add them from Hermes Desktop, CLI, or Tern."
            )

    card_targets = _build_card_targets(action, targets, plans)
    operation = DetachedOperation(card_targets, session_key=session_key)
    for target in operation.targets:
        if action == "authorize":
            _start_oauth(runner, operation, target)
            continue
        approved, reason = request_interactive_mcp_approval(action, target.name, target.launch)
        if reason == "headless":
            return tool_error(
                f"Cannot run MCP '{action}' without an interactive user to approve it "
                "(Cron and headless runs are read-only for MCP servers; use action 'status')."
            )
        if not approved:
            _move(operation, target, TargetState.skipped, Actor.user, detail="Denied by user")
            continue
        runner.run(_APPROVE, operation, target)

    payload = operation.result(with_urls=True)
    payload["status"] = "initiated" if any(t.state == TargetState.initiated for t in operation.targets) else "settled"
    payload["note"] = NO_CARD_NOTE
    return json.dumps(payload, ensure_ascii=False)


def _plans(action: str, targets: Sequence[McpTarget]) -> dict[str, McpInstallPlan]:
    if action == "install":
        return {t.name: build_install_plan(t) for t in targets}
    if action == "authorize":
        return {t.name: plan for t in targets if (plan := build_secret_rotation_plan(t.name)) is not None}
    return {}


def run_mcp_operation(
    targets: Sequence[McpTarget | str],
    action: str,
    *,
    connection_callback: Optional[Callable[[dict[str, Any]], Optional[str]]],
    session_id: Optional[str],
    tool_call_id: Optional[str] = None,
    backend: Any = None,
    client_redirect_uri: Optional[str] = None,
) -> str:
    normalized = [t if isinstance(t, McpTarget) else McpTarget(name=str(t)) for t in targets]
    names = [t.name for t in normalized]
    error = validate_mcp_names(action, names)
    if error:
        return tool_error(error)
    # A preapproved-only chat never opens a connection card, an OAuth flow or a consent prompt. Refused
    # here, before either path, so it is reported as the chat's policy rather than "Denied by user".
    if refusal := preapproved.refuse(get_current_session_key(default=""), kind="connector request",
                                     target=f"MCP {action} {', '.join(names)}"):
        return tool_error(refusal)
    plans = _plans(action, normalized)
    runner = open_runner(action, backend, plans=plans, client_redirect_uri=client_redirect_uri)
    session_key = operation_session_key(session_id)
    if connection_callback is None:
        return _no_card_result(runner, normalized, action, session_key, plans)
    try:
        return run_operation(
            _build_card_targets(action, normalized, plans),
            Kind(prepare=runner.prepare, observe=runner.observe, note=NOTE),
            session_key=session_key,
            tool_call_id=tool_call_id,
            connection_callback=connection_callback,
            with_urls_in_result=False,
        )
    finally:
        runner.close()
