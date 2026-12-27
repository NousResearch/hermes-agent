"""The session a plugin hook or tool is running for, read from the turn's task-local context.

Plugin hooks and tools run in the gateway process, whose own cwd is the install root and is shared
by every session (it is never ``os.chdir``-ed). These read the calling session's key, client surface
and recorded working directory instead.
"""
from __future__ import annotations

import os


def _active_policy():
    from gateway.session_policy import active_policy
    return active_policy()


def session_key() -> str:
    """Route key of the session whose turn is running in this context, ``""`` outside one."""
    from gateway.session_context import get_session_env
    return get_session_env("HERMES_SESSION_KEY", "")


def session_surface() -> str:
    """``cli``/``tui``/``desktop``/``acp`` for a local session's turn, the messaging platform
    (``telegram``, ``discord``, ...) for a chat's turn, ``""`` outside any session."""
    policy = _active_policy()
    if policy is not None:
        return policy.platform
    from gateway.session_context import get_session_env
    return get_session_env("HERMES_SESSION_PLATFORM", "")


def session_client() -> dict | None:
    """The client that created the calling local session, as it declared itself on ``session.create``:
    a copy of ``{"name": ..., "version": ...}`` (``version`` only when sent). ``None`` outside a local
    session, for a messaging chat, and for a client that sent no ``client`` (Ink, Desktop, the CLI and
    ACP today). A label the client chose, not an authentication: never grant anything on it.
    Under ``plugins.isolation: host`` the plugin's own process has no session context; read
    ``info["client"]`` in a prompt section there."""
    from gateway.session_client import policy_client
    return policy_client(_active_policy())


def turn_client() -> dict | None:
    """The client that submitted the turn running in this context, as its connection announced
    itself (``client.capabilities``): a copy of ``{"name": ..., "version": ..., "kind": ...}``
    (``version`` / ``kind`` only when sent; a kind this Hermes does not know is left out). ``None``
    outside a turn, in a delegated child (it runs in its parent turn's context, not under an admission
    of its own), for a client that announced nothing, and for a messaging, cron or other automation
    turn. Answers only inside the gateway process: under ``plugins.isolation: host`` it is always
    ``None`` in the plugin's own process, where ``ctx.turn_client()`` asks the gateway instead. A label
    the client chose, not an authentication: never grant anything on it."""
    if _in_delegated_child():
        return None
    from gateway.session_surface import surface_turn_client
    return surface_turn_client()


def turn_origin() -> str | None:
    """The Hermes producer of the turn running in this context, the pair of ``turn_client()``, named
    only where Hermes knows it: ``"process_notification"`` for a turn a background process's
    completion, watch match or liveness tick started, ``"delegation_result"`` for an async
    delegation's result re-entering its parent, ``"kanban_wake"`` for a Kanban card's terminal event
    waking its subscriber. ``None`` for every other turn, whoever started it:
    a message typed in a client or sent on a messaging chat, an API request, a Bot Chat delivery or
    ``hermes peer dm``, a restart's resume of an interrupted turn, a goal continuation, cron, ``/loop``
    ticks and other automation wakes, a message a plugin injected, and a steer or interrupt text run as the
    next turn. ``None`` too outside a turn, in a delegated child, in a detached fork (``fork_origin()``
    non-empty: a plugin fork, a side question, a background review runs its own prompt in a copy of the
    turn's context) and in a managed worker. New values may be added: compare against the ones you
    handle. A person's input that joins the running turn (an accepted steer or redirect, from a client's
    Steer, ``/steer``, ``session.steer``/``session.redirect`` or a busy chat message) makes it ``None``
    for the rest of that turn: the reply now answers the person too. Answers only inside the gateway
    process: under ``plugins.isolation: host`` it is always ``None`` in the plugin's own process, where
    ``ctx.turn_origin()`` asks the gateway instead."""
    if _in_delegated_child() or fork_origin():
        return None
    from gateway.session_context import bound_turn_origin
    return bound_turn_origin()


def webhook_delivery_platforms() -> tuple[str, ...] | None:
    """Where a webhook-triggered turn running in this context already delivers its reply: the
    route's validated target names, lower-cased, each once, in the route's order (``("push",)``,
    ``("telegram",)``, ``("github_comment",)``). ``()`` for a route that only logs (``deliver: log``).
    ``None`` for every turn no webhook route produced, outside a turn, in a delegated child, in a
    detached fork (``fork_origin()`` non-empty) and in a managed worker. Only target names: never
    secrets, chat ids, thread ids or the route's other delivery settings, and never read from the
    webhook subscription or config files. Use it to skip a notification of your own when the webhook
    turn already delivers to your platform. Answers only inside the gateway process: under
    ``plugins.isolation: host`` it is always ``None`` in the plugin's own process, where
    ``ctx.webhook_delivery_platforms()`` asks the gateway instead."""
    if _in_delegated_child() or fork_origin():
        return None
    from gateway.session_context import bound_webhook_delivery_platforms
    return bound_webhook_delivery_platforms()


def session_viewers() -> list[dict]:
    """The clients attached to the calling session right now, one dict per connection:
    ``{"name", "kind"}`` (``None`` when the connection announced nothing), ``"idle_seconds"`` since the
    user's last input there (``None`` when none was ever seen for this session), ``"basis"`` (``"system"``:
    the device's idle clock, ``"page"``: input inside the Hermes window, ``"input"``: only what this
    gateway saw, ``None`` with no input), ``"can_alert"`` (whether that client can get the user's
    attention itself; ``None`` while no report of that client counts for this session, and a report
    that leaves it out says ``True``), and ``"connection_id"`` (opaque string identifying the live
    transport). The calling session is the one this context bound: a
    turn's, or the one a plugin's own slash command was typed in (no turn runs there, so
    ``turn_client()`` is ``None``). ``[]`` when none is bound (a context that bound only a route, such
    as a session open or a built-in slash command), in a delegated child, in a managed worker, and
    when the session is not live. Answers only inside the gateway process: under
    ``plugins.isolation: host`` it is always ``[]`` in the plugin's own process (no gateway there),
    where ``ctx.session_viewers()`` asks the gateway instead. Labels and reports the clients chose,
    not an authentication: never grant anything on them."""
    from gateway.session_context import bound_session_env, bound_session_key
    # Only what this context bound, never ``os.environ``: the live session the turn runner itself
    # binds (``TurnRunner._approval_owner``) and a plugin command's scope binds the same way: a local
    # session's chat id is its canonical id, any other runs under its logical owner. The live session
    # must also answer to the bound route, so another session's id can never be borrowed.
    route = bound_session_key()
    local = bound_session_env("HERMES_SESSION_PLATFORM") == "local"
    session_id = bound_session_env("HERMES_SESSION_CHAT_ID" if local else "HERMES_SESSION_ID")
    authority = _turn_authority() if route and session_id and not _in_delegated_child() else None
    if authority is None:
        return []
    if not local:
        session_id = authority.logical_owner(session_id)
    live = authority.sessions.get(session_id)
    if live is None or live.route != route:
        return []
    from gateway.session_presence import viewers
    return viewers(authority, session_id)


def active_clients() -> list[dict]:
    """Every client connection currently live on this gateway process, one dict per transport:
    ``{"name", "kind"}`` (``None`` when the connection announced nothing), ``"idle_seconds"`` since
    the user's last input on that connection (``None`` when none was ever seen), ``"basis"``
    (``"system"``: the device's idle clock, ``"page"``: input inside the Hermes window, ``"input"``:
    only what this gateway saw, ``None`` with no input), ``"can_alert"`` (whether that client can
    get the user's attention itself; ``None`` while no connection-level report is active), and
    ``"connection_id"`` (opaque string identifying the live transport). Unlike
    ``session_viewers()``, this reads connection-level presence across every profile served by this
    gateway rather than only viewers attached to the calling session. ``[]`` in a delegated child,
    in a managed worker, and outside a gateway process. Answers only inside the gateway process:
    under ``plugins.isolation: host`` it is always ``[]`` in the plugin's own process (no gateway
    there), where ``ctx.active_clients()`` asks the gateway instead. Labels and reports the clients
    chose, not an authentication: never grant anything on them."""
    if _in_delegated_child():
        return []
    authority = _turn_authority()
    if authority is None:
        return []
    from gateway.session_presence import active_clients as _active_clients
    return _active_clients(authority)


def session_source() -> str:
    """The label the calling session was created with: its launch policy's ``source``. ``cli``,
    ``tui``, ``gui`` or ``acp`` for a chat opened in that client, ``tool`` for a run a third-party
    integration launched (``hermes chat --source tool``), ``oneshot`` for a finite ``chat -q`` /
    ``-z`` run; any other non-empty value is a label Hermes gives a session it starts itself. It is a
    launch label, not proof that a person is waiting. ``""`` says only that no launch policy is
    bound: outside a session, for a person's messaging chat turn and for a cron run
    (``current_cron_execution`` names that one). A delegated child runs in its parent turn's context
    and reads the parent session's label. Never read from ``os.environ``."""
    policy = _active_policy()
    return policy.source if policy is not None else ""


def in_delegated_child(*, include_subprocesses: bool = False) -> bool:
    """``True`` while the calling code runs for a ``delegate_task`` child. With
    ``include_subprocesses=True``, also ``True`` in a process a delegated child started (Hermes marks
    that process's environment)."""
    from agent.delegation_context import is_delegated_child_context, is_delegated_child_process_context
    return is_delegated_child_process_context() if include_subprocesses else is_delegated_child_context()


def fork_origin() -> str:
    """The running detached fork's label: ``"background_review"``, ``"side_question"``, or
    ``"plugin_fork:<plugin id>"``. ``""`` outside a detached fork, regardless of which skill or
    memory write rules apply. Use ``ctx.fork_origin()`` from a hosted plugin."""
    from agent.turn_facade import detached_fork_origin
    return detached_fork_origin()


def _in_delegated_child():
    """A delegated child runs in a copy of its parent turn's context (stamp and session vars
    included), yet no admission of its own executes there: the turn's facts are not the child's."""
    from agent.delegation_context import is_delegated_child_context
    return is_delegated_child_context()


def _turn_authority():
    """The session authority of the profile this turn runs under, the lookup ``TurnRunner`` binds its
    owner with: the active runtime scope's, never the launch profile's for a routed one. ``None``
    with no gateway in this process (CLI, managed worker, plugin host)."""
    from gateway.run import _gateway_runner_ref
    from gateway.session_authorities import active_authority
    runner = _gateway_runner_ref()
    return active_authority(runner) if runner is not None else None


def session_cwd() -> str:
    """The calling session's recorded working directory (a local session's workspace, else the
    profile's terminal cwd), ``""`` when it has none. Never the gateway process's own cwd.
    In ingress hooks (``pre_gateway_dispatch``), which run before any session, it is the profile's
    terminal cwd, not the workspace of the session the message will reach."""
    from agent.runtime_cwd import scope_terminal_cwd, scoped_session_cwd
    policy = _active_policy()
    return scoped_session_cwd() or (policy.cwd if policy is not None else "") or scope_terminal_cwd().strip()


def session_terminal_is_local() -> bool | None:
    """Whether the calling context's effective terminal backend runs on the Hermes host:
    ``True`` for the local backend, ``False`` for a remote/sandbox backend or a hosted scope,
    ``None`` under a terminal policy refusal scope (no reliable policy could be resolved).

    Follows the profile's per-turn terminal scope, frozen session policies and the turn's registered
    task overrides — the same resolution the terminal tool uses — never the gateway process's cwd or
    a bare ``os.environ`` read. In ingress hooks (``pre_gateway_dispatch``), which run before a
    session, it describes the profile's terminal backend. This is context only, not permission to
    run anything locally: a ``True`` result neither makes :func:`session_cwd` a safe path to use nor
    bypasses approval. A plugin that runs an operator-configured command from a cwd should require
    this to be explicitly ``True`` so an SSH/Docker cwd that happens to exist on the host does not
    select the wrong checkout."""
    from terminal_backends.hosted_scope import hosted_scope
    if hosted_scope() is not None:
        return False
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable
    try:
        from terminal_backends.backends import task_env_type
        from terminal_backends.terminal_scope import bound_terminal_task
        from tools.terminal_tool import _get_env_config, resolve_task_overrides

        backend = task_env_type(_get_env_config(), resolve_task_overrides(bound_terminal_task()))
    except TerminalPolicyUnavailable:
        return None
    return str(backend or "").strip().lower() in ("local", "")


def context_surface(manager) -> str:
    """``session_surface()`` for a plugin context: the classic CLI process itself is ``cli``."""
    return "cli" if manager._cli_ref is not None else session_surface()


def context_cwd(manager) -> str:
    """``session_cwd()`` for a plugin context: the classic CLI process keeps its launch directory."""
    return os.getcwd() if manager._cli_ref is not None else session_cwd()
