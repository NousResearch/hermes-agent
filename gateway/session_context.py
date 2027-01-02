"""Session-scoped context variables for the Hermes gateway.

Replaces the old ``os.environ``-based ``HERMES_SESSION_*`` state with task-local ``ContextVar``s
(inherited by ``run_in_executor`` threads), so concurrently handled messages no longer clobber each
other's routing ids.  ``get_session_env`` is a drop-in for ``os.getenv``.
"""

import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

# "Never set here" (falls back to os.environ for CLI/cron) vs "" = explicitly cleared (no fallback).
_UNSET: Any = object()

# Once engaged, the subprocess env bridge treats ContextVars as authoritative and an
# _UNSET var as "no session in THIS task".
_session_context_engaged: bool = False


def engage_session_context() -> None:
    """Mark this process as a session host before a turn can write the shared env mirror."""
    global _session_context_engaged
    _session_context_engaged = True


def session_context_engaged() -> bool:
    """Whether unbound readers must ignore the process-wide session mirror."""
    return _session_context_engaged


# --- Per-task session variables: bound by set_session_vars / cleared to "" by clear_session_vars;
# tuple ORDER is the positional order of ``values`` in set_session_vars (zipped).
# * SCOPE_ID: platform-neutral scope (guild / workspace / Matrix server) so async producers can
#   persist a completion's full routing origin (relay egress guards need it).
# * UI_SESSION_ID: in-process UI tab id, separate from the durable SESSION_ID, so a stale/rotated
#   durable key is not consumed by the wrong poller.
# * MESSAGE_ID: reply anchor keeping notifications inside the originating Telegram topic.
# * CRON_SESSION: tri-state — _UNSET = legacy env fallback; "1" = cron; "" = non-cron, masks env.
_SESSION_VARS = (
    _SESSION_PLATFORM, _SESSION_SOURCE, _SESSION_CHAT_ID, _SESSION_CHAT_TYPE,
    _SESSION_CHAT_NAME, _SESSION_THREAD_ID, _SESSION_USER_ID, _SESSION_USER_ID_ALT,
    _SESSION_USER_NAME, _SESSION_SCOPE_ID, _SESSION_KEY, _SESSION_ID,
    _SESSION_UI_SESSION_ID, _SESSION_MESSAGE_ID, _SESSION_PROFILE, _CRON_SESSION, _SESSION_PARENT_CHAT_ID,
    _SESSION_ACTOR_ID, _SESSION_ACTOR_NAME,
) = tuple(ContextVar(name, default=_UNSET) for name in (
    "HERMES_SESSION_PLATFORM", "HERMES_SESSION_SOURCE", "HERMES_SESSION_CHAT_ID",
    "HERMES_SESSION_CHAT_TYPE", "HERMES_SESSION_CHAT_NAME", "HERMES_SESSION_THREAD_ID",
    "HERMES_SESSION_USER_ID", "HERMES_SESSION_USER_ID_ALT", "HERMES_SESSION_USER_NAME",
    "HERMES_SESSION_SCOPE_ID", "HERMES_SESSION_KEY", "HERMES_SESSION_ID",
    "HERMES_UI_SESSION_ID", "HERMES_SESSION_MESSAGE_ID", "HERMES_SESSION_PROFILE",
    "HERMES_CRON_SESSION", "HERMES_SESSION_PARENT_CHAT_ID",
    # The trusted sender of THIS turn. USER_ID is the session ROUTE (kanban/cron/send_message rebuild
    # routes from it) and is empty in a shared chat (Telegram observe mode); ACTOR is who asked.
    "HERMES_SESSION_ACTOR_ID", "HERMES_SESSION_ACTOR_NAME",
))

# The MessageEvent of the running gateway turn. Another sender's input folded into the running turn
# (steer, redirect) clears its user in place (``absorb_turn_input``); the worker's copied ACTOR vars
# cannot change from outside, so ``get_session_env`` re-reads the actor through it.
_SESSION_TURN_EVENT: ContextVar[Any] = ContextVar("HERMES_SESSION_TURN_EVENT", default=None)
_ACTOR_VAR_NAMES = frozenset({"HERMES_SESSION_ACTOR_ID", "HERMES_SESSION_ACTOR_NAME"})

# Whether this channel can route an ASYNC completion back AFTER the turn ends (see
# ``async_delivery_supported()``).  _UNSET => supported (CLI, contextvar-unaware paths); stateless
# adapters (API server, Kanban workers) opt OUT via ``supports_async_delivery = False`` at bind.
_SESSION_ASYNC_DELIVERY = ContextVar("HERMES_SESSION_ASYNC_DELIVERY", default=_UNSET)

# Request-local proof that the client resumes SessionDB history. No env fallback
# or child-process export: a bound id alone cannot authorize detached delivery.
_SESSION_HISTORY_DELIVERY = ContextVar("HERMES_SESSION_HISTORY_DELIVERY", default=_UNSET)

# The surface committed with the executing admission, written by gateway/session_surface.py. It lives here
# because building a child's environment reads it, also after an update has replaced the checkout.
_surface_turn: ContextVar[dict[str, Any] | None] = ContextVar("surface_turn", default=None)

# Cron auto-delivery vars, set per-job in run_job() so concurrent jobs don't clobber.
_CRON_AUTO_DELIVER_PLATFORM = ContextVar("HERMES_CRON_AUTO_DELIVER_PLATFORM", default=_UNSET)
_CRON_AUTO_DELIVER_CHAT_ID = ContextVar("HERMES_CRON_AUTO_DELIVER_CHAT_ID", default=_UNSET)
_CRON_AUTO_DELIVER_THREAD_ID = ContextVar("HERMES_CRON_AUTO_DELIVER_THREAD_ID", default=_UNSET)

# Legacy env-var name -> ContextVar for get_session_env (_SESSION_ASYNC_DELIVERY deliberately
# absent: it is a bool capability, read via async_delivery_supported).
_VAR_MAP = {var.name: var for var in (
    *_SESSION_VARS, _CRON_AUTO_DELIVER_PLATFORM, _CRON_AUTO_DELIVER_CHAT_ID,
    _CRON_AUTO_DELIVER_THREAD_ID,
)}


def desktop_answers_turn() -> bool:
    """Whether the executing admission came from the Desktop app: its window or its HUD. ``voice-live``
    alone does not say so, the classic CLI submits it too; ``hud_origin`` does."""
    committed = _surface_turn.get() or {}
    return committed.get('surface') in {'desktop', 'hud'} or bool(committed.get('hud_origin'))


def _runtime_cwd(func: str, *args: Any) -> None:
    """Best-effort call of ``agent.runtime_cwd.<func>``; import/runtime failures are ignored."""
    try:
        from agent import runtime_cwd
        getattr(runtime_cwd, func)(*args)
    except Exception:
        pass


def set_current_session_id(session_id: str) -> None:
    """Synchronize ``HERMES_SESSION_ID`` across ContextVar and ``os.environ`` (tools read it
    with an os.environ fallback).  Delegated subagent children (built in the parent process)
    get ONLY the task-local write, or they would clobber the parent's id."""
    _SESSION_ID.set(session_id)
    try:
        from agent.delegation_context import is_delegated_child_context
        if is_delegated_child_context():
            return
    except Exception:
        pass
    os.environ["HERMES_SESSION_ID"] = session_id


@contextmanager
def mask_session_context() -> Iterator[None]:
    """Hide the asking turn and stale env fallback during delivery, keeping the profile."""
    engage_session_context()
    tokens = [var.set("") for var in _VAR_MAP.values() if var is not _SESSION_PROFILE]
    try:
        yield
    finally:
        for token in reversed(tokens):
            token.var.reset(token)


@contextmanager
def scoped_current_session_id(session_id: str | None = None) -> Iterator[None]:
    """Bind a task-local session id and restore the prior value on exit; never touches
    ``os.environ``.  ``session_id=None`` is a pure save/restore boundary."""
    previous = _SESSION_ID.get()
    if session_id is not None:
        _SESSION_ID.set(session_id)
    try:
        yield
    finally:
        _SESSION_ID.set(previous)


@contextmanager
def scoped_turn_actor(event: Any, turn: Any) -> Iterator[None]:
    """Bind *event*'s sender as the actor of a turn run inside an already bound one (a queued follow-up
    drained as the next turn), restoring the outer turn's actor on exit. The sender rides on the event,
    else its source (``MessageEvent.sender_id``). *turn* (the session slot's ``TurnState``) runs *event*
    meanwhile, so a steer or redirect folds into (and clears the actor of) the event read here."""
    actor = event if getattr(event, "user_id", None) is not None else getattr(event, "source", None)
    tokens = ((_SESSION_ACTOR_ID, _SESSION_ACTOR_ID.set(str(getattr(actor, "user_id", None) or ""))),
              (_SESSION_ACTOR_NAME, _SESSION_ACTOR_NAME.set(str(getattr(actor, "user_name", None) or ""))),
              (_SESSION_TURN_EVENT, _SESSION_TURN_EVENT.set(event)))
    try:
        with turn.running_follow_up(event):
            yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


@contextmanager
def scoped_session_platform(platform: str) -> Iterator[None]:
    """Bind only the platform a post-turn voice reply goes to; the finished turn's sender, session key and
    delivery capability stay cleared."""
    token = _SESSION_PLATFORM.set(platform)
    try:
        yield
    finally:
        _SESSION_PLATFORM.reset(token)


@contextmanager
def scoped_session_key(session_key: str) -> Iterator[None]:
    """Bind only the route key of the session a call works for (a hook fired for it outside its
    turn) and restore the prior value on exit; never touches ``os.environ``."""
    token = _SESSION_KEY.set(session_key)
    try:
        yield
    finally:
        _SESSION_KEY.reset(token)


def bound_session_key() -> str:
    """The route key bound in THIS context, ``""`` when none is: no ``os.environ`` fallback, so a
    thread that inherited no context never borrows another session's key."""
    value = _SESSION_KEY.get()
    return "" if value is _UNSET else value


def source_route_metadata(source: Any, metadata: dict | None) -> dict | None:
    """Keep inbound route anchors for durable deliveries after the source is gone."""
    anchors = {key: str(value) for key in ("scope_id", "parent_chat_id")
               if (value := getattr(source, key, None))}
    return {**(metadata or {}), **anchors} if anchors else metadata


def _is_qqbot_source(source: Any) -> bool:
    platform = getattr(source, "platform", None)
    return str(getattr(platform, "value", platform) or "").lower() == "qqbot"


def qqbot_reply_metadata(
    source: Any,
    metadata: dict | None,
    reply_to_message_id: str | None,
    *,
    user_id: Any = _UNSET,
) -> dict | None:
    """Forward QQBot reply anchor and sender id into outbound metadata when anchored."""
    if not _is_qqbot_source(source) or reply_to_message_id is None:
        return metadata
    reply_anchor = str(reply_to_message_id).strip()
    if not reply_anchor:
        return metadata
    merged = dict(metadata or {})
    merged["reply_to_message_id"] = reply_anchor
    resolved_user = getattr(source, "user_id", None) if user_id is _UNSET else user_id
    if resolved_user:
        merged.setdefault("user_id", str(resolved_user))
    return merged


def qqbot_event_reply_metadata(event: Any, metadata: dict | None) -> dict | None:
    """Align QQBot ``user_id`` with *event*'s live actor; omit it after redirect or multi-sender merge."""
    source = getattr(event, "source", None)
    if not _is_qqbot_source(source) or not metadata or "reply_to_message_id" not in metadata:
        return metadata
    override = getattr(event, "reply_anchor_override", None)
    opening_id = getattr(event, "message_id", None)
    if override is not None and (opening_id is None or str(override) != str(opening_id)):
        sender = None
    elif hasattr(event, "sender_id"):
        sender = event.sender_id() or None
    else:
        event_user = getattr(event, "user_id", None)
        sender = (event_user if event_user is not None else getattr(source, "user_id", None)) or None
    updated = {k: v for k, v in metadata.items() if k != "user_id"}
    if sender:
        updated["user_id"] = str(sender)
    return updated


def refresh_qqbot_reply_metadata(
    source: Any, metadata: dict | None, reply_to_message_id: str | None,
) -> dict | None:
    """Re-anchor QQBot metadata after redirect or multi-sender merge without carrying opening ``user_id``."""
    if not _is_qqbot_source(source):
        return metadata
    stripped = {k: v for k, v in (metadata or {}).items() if k not in {"reply_to_message_id", "user_id"}}
    return qqbot_reply_metadata(source, stripped, reply_to_message_id, user_id=None) or None


def set_session_vars(
    platform: str = "", source: str = "", chat_id: str = "", chat_type: str = "",
    chat_name: str = "", thread_id: str = "", user_id: str = "", user_id_alt: str = "",
    user_name: str = "", scope_id: str = "", session_key: str = "", session_id: str = "",
    message_id: str = "", profile: str = "", cwd: str = "", async_delivery: bool = True,
    ui_session_id: str = "", cron_session: Any = _UNSET, parent_chat_id: str = "",
    session_history_delivery: str | None = None, actor_id: str | None = None, actor_name: str | None = None,
    turn_event: Any = None,
) -> list:
    """Set all session context variables and return reset tokens.  Call
    ``clear_session_vars(tokens)`` in a ``finally``; not nestable, clearing resets every var
    to ``""`` rather than restoring prior values (tokens are accepted only for API compat).

    ``session_history_delivery`` declares whether the bound chat id is one the client can address again:
    ``"1"`` (audited producers — explicit session-id header, native API sessions, /v1/runs) or
    ``""`` / omitted (default-deny, #98619).  ``None`` leaves the var at ``_UNSET`` ("never
    declared"), which ``session_history_delivery_supported()`` treats as NOT capable — an omitted declaration
    cannot grant wake authority."""
    engage_session_context()
    values = (
        platform, source, chat_id, chat_type, chat_name, thread_id, user_id, user_id_alt,
        user_name, scope_id, session_key, session_id, ui_session_id, message_id, profile,
        cron_session, parent_chat_id, user_id if actor_id is None else actor_id, user_name if actor_name is None else actor_name,
    )
    tokens = [var.set(value) for var, value in zip(_SESSION_VARS, values)]
    tokens.append(_SESSION_ASYNC_DELIVERY.set(bool(async_delivery)))
    tokens.append(_SESSION_HISTORY_DELIVERY.set(_UNSET if session_history_delivery is None else session_history_delivery))
    tokens.append(_SESSION_TURN_EVENT.set(turn_event))
    _runtime_cwd("set_session_cwd", cwd)
    return tokens


def clear_session_vars(tokens: list) -> None:
    """Mark session context variables as explicitly cleared (``""``, not ``_UNSET``), so
    ``get_session_env`` returns empty instead of stale ``os.environ`` values.  Async-delivery
    goes back to ``_UNSET``: a cleared context is default-supported, not opted-out.  Wake
    capability goes back to ``_UNSET`` too — but for the opposite reason: a cleared context has
    declared nothing, and an undeclared capability FAILS CLOSED (#98619)."""
    for var in _SESSION_VARS:
        var.set("")
    _SESSION_ASYNC_DELIVERY.set(_UNSET)
    _SESSION_HISTORY_DELIVERY.set(_UNSET)
    _SESSION_TURN_EVENT.set(None)
    _runtime_cwd("clear_session_cwd")


def reset_session_vars() -> None:
    """Reset every session var to ``_UNSET`` ("never bound here") for THIS context.  Call at
    the top of a fresh task *before* it binds: ``create_task`` snapshots the context, so B's
    task inherits A's already-set vars and a subprocess spawned before B binds would read A's
    identity.  ``_SESSION_ASYNC_DELIVERY`` and ``_SESSION_HISTORY_DELIVERY`` (outside ``_VAR_MAP``)
    are reset explicitly too."""
    for var in _VAR_MAP.values():
        var.set(_UNSET)
    _SESSION_ASYNC_DELIVERY.set(_UNSET)
    _SESSION_HISTORY_DELIVERY.set(_UNSET)
    _SESSION_TURN_EVENT.set(None)
    _runtime_cwd("clear_session_cwd")


def _bound_session_value(name: str) -> Any:
    """The value of *name*'s ContextVar as this turn sees it, ``_UNSET`` if never bound here. The one
    reader for in-process lookups and child-process env alike, so a script and an approval agree on
    who asked."""
    if name in _ACTOR_VAR_NAMES and getattr(_SESSION_TURN_EVENT.get(), "user_id", None) == "":
        return ""  # another sender's input joined the running turn: it has no single actor any more
    var = _VAR_MAP.get(name)
    return _UNSET if var is None else var.get()


def bound_turn_origin() -> str | None:
    """``MessageEvent.turn_origin`` of the turn this context runs, ``None`` with no turn bound (a
    managed worker, cron, the CLI or a plugin's slash command bind no event)."""
    event = _SESSION_TURN_EVENT.get()
    return event.turn_origin() if event is not None else None


def turn_requester(*, opener: bool = False) -> str | None:
    """Who asked for the turn this context runs: its live actor. ``""``: nobody known (two people's input, or a wake
    nobody is known to have asked for, ``MessageEvent._borrowed_sender``). ``None``: no gateway turn bound.
    *opener*: who sent the message that opened it, whoever joined since."""
    event = _SESSION_TURN_EVENT.get()
    if event is None:
        return None
    if getattr(event, "_borrowed_sender", False) is True:
        return ""
    return _SESSION_ACTOR_ID.get() if opener else bound_session_env("HERMES_SESSION_ACTOR_ID")


def borrowed_sender() -> str:
    """``"1"`` while the user of this context's route is not who asked for its turn: the result of work it starts
    runs as that user and must not name them as the requester. ``""`` otherwise."""
    asked = turn_requester()
    return "1" if asked is not None and str(asked or "") != bound_session_env("HERMES_SESSION_USER_ID") else ""


def bound_turn_client() -> dict[str, Any] | None:
    """``MessageEvent.turn_client`` override recorded when a steer/redirect joined this turn."""
    event = _SESSION_TURN_EVENT.get()
    reader = getattr(event, "turn_client", None)
    return reader() if callable(reader) else None


def bound_webhook_delivery_platforms() -> tuple[str, ...] | None:
    """``MessageEvent.webhook_delivery_platforms`` of the turn this context runs, ``None`` with no
    turn bound or for a turn no webhook route produced."""
    event = _SESSION_TURN_EVENT.get()
    reader = getattr(event, "webhook_delivery_platforms", None)
    return reader() if callable(reader) else None


def turn_replies_on_github(event: Any = None) -> bool:
    """True when the turn this context runs (or *event*, once its context is cleared) posts its reply as
    a PR/issue comment (``deliver: github_comment``): a public page, so only the model's answer may
    reach it."""
    targets = event.webhook_delivery_platforms() if event is not None else bound_webhook_delivery_platforms()
    return "github_comment" in (targets or ())


def bound_session_env(name: str) -> str:
    """``get_session_env`` without the ``os.environ`` fallback: ``""`` when THIS context never bound
    *name*, so a caller outside a turn never reads the process's (or another session's) values."""
    value = _bound_session_value(name)
    return "" if value is _UNSET else value


def get_session_env(name: str, default: str = "") -> str:
    """Read a session var by legacy ``HERMES_SESSION_*`` name; drop-in for os.getenv.  The
    ContextVar wins if ever set here (even to ``""``); else ``os.environ``; else *default*."""
    if (value := _bound_session_value(name)) is not _UNSET:
        return value
    return os.getenv(name, default)


# Surfaces that are not a human chat channel (gateway binds HERMES_SESSION_PLATFORM, CLI/TUI/
# desktop bind HERMES_SESSION_SOURCE, so both are consulted).  Default-deny: an unrecognized
# identity counts as messaging.  Mirrors LOCAL_SESSION_SOURCE_IDS in apps/desktop session-source.ts.
NON_MESSAGING_SESSION_SURFACES = frozenset({
    "", "api_server", "cli", "codex", "desktop", "gateway", "kanban", "local",
    "msgraph_webhook", "tool", "tui", "webhook",
})


def session_is_messaging_surface() -> bool:
    """Whether this turn is delivered over a human messaging channel (checks
    ``HERMES_PLATFORM``, then the session platform, then the session source)."""
    platform = os.getenv("HERMES_PLATFORM") or get_session_env("HERMES_SESSION_PLATFORM", "")
    idents = (platform, get_session_env("HERMES_SESSION_SOURCE", ""))
    idents = (str(v or "").strip().lower() for v in idents)
    return any(ident and ident not in NON_MESSAGING_SESSION_SURFACES for ident in idents)


def declare_stateless_channel() -> None:
    """Declare that this session cannot receive an async background completion.  Unlike
    ``set_session_vars(async_delivery=False)`` this does NOT latch ``_session_context_engaged``
    (flipping the subprocess env bridge), which a one-shot CLI must not do as a side effect.

    See NousResearch/hermes-agent#53027 and #63142.
    """
    _SESSION_ASYNC_DELIVERY.set(False)


def async_delivery_supported() -> bool:
    """Whether the current session can deliver a background completion later.  False for
    stateless channels (:func:`declare_stateless_channel`), Kanban workers
    (``HERMES_KANBAN_TASK``: one-shot subprocesses whose parent disappears after the turn) and
    registered worker processes: a managed worker exits at its turn boundary, so detached work
    it scheduled would be lost (recovered ``unknown``) and its completion queue has no reader."""
    from agent.runtime_session_store import is_worker_process
    if os.environ.get("HERMES_KANBAN_TASK") or is_worker_process():
        return False
    value = _SESSION_ASYNC_DELIVERY.get()
    return True if value is _UNSET else bool(value)


def session_history_delivery_supported() -> bool:
    """Whether this request declares a server-history consumer for detached results.

    Fail closed on omitted bindings; never borrow authority from the environment."""
    return _SESSION_HISTORY_DELIVERY.get() == "1"
