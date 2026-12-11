"""What each launch surface of the one web-server stack may do.

The host serving the app records its surface once on ``app.state.ui_surface`` (``hermes serve``
records ``serve``); unset, it reads as ``gateway`` on the gateway's own listener for native clients
(the app has a ``gateway_runner``, as the lifespan choice reads) and ``dashboard`` elsewhere (the
standalone ``hermes dashboard``). Every surface-dependent decision reads this table
instead of re-deriving it, and :func:`route_on` keeps a route off the surfaces that do not use
it. ``auth_required`` is decided at runtime by the auth gate, so the private-launch predicate is
a function over state, not a table field.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from fastapi import HTTPException, Request

#: State attributes scoped to a single HTTP listener when multiple listeners share the process-local
#: FastAPI app (e.g. the gateway's permanent private ``session_api`` beside its hot-managed
#: ``webapp_api``). Everything outside this set (``gateway_runner``, ``session_authority``,
#: ``event_channels``, ``event_lock``, ``pty_active_session_files``, ``chat_argv_lock``, etc.) lives
#: on the shared ``app.state``.
LISTENER_STATE_KEYS: frozenset[str] = frozenset({
    "ui_surface",
    "auth_required",
    "bound_host",
    "bound_port",
    "loopback_companion",
    "trusted_public_hosts",
    "trusted_public_origins",
    "listener_public_url",
    "web_dist",
    "webapp_home",
    "withhold_session_token",
    "provisioned_session_token",
    "webapp_session_token",
    "host_terminals",
    "_host_terminal_registries",
    "webapp_window_tickets",
})

_ACTIVE_LISTENER_STATE: ContextVar[Any] = ContextVar("_active_listener_state", default=None)


class ListenerOverlay:
    """Mutable per-listener state container bound via :func:`bind_listener_state`."""

    def __init__(self, **initial: Any) -> None:
        self.__dict__.update(initial)

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in sorted(self.__dict__.items()))
        return f"ListenerOverlay({items})"


@contextmanager
def bind_listener_state(overlay: Any) -> Iterator[Any]:
    """Bind *overlay* as the active listener's state for the current async task / context."""
    token = _ACTIVE_LISTENER_STATE.set(overlay)
    try:
        yield overlay
    finally:
        _ACTIVE_LISTENER_STATE.reset(token)


def active_listener_state() -> Any:
    """The listener overlay bound in the current context, or None when none is bound."""
    return _ACTIVE_LISTENER_STATE.get()


class ListenerAwareState:
    """Proxy wrapping ``FastAPI.state`` that isolates :data:`LISTENER_STATE_KEYS` per listener.

    When a listener overlay is bound in :data:`_ACTIVE_LISTENER_STATE`, reads, writes and deletes
    of any key in :data:`LISTENER_STATE_KEYS` target ONLY that overlay — never falling through to
    the shared state on a missing attribute. Non-listener keys always target the shared state.
    When no overlay is bound (standalone ``hermes dashboard``, ``hermes serve``, legacy unit tests),
    all operations delegate transparently to the wrapped Starlette ``State``.
    """

    def __init__(self, shared: Any) -> None:
        object.__setattr__(self, "_shared", shared)

    def __getattr__(self, name: str) -> Any:
        if name in LISTENER_STATE_KEYS:
            overlay = _ACTIVE_LISTENER_STATE.get()
            if overlay is not None:
                return getattr(overlay, name)
        return getattr(object.__getattribute__(self, "_shared"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "_shared":
            object.__setattr__(self, name, value)
            return
        if name in LISTENER_STATE_KEYS:
            overlay = _ACTIVE_LISTENER_STATE.get()
            if overlay is not None:
                setattr(overlay, name, value)
                return
        setattr(object.__getattribute__(self, "_shared"), name, value)

    def __delattr__(self, name: str) -> None:
        if name in LISTENER_STATE_KEYS:
            overlay = _ACTIVE_LISTENER_STATE.get()
            if overlay is not None:
                delattr(overlay, name)
                return
        delattr(object.__getattribute__(self, "_shared"), name)


def session_token_for(state: Any) -> str:
    """The loopback session token valid for *state*'s listener.

    On the ``webapp`` surface, returns the Webapp listener's own ``webapp_session_token`` when
    present on *state* (never exposing the Webapp's browser credential on the private ``gateway``
    listener). Falls back to ``web_server._SESSION_TOKEN`` on non-Webapp surfaces and in standalone
    or unit-test harnesses where ``webapp_session_token`` was not set on *state*.
    """
    from hermes_cli import web_server

    if surface(state) == "webapp" and hasattr(state, "webapp_session_token"):
        return state.webapp_session_token or ""
    return web_server._SESSION_TOKEN


@dataclass(frozen=True)
class SurfacePolicy:
    #: Mounts a browser UI; ``serve`` is JSON-RPC/WS only.
    serves_spa: bool
    #: Public HTML may carry the session token. Where it may not, every HTML entry
    #: (``/index.html`` included) gets the token-free bootstrap instead of the raw file.
    html_token: bool
    #: ``/api/host-terminal`` may open host shells (still gated per request).
    host_terminal: bool
    #: An unauthenticated start hands the operator a private launch link.
    launch_link: bool
    #: ``/api/webapp/socket-ticket`` mints the browser's one-use tickets for ``/api/ws`` and the voice
    #: streams on this same origin (accepted by the loopback and gated upgrade gates alike).
    gateway_ticket: bool
    #: Behind the sign-in gate, a write that carries the session cookie (``/auth/logout`` included)
    #: must come from this listener's own origin. Elsewhere the gate keeps main's rule.
    own_origin_cookie_writes: bool
    #: ``/api/webapp-access/*`` serves: native Desktop's Web Access pane calls the gateway's own
    #: listener (the private one, or the Webapp's when it is on).
    web_access: bool
    #: The browser's file routes serve: ``/api/chat/file-upload`` stages a picked file,
    #: ``/api/files/ticket`` mints the path-bound tickets for downloads and media links, and chat
    #: upload bodies are capped before they are parsed (``web_upload_limit``).
    browser_files: bool
    #: ``/api/desktop-plugins/*`` serves this host's desktop plugins to the browser's plugin loader;
    #: native Desktop reads its own disk.
    desktop_plugins: bool
    #: ``/api/ui-preferences`` serves: the browser's door to this machine's UI preferences store
    #: (native Desktop reaches the same file through its preload capability, not over HTTP).
    ui_preferences: bool
    #: ``/api/audio/voice-config`` may hand the client provider keys to call STT/TTS itself. A
    #: browser tab cannot: a provider without CORS (the Nous tool gateway) refuses its fetch, and the
    #: keys would sit in the page. It relays through the host's /api/audio/* endpoints instead.
    client_direct_voice: bool
    #: ``/api/gateway-connections`` serves: the browser's door to this machine's saved gateways list
    #: (native Desktop reaches the same file through its main process, not over HTTP).
    gateway_connections: bool = False


POLICIES: dict[str, SurfacePolicy] = {
    "serve": SurfacePolicy(
        serves_spa=False, html_token=False, host_terminal=False, launch_link=False, gateway_ticket=False,
        own_origin_cookie_writes=False, web_access=False, browser_files=False,
        desktop_plugins=False, ui_preferences=False, client_direct_voice=True),
    "dashboard": SurfacePolicy(
        serves_spa=True, html_token=False, host_terminal=False, launch_link=True, gateway_ticket=False,
        own_origin_cookie_writes=False, web_access=False, browser_files=False,
        desktop_plugins=False, ui_preferences=False, client_direct_voice=True),
    "gateway": SurfacePolicy(
        serves_spa=True, html_token=True, host_terminal=False, launch_link=False, gateway_ticket=False,
        own_origin_cookie_writes=False, web_access=True, browser_files=False,
        desktop_plugins=False, ui_preferences=False, client_direct_voice=True),
    "webapp": SurfacePolicy(
        serves_spa=True, html_token=False, host_terminal=True, launch_link=True, gateway_ticket=True,
        own_origin_cookie_writes=True, web_access=True, browser_files=True,
        desktop_plugins=True, ui_preferences=True, client_direct_voice=False,
        gateway_connections=True),
}


def surface(state: Any) -> str:
    """The surface *state*'s app serves (see the module docstring)."""
    recorded = getattr(state, "ui_surface", None)
    if recorded:
        return recorded
    return "gateway" if getattr(state, "gateway_runner", None) is not None else "dashboard"


def policy(state: Any) -> SurfacePolicy:
    return POLICIES[surface(state)]


def route_on(field: str) -> Callable[[Request], None]:
    """A route dependency answering 404 where the serving surface's policy leaves *field* off, so
    the route does not exist there for any caller."""
    def surface_serves(request: Request) -> None:
        if not getattr(policy(request.app.state), field):
            raise HTTPException(status_code=404, detail="Not Found")

    return surface_serves


def private_launch(state: Any) -> bool:
    """Webapp on an unauthenticated bind: the launch link is the only way in."""
    return policy(state).launch_link and not getattr(state, "auth_required", False)
