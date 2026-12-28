"""Lazy ACP agent: answer ``initialize`` immediately, build the real agent in the background.

An ACP worker's cold start used to spend seconds importing ``acp_adapter.gateway_server``
and constructing ``GatewayACPAgent`` before the first JSON-RPC response, while clients
(e.g. Paseo) enforce a hard initialize deadline. This shim answers ``initialize`` with a
static, protocol-faithful response right away and imports/constructs the real agent on a
single dedicated background thread; every other method waits for that agent and delegates.

Import discipline (#58083): all heavy imports happen on that ONE background thread, whose
first step is the memory-provider/numpy warm-up (a native-extension first import racing
another thread's import chain deadlocked in ``create_module``). The main thread never
imports ``agent.*``/``hermes_cli.*`` beyond what ``acp_adapter.entry`` already loaded, so
no second import chain can race the background one.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import Future as ThreadFuture
import logging
import sys
import threading

import acp
from acp.schema import (
    AgentCapabilities, Implementation, InitializeResponse, PromptCapabilities,
    SessionCapabilities, SessionCloseCapabilities, SessionForkCapabilities,
    SessionListCapabilities, SessionResumeCapabilities, TerminalAuthMethod,
)

from acp_adapter.auth import TERMINAL_SETUP_AUTH_METHOD_ID  # module import is light (typing only)
from hermes_cli import __version__

logger = logging.getLogger(__name__)


class LazyACPAgent:
    """ACP ``Agent`` that defers the real ``GatewayACPAgent`` behind an immediate initialize."""

    def __init__(self):
        self._future: ThreadFuture = ThreadFuture()
        self._conn = None
        self._real = None
        self._lock = threading.Lock()
        self._attached = False
        # Raw ``initialize`` messages observed before the real agent exists; replayed into it so
        # its elicitation capability probe (gateway_server._observe_client_message) still fires.
        self._init_events = []
        # agent.memory_provider is import-light (no numpy/heavy deps at module top), so this
        # does not violate the lean-import rule; the heavy provider plugin is still warmed in _build.
        from agent.memory_provider import spawn_context_thread
        self._thread = spawn_context_thread(self._build, name="acp-lazy-agent-init", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------ background construction

    def _build(self):
        try:
            if sys.platform == "win32":
                # Must stay the FIRST step of this thread's import chain (#58083).
                from acp_adapter.entry import _warm_memory_provider_import
                _warm_memory_provider_import(logger)
            from acp_adapter.gateway_server import GatewayACPAgent
            agent = GatewayACPAgent()
        except BaseException as exc:  # never leave waiters hanging, incl. on KeyboardInterrupt
            logger.exception("Lazy ACP agent: background initialization failed")
            self._future.set_exception(exc)
            return
        with self._lock:
            self._real = agent
            self._attach_locked()
        self._future.set_result(agent)
        logger.info("Lazy ACP agent: real agent ready")

    def _attach_locked(self):
        """Hand the connection to the real agent exactly once (either side may arrive first)."""
        if self._attached or self._real is None or self._conn is None:
            return
        self._attached = True
        self._real.on_connect(self._conn)
        observe = getattr(self._real, "_observe_client_message", None)
        if callable(observe):
            for event in self._init_events:
                observe(event)
        self._init_events.clear()

    # ------------------------------------------------------------------ connection / observation

    def on_connect(self, conn):
        self._conn = conn
        add_observer = getattr(getattr(conn, "_conn", None), "add_observer", None)
        if callable(add_observer):
            add_observer(self._observe_client_message)
        with self._lock:
            self._attach_locked()

    def _observe_client_message(self, event):
        """Cache the client's raw ``initialize`` for the real agent's capability probe."""
        message = getattr(event, "message", None)
        if getattr(event, "direction", None) == "incoming" and isinstance(message, dict) \
                and message.get("method") == "initialize":
            with self._lock:
                if not self._attached:
                    self._init_events.append(event)
                    return
            observe = getattr(self._real, "_observe_client_message", None)
            if callable(observe):
                observe(event)

    # ------------------------------------------------------------------ initialize (immediate)

    async def initialize(self, **kwargs):
        if self._future.done():
            # Once the real agent exists, its answer is authoritative (dynamic auth methods);
            # a failed build surfaces as the same JSON-RPC error as every other method.
            real = await self._ready_agent()
            return await real.initialize(**kwargs)
        return InitializeResponse(
            protocol_version=acp.PROTOCOL_VERSION,
            agent_info=Implementation(name="hermes-agent", version=__version__),
            agent_capabilities=AgentCapabilities(
                load_session=True,
                prompt_capabilities=PromptCapabilities(image=True),
                session_capabilities=SessionCapabilities(
                    close=SessionCloseCapabilities(), fork=SessionForkCapabilities(),
                    list=SessionListCapabilities(), resume=SessionResumeCapabilities())),
            # Static handshake cannot run detect_provider()'s heavy import chain; the terminal
            # setup method is always advertised, exactly as acp_adapter.auth.build_auth_methods
            # does. The provider-specific method appears once the real agent answers (post-ready).
            auth_methods=[TerminalAuthMethod(
                id=TERMINAL_SETUP_AUTH_METHOD_ID, name="Configure Hermes provider", type="terminal",
                args=["--setup"],
                description=("Open Hermes' interactive model/provider setup in a terminal. "
                             "Use this when Hermes has not been configured on this machine yet."))])

    # ------------------------------------------------------------------ delegation

    async def _ready_agent(self):
        try:
            return await asyncio.wrap_future(self._future)
        except Exception as exc:
            # A failed background import must surface as a JSON-RPC error, never a hang.
            raise acp.RequestError(-32603, f"Hermes ACP agent failed to start: {exc}") from exc

    async def _call(self, name, **kwargs):
        real = await self._ready_agent()
        return await getattr(real, name)(**kwargs)

    async def authenticate(self, **kwargs):
        return await self._call("authenticate", **kwargs)

    async def new_session(self, **kwargs):
        return await self._call("new_session", **kwargs)

    async def load_session(self, **kwargs):
        return await self._call("load_session", **kwargs)

    async def resume_session(self, **kwargs):
        return await self._call("resume_session", **kwargs)

    async def list_sessions(self, **kwargs):
        return await self._call("list_sessions", **kwargs)

    async def close_session(self, **kwargs):
        return await self._call("close_session", **kwargs)

    async def fork_session(self, **kwargs):
        return await self._call("fork_session", **kwargs)

    async def set_session_mode(self, **kwargs):
        return await self._call("set_session_mode", **kwargs)

    async def set_session_model(self, **kwargs):
        return await self._call("set_session_model", **kwargs)

    async def set_config_option(self, **kwargs):
        return await self._call("set_config_option", **kwargs)

    async def prompt(self, **kwargs):
        return await self._call("prompt", **kwargs)

    async def cancel(self, **kwargs):
        return await self._call("cancel", **kwargs)

    async def ext_method(self, method, params):
        real = await self._ready_agent()
        return await real.ext_method(method, params)

    async def ext_notification(self, method, params):
        real = await self._ready_agent()
        return await real.ext_notification(method, params)

    async def aclose(self):
        """Close only if the real agent exists; a viewer exiting mid-import must not block.

        Uses the future's state accessors (not a blind except): unfinished or failed builds
        return without closing, and ``result()`` is only reached once it cannot raise."""
        if not self._future.done() or self._future.exception() is not None:
            return
        await self._future.result().aclose()
