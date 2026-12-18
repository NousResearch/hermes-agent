"""Per-session MCP servers supplied by a gateway client (``session.create`` / ``session.resume``).

A client hands a session its own MCP servers in the ``mcp_servers`` param. They are validated
here, registered into the session's profile scope when its agent is built (or immediately for a
live session being resumed), and their ``mcp-<name>`` toolsets join THAT agent's
``enabled_toolsets`` — the same shape the ACP adapter gives editor-supplied servers
(``acp_adapter/server.py::_register_session_mcp_servers``), so sibling sessions' tool lists are
untouched. Nothing is written to the profile's config.

Registry names are the session's own: every server is stored (and registered) as
``<name>_<tag>`` where ``tag`` is derived from the durable session id (``session_tag``). Two
sessions of one profile routinely receive same-named servers with different credentials (Paseo's
per-agent ``paseo`` server carries a per-agent token): under the bare name the profile's MCP
ledger has ONE slot for both, so the second registration either adopts the first's connection
(calls run as the other agent) or evicts its overlay (tools vanish), and a parked/dead leftover
under that slot silently swallows every later registration. The tag is stable across create and
resume of the same session, so registering again is idempotent.

Registration is fail-soft: a server that cannot connect logs and leaves the session without its
tools, exactly like a broken profile MCP server.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable

logger = logging.getLogger(__name__)

# The same bounds the ACP editor-MCP boundary enforces (gateway/session_local_mcp.py).
MAX_SERVERS = 16
MAX_BYTES = 65536


def session_tag(session_key: str) -> str:
    """Stable short suffix that makes a session's MCP server names private to that session."""
    return hashlib.sha256(str(session_key).encode("utf-8")).hexdigest()[:8]


def normalize_servers(raw, *, tag: str | None = None) -> dict[str, dict] | None:
    """Validate the wire ``mcp_servers`` list into ``{name: config}`` for ``register_mcp_servers``.

    ``None`` → None (nothing supplied). ``tag`` (see ``session_tag``) suffixes every server name so
    the session owns its registry slot. Raises ``ValueError`` with a message that names only the
    field/path — pydantic error text would quote ``input_value``, and a server's argv may carry a
    credential.
    """
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("must be a list")
    if len(raw) > MAX_SERVERS:
        raise ValueError(f"allows at most {MAX_SERVERS} servers")
    from pydantic import ValidationError

    from tui_gateway.contracts.sessions import SessionMcpServer

    configs: dict[str, dict] = {}
    seen: set[str] = set()
    total = 0
    for index, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(f"[{index}] must be an object")
        try:
            spec = SessionMcpServer.model_validate(entry)
        except ValidationError as exc:
            fields = ", ".join(
                f"{'.'.join(map(str, err['loc'])) or 'entry'}: {err['type']}"
                for err in exc.errors(include_input=False)
            )
            raise ValueError(f"[{index}] {fields}") from None
        if spec.name in seen:
            raise ValueError(f"[{index}] duplicate server name {spec.name!r}")
        seen.add(spec.name)
        if bool(spec.command) == bool(spec.url):
            raise ValueError(f"[{index}] needs exactly one of command or url")
        if spec.command:
            config: dict = {"command": spec.command, "args": list(spec.args), "env": dict(spec.env)}
        else:
            config = {"url": spec.url, "headers": dict(spec.headers)}
            if spec.transport:
                config["transport"] = spec.transport
        total += len(spec.model_dump_json())
        if total > MAX_BYTES:
            raise ValueError(f"payload exceeds {MAX_BYTES} bytes")
        configs[f"{spec.name}_{tag}" if tag else spec.name] = config
    return configs


def register_session_servers(configs: dict[str, dict] | None) -> list[str]:
    """Connect a session's MCP servers in the current profile scope (idempotent); fail-soft.

    Returns every requested server name: the agent's enabled toolsets name them even when a
    server failed discovery, so a late successful connect (background discovery) still lands.
    """
    if not configs:
        return []
    names = sorted(configs)
    scope = None
    try:
        from tools.mcp.models import _mcp_registry_scope, _store

        with _store.lock:
            scope = _mcp_registry_scope()
            if scope is not None:
                _store.session_server_scopes.update((scope, name) for name in names)
    except Exception:
        logger.debug("Could not mark session MCP servers as session-scoped", exc_info=True)
    try:
        _release_stale_session_servers(configs, scope)
    except Exception:  # health: allow BLE001 -- fail-soft boundary: the registration below still runs
        logger.debug("Stale session MCP cleanup failed for %s", ", ".join(names), exc_info=True)
    try:
        from tools.mcp.manager import register_mcp_servers

        register_mcp_servers(configs)
    except Exception:  # health: allow BLE001 -- fail-soft boundary: a broken MCP server never blocks the session
        logger.warning("Session MCP registration failed for %s", ", ".join(names), exc_info=True)
    return names


def _release_stale_session_servers(configs: dict[str, dict], scope) -> list[str]:
    """Free this session's server slots before a fresh registration: the client just handed over
    the authoritative config, so a leftover must not shadow it.

    - A parked/degraded (or already-closed) connection keeps its ledger slot under the session's
      server name; the discovery pass reads that slot as "already connected" and silently skips
      the new config — a resumed session whose token was re-issued then runs with no tools at
      all. The same happens when the client sends different credentials under the same name.
      Shutting the stale entry down frees the slot so ``register_mcp_servers`` connects fresh.
    - A name with no live entry can still sit in the connect-failure cooldown from an earlier
      attempt; clearing it makes this explicit registration retry now instead of silently
      skipping on backoff.
    """
    from tools.mcp.handlers import _same_server_route
    from tools.mcp.models import _server_key, _store
    from tools.mcp.runtime import _clear_connect_cooldowns

    keys = {name: _server_key(name, scope, current=False) for name in configs}
    stale: list[str] = []
    with _store.lock:
        for name, config in configs.items():
            live = _store.servers.get(keys[name])
            if live is None:
                _clear_connect_cooldowns([keys[name]])
                continue
            dead = (getattr(live, "session", None) is None
                    or getattr(live, "_park_reason", None) is not None)
            if dead or not _same_server_route(live, config):
                stale.append(name)
    if not stale:
        return []
    from tools.mcp.runtime import shutdown_mcp_servers

    shutdown_mcp_servers(scope=scope, names=set(stale), timeout=5.0)
    logger.info("Session MCP server(s) reconnected after stale connection: %s", ", ".join(sorted(stale)))
    return stale


def extend_toolsets(toolsets: list[str] | None, names: Iterable[str]) -> list[str] | None:
    """Add ``mcp-<name>`` to an explicit toolset selection; ``None`` (all tools) stays ``None``."""
    names = list(names)
    if not names:
        return toolsets
    if toolsets is None:
        return None
    merged = list(toolsets)
    for name in names:
        toolset = f"mcp-{name}"
        if toolset not in merged:
            merged.append(toolset)
    return merged


def refresh_agent_tools(agent, names: Iterable[str]) -> None:
    """Make newly registered session servers callable by an already-built agent."""
    names = list(names)
    if agent is None or not names:
        return
    current = getattr(agent, "enabled_toolsets", None)
    extended = extend_toolsets(current, names)
    if extended is not None and extended != current:
        agent.enabled_toolsets = extended
    try:
        from agent.tool_snapshot import refresh_agent_mcp_tools

        added = refresh_agent_mcp_tools(agent, quiet_mode=True)
    except Exception:  # health: allow BLE001 -- fail-soft boundary: the session keeps its current tools
        logger.warning("Tool refresh after session MCP registration failed", exc_info=True)
        return
    if added:
        logger.info("Session MCP servers added %d tool(s)", len(added))
    if callable(invalidate := getattr(agent, "_invalidate_system_prompt", None)):
        invalidate()


def apply_live_servers(session: dict, servers: dict[str, dict]) -> None:
    """Attach servers to a live session: merge on the record, register, refresh a built agent."""
    merged = dict(session.get("session_mcp_servers") or {})
    merged.update(servers)
    session["session_mcp_servers"] = merged
    names = register_session_servers(servers)
    agent = session.get("agent")
    if agent is None or not names:
        return
    if session.get("running"):
        # The tool snapshot is the cached request prefix of an in-flight turn; the next turn's
        # prologue refresh picks the new servers up once the turn boundary is reached.
        logger.info("Session MCP servers registered while running; tool refresh deferred to next turn")
        return
    refresh_agent_tools(agent, names)


def release_session_servers(session: dict) -> bool:
    """Close the MCP connections this session's client supplied (session close / reap).

    Runs inside the session's profile scope so the ledger lookup names the same registry scope
    registration used. Best-effort: a failure never blocks the teardown itself.
    """
    configs = session.get("session_mcp_servers") or {}
    if not configs:
        return False
    names = set(configs)
    try:
        from tools.mcp.models import _mcp_registry_scope, _store
        from tools.mcp.runtime import shutdown_mcp_servers

        scope = _mcp_registry_scope()
        shutdown_mcp_servers(scope=scope, names=names, timeout=5.0)
        with _store.lock:
            if scope is not None:
                _store.session_server_scopes.difference_update((scope, name) for name in names)
        return True
    except Exception:  # health: allow BLE001 -- fail-soft boundary: teardown continues without cleanup
        logger.debug("Session MCP release failed for %s", ", ".join(sorted(names)), exc_info=True)
        return False
