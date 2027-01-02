"""A2A client tools (``a2a`` toolset): a2a_discover/call/list/history/orchestrate talk to *other*
agents. Peers come from config.yaml ``a2a_agents: {name: {url, auth: {type: bearer, token}, timeout,
capabilities}}``. Stdlib urllib; wire format is A2A v1.0 ``SendMessage`` (v0.3 replies still parse)."""

from __future__ import annotations

import contextlib
import contextvars
import http.client
import json
import logging
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional
from urllib.parse import urlsplit

from gateway.platforms._shared import coerce_port as _coerce_int, get_scoped_secret as _get_scoped_secret

from . import protocol, security
from hermes_cli.urllib_security import open_credentialed_url

logger = logging.getLogger(__name__)

_CARD_CACHE_TTL = 60.0
_card_cache: dict[tuple[str, str], tuple[float, Optional[dict]]] = {}
_card_cache_lock = threading.Lock()
_IN_PROGRESS_STATES = frozenset({protocol.STATE_WORKING, protocol.STATE_SUBMITTED})

_DEFAULT_TIMEOUT = 120
_ORCHESTRATE_MAX_WORKERS = 6  # max parallel peers for fan-out


def _load_config() -> dict:
    """Read-only view of config.yaml; peers are only read, never mutated (cache-safe)."""
    from hermes_cli.config import load_config_readonly
    return load_config_readonly() or {}


def _configured_peers() -> dict:
    return _load_config().get("a2a_agents") or {}


def _peer_from_entry(entry: dict, **extra: Any) -> dict:
    return {"url": entry.get("url", ""), "auth": entry.get("auth", {}) or {},
            "timeout": int(entry.get("timeout", _DEFAULT_TIMEOUT)), "tenant": entry.get("tenant", ""), **extra}


def _resolve_peer(agent: str) -> Optional[dict]:
    """Peer name -> {url, auth, timeout, capabilities, tenant}, or treat ``agent`` as a URL."""
    if agent.startswith(("http://", "https://")):
        return {"url": agent, "auth": {}, "timeout": _DEFAULT_TIMEOUT, "capabilities": []}
    entry = _configured_peers().get(agent)
    return _peer_from_entry(entry, capabilities=entry.get("capabilities", []) or []) if entry else None


def _auth_header(auth: dict) -> dict:
    return {"Authorization": f"Bearer {auth['token']}"} if auth and auth.get("type") == "bearer" and auth.get("token") else {}


def _http_json(url: str, headers: dict, timeout: int, method: str, data: Optional[bytes] = None) -> dict:
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with open_credentialed_url(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str, headers: dict, timeout: int) -> dict:
    return _http_json(url, headers, timeout, "GET")


def _http_post_json(url: str, body: dict, headers: dict, timeout: int) -> dict:
    hdrs = {"Content-Type": "application/json", "A2A-Version": protocol.PROTOCOL_VERSION, **headers}
    return _http_json(url, hdrs, timeout, "POST", json.dumps(body).encode("utf-8"))


def _fetch_card(base_url: str, headers: dict, timeout: int) -> dict:
    """GET the v1.0 agent-card.json; on 404 fall back to the v0.2 agent.json alias."""
    _http_origin(base_url)
    base = base_url.rstrip("/")
    try:
        return _http_get_json(base + "/.well-known/agent-card.json", headers, timeout)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
    return _http_get_json(base + "/.well-known/agent.json", headers, timeout)


def _fetch_card_cached(base_url: str, headers: dict, timeout: int) -> Optional[dict]:
    """Best-effort Agent Card lookup with a short TTL.

    a2a_call and a2a_get_task only need the JSON-RPC URL. Polling every few
    seconds should not refetch the card each time. a2a_discover still calls
    _fetch_card so it sees current skills.
    """
    key = (base_url.rstrip("/"), headers.get("Authorization", ""))
    now = time.time()
    with _card_cache_lock:
        hit = _card_cache.get(key)
        if hit is not None and (now - hit[0]) < _CARD_CACHE_TTL:
            return hit[1]
    card: Optional[dict] = None
    try:
        fetched = _fetch_card(base_url, headers, timeout)
        if isinstance(fetched, dict):
            card = fetched
    except _PEER_IO_ERRORS:
        card = None
    with _card_cache_lock:
        _card_cache[key] = (now, card)
    return card


def _short_state(state: str) -> str:
    """TASK_STATE_COMPLETED -> completed (also passes through v0.3 states)."""
    return state.replace("TASK_STATE_", "").replace("_", "-").lower() if state else ""


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return False


def _format_peer_task(agent_label: str, reply: str, context_id: str, state: str,
                      task_id: str = "") -> str:
    header = f"[{agent_label}"
    if task_id:
        header += f" · task {task_id}"
    if context_id:
        header += f" · context {context_id}"
    if state:
        header += f" · {_short_state(state)}"
    header += "]"
    body = reply or "(no text reply)"
    if state in _IN_PROGRESS_STATES:
        body = reply or "Task is still running."
        if task_id:
            body += (
                f"\n\nCall a2a_get_task with agent '{agent_label}' and "
                f"task_id '{task_id}' to check it."
            )
        else:
            body += "\n\nCall a2a_get_task with the same agent to check it."
    elif state == protocol.STATE_INPUT_REQUIRED:
        body += (
            "\n\n(The peer needs more input. Answer by calling a2a_call again "
            f"with context_id '{context_id}'.)"
        )
    return f"{header}\n{body}"


def _peer_http_error(agent: str, exc: urllib.error.HTTPError) -> str:
    if exc.code in (401, 403):
        return f"Error: peer '{agent}' rejected auth (HTTP {exc.code}). Check the configured token."
    if exc.code == 429:
        return f"Error: peer '{agent}' rate limited us (HTTP 429). Retry later."
    return f"Error: call to '{agent}' failed. HTTP {exc.code}."


def a2a_get_task(args: dict, **_: Any) -> str:
    """Fetch the current state of a peer task by id."""
    agent = str(args.get("agent") or args.get("agent_name") or args.get("name") or "").strip()
    task_id = str(args.get("task_id") or args.get("taskId") or args.get("id") or "").strip()
    if not agent or not task_id:
        return "Error: both 'agent' and 'task_id' are required."

    peer = _resolve_peer(agent)
    if not peer or not peer.get("url"):
        return (
            f"Error: unknown agent '{agent}'. Configure it under 'a2a_agents' in "
            f"config.yaml or pass a full http(s):// URL."
        )

    base_url = peer.get("url", "")
    headers = _auth_header(peer.get("auth", {}) or {})
    timeout = int(peer.get("timeout", _DEFAULT_TIMEOUT))

    rpc_body: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": protocol.new_task_id(),
        "method": "GetTask",
        # v1 GetTask params use id. Older peers used taskId. Send both.
        "params": {"id": task_id, "taskId": task_id},
    }
    try:
        rpc_url, tenant = _peer_endpoint(agent, peer, headers, timeout)
        if tenant:
            rpc_body["params"]["tenant"] = tenant
        resp = _http_post_json(rpc_url, rpc_body, headers, timeout)
    except urllib.error.HTTPError as e:
        return _peer_http_error(agent, e)
    except _PEER_IO_ERRORS as e:
        return f"Error: GetTask on '{agent}' failed. {e}"

    if "error" in resp:
        err = resp["error"]
        return f"Error: peer '{agent}' returned an error: {err.get('message', err)}"

    # SendMessage and GetTask both return a Task. Some peers wrap it as
    # {task: {...}} the same way SendMessage does, so reuse that unwrap.
    payload = protocol.unwrap_send_message_response(resp.get("result", {}))
    if not isinstance(payload, dict):
        return f"Error: peer '{agent}' returned an unexpected GetTask result."
    reply = _reply_text_from_result(payload)
    ctx = str(payload.get("contextId") or "")
    state = (payload.get("status") or {}).get("state", "")
    got_id = str(payload.get("id") or task_id)
    if state and state not in _IN_PROGRESS_STATES:
        protocol.persist_peer_reply(ctx or "unknown", reply, got_id, base_url, tenant, state)
    return _format_peer_task(agent, reply, ctx, state, got_id)


def _select_jsonrpc_interface(card: Optional[dict]) -> Optional[dict]:
    if isinstance(card, dict):
        for iface in card.get("supportedInterfaces", []) or []:
            if isinstance(iface, dict) and iface.get("protocolBinding") == "JSONRPC" and iface.get("url"):
                return iface
    return None


def _http_origin(url: str) -> tuple[str, str, int]:
    # urllib.parse silently strips some controls. Validate the original string first.
    if not isinstance(url, str) or not url.isprintable() or " " in url:
        raise ValueError("Invalid A2A peer URL")
    parsed = urlsplit(url)
    # A malformed port raises ValueError; an explicit port 0 is not a default.
    scheme, host, port = parsed.scheme.lower(), (parsed.hostname or "").lower().rstrip("."), parsed.port
    if (
        scheme not in ("http", "https") or not host or parsed.username is not None
        or parsed.password is not None or parsed.netloc.endswith(":")
    ):
        raise ValueError("Expected a valid HTTP(S) peer URL without userinfo")
    return scheme, host, port if port is not None else {"http": 80, "https": 443}[scheme]


def _rpc_endpoint(base_url: str, card: Optional[dict]) -> tuple[str, str]:
    """Resolve the RPC URL and tenant together: neither may come from a rejected interface."""
    origin = _http_origin(base_url)  # An invalid base has no safe fallback.
    iface = _select_jsonrpc_interface(card)
    candidate = (iface or card).get("url") if isinstance(card, dict) else None
    if candidate:
        with contextlib.suppress(ValueError):
            if _http_origin(candidate) == origin:
                # Retain the exact peer authority: even a trailing dot can change proxy routing.
                rpc = urlsplit(candidate)._replace(netloc=urlsplit(base_url).netloc, fragment="")
                return rpc.geturl(), str((iface or {}).get("tenant") or "")
        logger.warning("a2a: invalid or cross-origin card RPC URL; using base URL instead")
        return base_url, ""
    return base_url.rstrip("/"), ""


def _rpc_url(base_url: str, card: Optional[dict]) -> str:
    return _rpc_endpoint(base_url, card)[0]


def _peer_endpoint(agent_label: str, peer: dict, headers: dict, timeout: int) -> tuple[str, str]:
    """(rpc_url, tenant) for one request to a peer. Raises ValueError when its card is refused;
    the check runs on every request, so a cached card still meets the calling profile's policy."""
    base_url = peer.get("url", "")
    card = _fetch_card_cached(base_url, headers, min(timeout, 30))  # best-effort, to learn the rpc URL
    # A required signature must also block calls when fetching the Agent Card fails:
    # the configured base URL is not an authenticated fallback.
    trusted, reason = security.verify_peer_card(card)
    if not trusted:
        raise ValueError(f"Peer '{agent_label}' Agent Card rejected: {reason}")
    rpc_url, card_tenant = _rpc_endpoint(base_url, card)
    return rpc_url, card_tenant or str(peer.get("tenant") or "")


def _send_task(
    agent_label: str,
    peer: dict,
    message: str,
    context_id: str,
    return_immediately: bool = False,
) -> tuple[str, str, str, str]:
    """Send one message/send to a peer.

    Returns (reply_text, context_id, state, task_id).

    Raises urllib errors / ValueError for the caller to format. Handles
    outbound redaction, audit, persistence, and metrics.
    """
    base_url = peer.get("url", "")
    headers = _auth_header(peer.get("auth", {}) or {})
    timeout = int(peer.get("timeout", _DEFAULT_TIMEOUT))
    rpc_url, tenant = _peer_endpoint(agent_label, peer, headers, timeout)

    ctx = context_id or protocol.new_context_id()
    safe_message = security.redact_outbound(message)
    # v1.0: contextId lives inside the Message, not at the params top level.
    params: dict[str, Any] = {
        "message": protocol.text_message(protocol.ROLE_USER, safe_message, context_id=ctx),
    }
    if return_immediately:
        params["configuration"] = {"returnImmediately": True}

    rpc_body: dict[str, Any] = {
        "jsonrpc": "2.0",
        "id": protocol.new_task_id(),
        "method": "SendMessage",
        "params": params,
    }

    if tenant:
        rpc_body["params"]["tenant"] = tenant

    security.audit("outbound", agent_label, rpc_body["id"], safe_message)
    protocol.persist_message(ctx, "user", safe_message, rpc_body["id"], peer_url=base_url, tenant=tenant)
    protocol.metrics.outbound_total += 1

    resp = _http_post_json(rpc_url, rpc_body, headers, timeout)
    if "error" in resp:
        err = resp["error"]
        raise ValueError(f"Peer '{agent_label}' returned an error: {err.get('message', err)}")

    result = resp.get("result", {})
    payload = protocol.unwrap_send_message_response(result)
    reply = _reply_text_from_result(payload)
    reply_ctx, state, task_id = ctx, "", ""
    if isinstance(payload, dict):
        reply_ctx = payload.get("contextId", ctx)
        state = (payload.get("status") or {}).get("state", "")
        task_id = str(payload.get("id") or "")
    if state not in _IN_PROGRESS_STATES:
        protocol.persist_peer_reply(reply_ctx, reply, task_id or rpc_body["id"], base_url, tenant, state)
    return reply, reply_ctx, state, task_id


def _reply_text_from_result(result: Any) -> str:
    result = protocol.unwrap_send_message_response(result)
    if not isinstance(result, dict):
        return str(result)
    # Artifacts first (final output), then status message (interim/clarify), else bare Message.
    for artifact in result.get("artifacts", []) or []:
        txt = protocol.extract_text(artifact)
        if txt:
            return txt
    return protocol.extract_text((result.get("status", {}) or {}).get("message") or result)


# What a peer round trip raises: network and HTTP failures, or a body that is not JSON.
_PEER_IO_ERRORS = (OSError, ValueError, http.client.HTTPException)
_AUTH_ERR = "Error: peer '{agent}' rejected auth (HTTP {code}). Check the configured token."
_HTTP_CALL_ERRORS = {401: _AUTH_ERR, 403: _AUTH_ERR, 429: "Error: peer '{agent}' rate limited us (HTTP 429). Retry later."}

def a2a_discover(args: dict, **_: Any) -> str:
    """Fetch and summarize the Agent Card at ``url``."""
    url = str(args.get("url") or "").strip()
    if not url:
        return "Error: 'url' is required (e.g. http://localhost:9999)."
    try:
        card = _fetch_card(url, {}, _DEFAULT_TIMEOUT)
    except urllib.error.HTTPError as e:
        return f"Error: discovery failed — HTTP {e.code} from {url}."
    except Exception as e:
        return f"Error: could not reach {url} — {e}."
    trusted, reason = security.verify_peer_card(card)
    if not trusted:
        return f"Error: refusing the Agent Card at {url} — {reason}. Its endpoints and skills are not shown."
    caps = card.get("capabilities", {}) or {}
    skills = card.get("skills", []) or []
    auth = "yes" if card.get("security") else "no"
    proto = ", ".join(
        f"{i.get('protocolBinding', '?')} v{i.get('protocolVersion', '?')}"
        for i in (card.get("supportedInterfaces", []) or []) if isinstance(i, dict)
    ) or f"v{card.get('protocolVersion', '?')} (pre-1.0 card)"
    lines = [f"Agent: {card.get('name', '?')}", f"Description: {card.get('description', '')}", f"URL: {_rpc_url(url, card)}",
             f"Protocol: {proto}",
             f"Streaming: {bool(caps.get('streaming'))}  Push: {bool(caps.get('pushNotifications'))}  Auth required: {auth}",
             f"Skills ({len(skills)}):"]
    lines.extend(f"  - {s.get('name', s.get('id', '?'))}: {s.get('description', '')}" for s in skills[:20])
    return "\n".join(lines)


def a2a_call(args: dict, **_: Any) -> str:
    """Send a task to a peer agent and return its reply.

    ``agent`` is a configured peer name (from ``a2a_agents``) or a direct URL.
    ``context_id`` continues a prior exchange (multi-turn) when provided.
    ``return_immediately`` asks the peer for a task id now so long jobs do
    not hold this call open. Poll the id with a2a_get_task.
    """
    # Accept common aliases models reach for (observed live: 'agent_name').
    agent = str(args.get("agent") or args.get("agent_name") or args.get("name") or "").strip()
    message = str(args.get("message") or args.get("text") or args.get("task") or "").strip()
    context_id = str(args.get("context_id") or args.get("contextId") or "").strip()
    return_immediately = _as_bool(
        args.get("return_immediately") if args.get("return_immediately") is not None
        else args.get("returnImmediately")
    )
    if not agent or not message:
        return "Error: both 'agent' and 'message' are required."

    peer = _resolve_peer(agent)
    if not peer or not peer.get("url"):
        return (
            f"Error: unknown agent '{agent}'. Configure it under 'a2a_agents' in "
            f"config.yaml or pass a full http(s):// URL."
        )

    try:
        reply, reply_ctx, state, task_id = _send_task(
            agent, peer, message, context_id, return_immediately=return_immediately)
    except urllib.error.HTTPError as e:
        return _peer_http_error(agent, e)
    except ValueError as e:
        return str(e)
    except Exception as e:
        return f"Error: call to '{agent}' failed. {e}"

    return _format_peer_task(agent, reply, reply_ctx, state, task_id)


def a2a_list(args: dict | None = None, **_: Any) -> str:
    """List configured A2A peers, persisted conversations, and metrics."""
    peers = _configured_peers()
    lines = []
    if peers:
        lines.append(f"Configured peers ({len(peers)}):")
        for name, entry in peers.items():
            caps = entry.get("capabilities", [])
            lines.append(f"  - {name}: {entry.get('url', '?')} (auth: {(entry.get('auth') or {}).get('type', 'none')})"
                         + (f" caps: {', '.join(caps)}" if caps else ""))
    else:
        lines.append("No peers configured. Add them under 'a2a_agents' in config.yaml.")
    if convos := protocol.list_conversations():
        lines.append("")
        lines.append(f"Persisted conversations ({len(convos)}) — recall with a2a_history:")
        lines.extend(f"  - {c}" for c in convos[:25])
    m = protocol.metrics.snapshot()
    lines.append("")
    lines.append(f"Metrics: {m['inbound_total']} in / {m['outbound_total']} out, {m['tasks_completed']} completed, "
                 f"{m['tasks_failed']} failed, {m['streams_started']} streams, {m['push_sent']} push sent, "
                 f"{m['anti_loop_triggers']} anti-loop, {m['rate_limit_triggers']} rate-limited, avg {m['avg_latency_ms']}ms")
    return "\n".join(lines)


def a2a_history(args: dict, **_: Any) -> str:
    """Recall a persisted A2A conversation (survives compaction/restarts)."""
    context_id = str(args.get("context_id") or args.get("contextId") or "").strip()
    if not context_id:
        return "Error: 'context_id' is required (see a2a_list for known conversations)."
    limit = max(1, min(_coerce_int(args.get("limit") or 50, 50), 200))
    messages = protocol.load_conversation(context_id, limit=limit)
    if not messages:
        return f"No persisted conversation for context '{context_id}'."
    lines = [f"Conversation {context_id} (last {len(messages)} messages):"]
    for m in messages:
        text = (m.get("text") or "").strip()
        lines.append(f"[{m.get('role', '?')}] {text[:1000] + ' …[truncated]' if len(text) > 1000 else text}")
    return "\n".join(lines)


def _match_peers_by_capability(capability: str) -> list[tuple[str, dict]]:
    """Configured peers that advertise the capability ('*' matches all)."""
    return [(name, entry) for name, entry in _configured_peers().items()
            if capability in (entry.get("capabilities", []) or []) or capability == "*"]


def _call_peer_sync(agent_name: str, peer_entry: dict, message: str, context_id: str = "") -> tuple[str, str]:
    """Call a single peer synchronously -> (agent_name, reply_text)."""
    try:
        reply, _ctx, _state, _task_id = _send_task(agent_name, _peer_from_entry(peer_entry), message, context_id)
        return (agent_name, reply or "(no reply)")
    except Exception as e:
        return (agent_name, f"Error: {e}")


def a2a_orchestrate(args: dict, **_: Any) -> str:
    """Fan-out a task to peers matching a capability. Modes: ``all``, ``first`` (first successful),
    ``best`` (longest successful — coarse; use ``all`` to judge yourself)."""
    capability = str(args.get("capability") or "").strip()
    message = str(args.get("message") or args.get("task") or "").strip()
    mode = str(args.get("mode") or "all").strip().lower()
    mode = mode if mode in ("all", "first", "best") else "all"
    context_id = str(args.get("context_id") or "").strip()
    if not message:
        return "Error: 'message' is required."
    if not capability:
        return "Error: 'capability' is required (or use '*' for all peers)."
    if not (matches := _match_peers_by_capability(capability)):
        return f"Error: no configured peers advertise capability '{capability}'."
    results: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=min(len(matches), _ORCHESTRATE_MAX_WORKERS)) as pool:
        # Each worker runs in its own copy of the calling turn's context: a bare pool thread has no profile
        # scope and would take the signature policy, audit log and transcripts from the launch profile.
        futures = {pool.submit(contextvars.copy_context().run, _call_peer_sync, name, entry, message, context_id): name
                   for name, entry in matches}
        for fut in as_completed(futures):
            name = futures[fut]
            try:
                results.append(fut.result())
                if mode == "first" and not results[-1][1].startswith("Error:"):
                    for f in futures:  # good reply; cancel peers that haven't started
                        f.cancel()
                    break
            except Exception as e:
                results.append((name, f"Error: {e}"))
    results.sort(key=lambda r: r[0])  # deterministic output
    successes = [(name, reply) for name, reply in results if not reply.startswith("Error:")]
    if mode in ("best", "first"):
        if not successes:
            return "\n".join(["All peers failed:"] + [f"  {name}: {reply}" for name, reply in results])
        name, reply = max(successes, key=lambda r: len(r[1])) if mode == "best" else successes[0]
        return f"[{mode}: {name}]\n{reply}"
    return "\n".join([f"Orchestrated '{capability}' to {len(matches)} peer(s):"]
                     + [line for name, reply in results for line in (f"\n--- {name} ---", reply)])


def _str(description: str) -> dict:
    return {"type": "string", "description": description}


# name -> (handler, description, properties, required)
_TOOLS: dict[str, tuple[Any, str, dict, list[str]]] = {
    "a2a_discover": (a2a_discover,
                     "Fetch a remote agent's A2A Agent Card (name, capabilities, skills) from a URL. "
                     "Use this to find out what a remote agent can do before calling it.",
                     {"url": _str("Base URL of the remote A2A agent, e.g. http://localhost:9999")}, ["url"]),
    "a2a_call": (a2a_call,
                 "Send a natural-language task to a remote A2A agent and return its reply. The agent is a peer "
                 "(any A2A-compliant framework), not a sub-agent you control. Pass 'context_id' from a previous "
                 "reply to continue a multi-turn exchange.",
                 {"agent": _str("Configured peer name (from a2a_agents) or a full http(s):// URL."),
                  "message": _str("The task / message to send the peer, in natural language."),
                  "return_immediately": {"type": "boolean", "description": "Return a task id now; poll with a2a_get_task."},
                  "context_id": _str("Optional: context id from a prior reply, to continue the conversation.")},
                 ["agent", "message"]),
    "a2a_get_task": (a2a_get_task, "Poll a peer task by id and return its current state and reply.",
                     {"agent": _str("Configured peer name or URL."), "task_id": _str("Task id returned by a2a_call.")},
                     ["agent", "task_id"]),
    "a2a_list": (a2a_list, "List configured A2A peer agents, persisted A2A conversations, and metrics.", {}, []),
    "a2a_history": (a2a_history,
                    "Recall a persisted A2A conversation transcript by context_id. It survives restarts and "
                    "context compaction; use a2a_list to see known context ids.",
                    {"context_id": _str("Context id of the conversation to recall."),
                     "limit": {"type": "integer", "description": "Max messages to return (default 50, max 200)."}},
                    ["context_id"]),
    "a2a_orchestrate": (a2a_orchestrate,
                        "Fan-out a task to multiple peer agents by capability. Peers are matched from config.yaml "
                        "a2a_agents.*.capabilities. Modes: 'all' (return all replies), 'first' (first successful), "
                        "'best' (longest successful reply).",
                        {"capability": _str("Capability to match (e.g. 'research', 'code') or '*' for all peers."),
                         "message": _str("The task to send to all matching peers."),
                         "mode": {"type": "string", "enum": ["all", "first", "best"], "description": "How to aggregate results. Default: 'all'."},
                         "context_id": _str("Optional: shared context id for all peers.")},
                        ["capability", "message"]),
}


def _a2a_tools_available() -> bool:
    """check_fn: serve the client tools ONLY when the operator opted into A2A (peers under
    ``a2a_agents``, inbound platform enabled, or A2A_PORT set). Fail closed.

    Maintainer-directed (#95681): these registered unconditionally, so every session on every install paid
    ~561 tok/call for tools whose only possible output without config is 'no peers configured'. A2A is
    unrelated to Bot Mode (bots talk over gateway RPCs) — for most installs this toolset is foreign-agent
    plumbing they never enabled. Config adds mid-session surface at the next compaction (#97073).
    """
    cfg = {}
    with contextlib.suppress(Exception):
        cfg = _load_config()
        if cfg.get("a2a_agents"):
            return True
    try:
        # Scoped like the platform gate: os.environ is the launch profile's under multiplexing (#122126).
        if _get_scoped_secret("A2A_PORT"):
            return True
        a2a_cfg = (cfg.get("platforms") or {}).get("a2a") or {}
        return bool(isinstance(a2a_cfg, dict) and a2a_cfg.get("enabled"))
    except Exception:
        return False


def register_tools(ctx) -> None:
    """Register the client tools in the ``a2a`` toolset (config-gated)."""
    for name, (handler, description, properties, required) in _TOOLS.items():
        parameters: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            parameters["required"] = required
        ctx.register_tool(name=name, toolset="a2a", handler=handler, description=description,
                          schema={"name": name, "description": description, "parameters": parameters},
                          emoji="\U0001f9e9", check_fn=_a2a_tools_available)  # puzzle piece
