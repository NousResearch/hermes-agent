"""Tool-resource teardown, wire-client lifecycle and credential refresh for ``AIAgent``.

``ClientLifecycleMixin`` owns task cleanup, the shared primary client, per-request client caches
(owner-thread close vs stranger-thread abort), credential rotation and route-derived headers.
"""
import functools
import logging
import threading
import time
from contextlib import suppress
from typing import Any, Callable, Optional

from browser.session_lifecycle import cleanup_browser
from terminal_backends.lifecycle import cleanup_vm
from agent.lazy_forward import forward as _forward, forward_static as _forward_static, lazy_attr as _lazy_attr
from hermes_cli.auth_constants import _decode_jwt_claims
from hermes_cli.route_identity import normalize_route_base_url
from hermes_cli.timeouts import get_provider_request_timeout
from utils import base_url_host_matches, env_float

logger = logging.getLogger("run_agent")  # origin module's logger name: log records / caplog filters unchanged
_QWEN_CODE_VERSION = "0.14.1"  # Qwen Portal mimics the QwenCode CLI
# Per-request cache slot attribute names (OpenAI-style and Anthropic clients).
_OPENAI_SLOT = "_request_client_cache"
_ANTHROPIC_SLOT = "_request_anthropic_client_cache"
_NO_SOCKETS_SUFFIX = " — no sockets found; in-flight request may keep running until the provider finishes"


def _routermint_headers() -> dict:
    """User-Agent RouterMint needs to avoid Cloudflare 1010 blocks."""
    from hermes_cli.version_info import get_version_info
    return {"User-Agent": f"HermesAgent/{get_version_info().base_version}"}


def _qwen_portal_headers() -> dict:
    import platform as _plat
    _ua = f"QwenCode/{_QWEN_CODE_VERSION} ({_plat.system().lower()}; {_plat.machine()})"
    return {
        "User-Agent": _ua, "X-DashScope-CacheControl": "enable", "X-DashScope-UserAgent": _ua,
        "X-DashScope-AuthType": "qwen-oauth",
    }


def xai_default_headers() -> dict:
    from hermes_cli.version_info import hermes_user_agent
    return {"User-Agent": hermes_user_agent("Hermes-Agent")}


# Route-specific default headers; first host match wins (order preserved from the original chain).
# Builders resolve their module lazily so run_agent keeps its import-time cost and avoids cycles.
_ROUTE_DEFAULT_HEADERS = (
    ("openrouter.ai", lambda self, url: _lazy_attr("agent.auxiliary_client", "build_or_headers")()),
    ("ai-gateway.vercel.sh", lambda self, url: _lazy_attr("agent.auxiliary_client", "_ai_gateway_headers")()),
    ("integrate.api.nvidia.com", lambda self, url: _lazy_attr("agent.auxiliary_client", "build_nvidia_nim_headers")(url)),
    ("api.routermint.com", lambda self, url: _routermint_headers()),
    ("api.kimi.com", lambda self, url: _lazy_attr("agent.auxiliary_client", "_ai_gateway_headers")()),
    ("portal.qwen.ai", lambda self, url: _qwen_portal_headers()),
    ("chatgpt.com", lambda self, url: _lazy_attr("agent.codex_headers", "codex_cloudflare_headers")(
        self._client_kwargs.get("api_key", ""), base_url=url)),
    ("cli-chat-proxy.grok.com", lambda self, url: _lazy_attr("hermes_cli.auth_xai", "xai_grok_proxy_headers_for")(url)),
    # Covers provider=xai and provider=xai-oauth (api.x.ai).
    ("x.ai", lambda self, url: xai_default_headers()),
)


def _reset_slot(cache: dict, *, in_use: bool = False) -> None:
    cache["client"] = None
    cache["key"] = None
    cache["poisoned"] = False
    cache["in_use"] = in_use


def _valid_credential_pair(api_key: Any, base_url: Any) -> bool:
    return bool(isinstance(api_key, str) and api_key.strip() and isinstance(base_url, str) and base_url.strip())


def _same_jwt_subject(token_a: str, token_b: str) -> bool:
    """True when both JWTs carry the same non-empty ``sub`` (same issuing account); unparseable → False."""
    sub_a, sub_b = _decode_jwt_claims(token_a).get("sub"), _decode_jwt_claims(token_b).get("sub")
    return bool(sub_a) and sub_a == sub_b


def _jwt_expired(token: str) -> bool:
    """True when a JWT's ``exp`` is in the past; a token without a readable ``exp`` is not provably dead."""
    exp = _decode_jwt_claims(token).get("exp")
    return isinstance(exp, (int, float)) and exp <= time.time()


def _follow_swap(agent: Any, old_key: Any, new_key: Any) -> None:
    """Move the same-route copies of a key a pool swap replaced: the turn's published aux runtime and the
    compressor's main route.

    A pool refresh revokes the old OAuth token. ``auto`` aux calls (approvals, goal judge, plugin llm) pin the
    key published at turn start, and the summary call carries the compressor's copy, so both 401 until moved.
    The compressor moves by its own rule (same provider and endpoint), so one on another route keeps its key."""
    if not old_key or old_key == new_key:
        return
    from agent.auxiliary_key_rotation import rotate_runtime_main_api_key
    rotate_runtime_main_api_key(old_key, new_key)
    cc = getattr(agent, "context_compressor", None)
    if getattr(cc, "api_key", None) == old_key and callable(adopt := getattr(cc, "adopt_main_credential", None)):
        adopt(agent)


def credential_refresh_lock(agent: Any) -> threading.RLock:
    """The agent's credential-refresh lock: one refresh of its key at a time across the turn thread and the
    prompt-cache keep-alive's timer thread, so neither adopts, swaps or force-renews the credential while the
    other is halfway through (a second forced Nous refresh would redeem the rotating grant again). Created
    on first use (``setdefault`` is atomic), so agents built without ``__init__`` get one too."""
    return vars(agent).setdefault("_credential_lock", threading.RLock())


def _borrowed_clients(agent: Any) -> dict[int, list[Any]]:
    """The agent's in-flight borrows of its wire clients: ``id(client) -> [client, count]``. Created on
    first use, so an agent built without ``__init__`` (a test double) gets one too."""
    return vars(agent).setdefault("_client_borrow_counts", {})


def _retired_clients(agent: Any) -> dict[int, Callable[[], None]]:
    """Clients a credential rotation replaced while borrowed, each with the close its last release runs."""
    return vars(agent).setdefault("_client_retirees", {})


def borrow_client(agent: Any, client: Any) -> None:
    """Borrow a client for one keep-alive request: it stays open until the matching ``release_client``.

    A credential rotation replaces the agent's wire client, and closing a replaced client closes the
    transport a send that borrowed it is still using (#180014). Taken under the credential-refresh lock,
    the borrow lets that rotation retire the client instead (``retire_client``); the last release closes it.
    """
    if client is None:
        return
    with credential_refresh_lock(agent):
        held = _borrowed_clients(agent).setdefault(id(client), [client, 0])
        held[1] += 1


def release_client(agent: Any, client: Any) -> None:
    """Return one borrow; the last one closes ``client`` if a rotation retired it meanwhile."""
    if client is None:
        return
    with credential_refresh_lock(agent):
        borrows = _borrowed_clients(agent)
        held = borrows.get(id(client))
        if held is None:
            return
        if held[1] > 1:
            held[1] -= 1
            return
        del borrows[id(client)]
        close = _retired_clients(agent).pop(id(client), None)
    if close is not None:
        _close_quietly(close)


def retire_client(agent: Any, client: Any, close: Callable[[], None]) -> None:
    """Close a client a rotation replaced now, or hold it for its last borrower to close (``borrow_client``)."""
    if client is None:
        return
    with credential_refresh_lock(agent):
        if _borrowed_clients(agent).get(id(client)):
            _retired_clients(agent)[id(client)] = close
            return
    _close_quietly(close)


def close_retired_clients(agent: Any, shutdown: Optional[Callable[[Any], Any]] = None) -> None:
    """Agent teardown's sweep: close the clients a credential rotation retired.

    One an in-flight send still holds is only handed to ``shutdown`` (its sockets, never ``close``):
    closing it from the teardown thread would free FDs under that thread's live SSL BIO (#29507, #70773).
    It stays retired, so the send's own ``release_client`` closes it as it unwinds."""
    if not vars(agent).get("_client_retirees"):
        return  # nothing retired: close must not queue behind a credential renewal holding the lock
    with credential_refresh_lock(agent):
        borrows, retirees = _borrowed_clients(agent), _retired_clients(agent)
        unheld = [cid for cid in retirees if cid not in borrows]
        closing = [retirees.pop(cid) for cid in unheld]
        held = [borrows[cid][0] for cid in retirees]
    for close in closing:
        _close_quietly(close)
    if shutdown is not None:
        for client in held:
            _close_quietly(lambda c=client: shutdown(c))


def _close_quietly(close: Callable[[], None]) -> None:
    with suppress(Exception):
        close()


def _credential_locked(method):
    """Run a credential-refresh method under :func:`credential_refresh_lock`."""
    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with credential_refresh_lock(self):
            return method(self, *args, **kwargs)
    return locked


def _blank_key(key: Any) -> bool:
    return not (key.strip() if isinstance(key, str) else key)


def _prepared_pool_key(provider: Any, entry: Any, api_key: str) -> str:
    """The key a rotation installs, prepared as a first pick prepares it (``runtime_provider.choose_pool_key``).

    A provider profile may exchange the row's secret and move ``entry.base_url`` to the account's own
    endpoint (an Enterprise Copilot seat); skipping it pairs the token with the row's stale public URL (#61746)."""
    if not api_key or not provider or provider == "nous":  # Nous rows are refreshed by the pool itself
        return api_key
    from providers import get_provider_profile
    profile = get_provider_profile(str(provider))
    return profile.prepare_pool_entry(entry, api_key) if profile is not None else api_key


def _bind_vertex_claude_client(agent, timeout) -> None:
    """Install AnthropicVertex on an agent running Claude-on-Vertex (construction, ``/model`` switch, fallback).

    Vertex authenticates through ADC, and its base_url is display-only: a direct Anthropic client would
    POST to ``…/publishers/anthropic/v1/messages`` and 404. Project and region come from the shared
    vertex config chain, so this works when the session started on another provider."""
    from agent.anthropic_vertex_adapter import build_anthropic_vertex_client, get_anthropic_vertex_config
    project_id, region = get_anthropic_vertex_config()
    agent._vertex_project_id = project_id or getattr(agent, "_vertex_project_id", None)
    agent._vertex_region = region or getattr(agent, "_vertex_region", None) or "global"
    agent._anthropic_client = build_anthropic_vertex_client(
        agent._vertex_project_id, agent._vertex_region, timeout=timeout)


def init_vertex_claude_client(agent, timeout) -> None:
    """Agent construction on Claude-on-Vertex. ``vertex-adc`` is a placeholder: the SDK mints its own tokens."""
    _bind_vertex_claude_client(agent, timeout)
    agent.api_key = agent._anthropic_api_key = "vertex-adc"
    agent._is_anthropic_oauth = False
    if not agent.quiet_mode:
        print(f"🤖 AI Agent initialized with model: {agent.model} "
              f"(Anthropic on Vertex AI, {agent._vertex_project_id}/{agent._vertex_region})")


def _swap_fallback_clients(agent, fb_client, fb_provider: str, fb_model: str, fb_base_url: str, fb_api_mode: str) -> None:
    """Install the fallback client(s) in place, honoring request_timeout_seconds (None = SDK default)."""
    timeout = get_provider_request_timeout(fb_provider, fb_model)
    if fb_provider == "bedrock" and fb_api_mode in ("anthropic_messages", "bedrock_converse"):
        # Non-Mantle Bedrock: boto3-chain auth, no OpenAI/Anthropic SDK client to carry over.
        from agent.bedrock_adapter import bind_bedrock_runtime
        bind_bedrock_runtime(agent, fb_base_url, fb_api_mode)
        return
    # The SDK exposes an empty/stale api_key when a rotating source is installed.
    key_provider = vars(fb_client).get("_api_key_provider")
    if not callable(key_provider):
        # CodexAuxiliaryClient mirrors the SDK's empty .api_key; the rotating bearer still lives
        # on the client it wraps (#135474).
        real = getattr(fb_client, "_real_client", None)
        if real is not None:
            key_provider = vars(real).get("_api_key_provider")
    credential = key_provider if callable(key_provider) else fb_client.api_key
    if fb_api_mode == "anthropic_messages":
        from agent.anthropic_adapter import build_anthropic_client
        from agent.anthropic_credentials import native_anthropic_fallback_token, anthropic_route_is_oauth
        is_anthropic = fb_provider == "anthropic"
        effective_key = credential or (native_anthropic_fallback_token(fb_base_url, model=getattr(agent, "model", None))
                                       if is_anthropic else None) or ""
        agent.api_key = agent._anthropic_api_key = effective_key
        agent._anthropic_base_url = fb_base_url
        # Vertex Claude uses AnthropicVertex (ADC); a direct Anthropic client
        # would POST to .../publishers/anthropic/v1/messages and 404.
        if fb_provider == "vertex":
            _bind_vertex_claude_client(agent, timeout)
        else:
            agent._anthropic_client = build_anthropic_client(effective_key, fb_base_url, timeout=timeout, provider=fb_provider)
        agent._is_anthropic_oauth = anthropic_route_is_oauth(fb_base_url, effective_key, provider=fb_provider)
        agent.client, agent._client_kwargs = None, {}
        return
    agent.api_key = credential
    agent.client = fb_client
    # Keep provider headers resolve_provider_client() baked into fb_client (SDK: _custom_headers), else
    # later request-client rebuilds drop them and User-Agent-sentinel providers (Kimi Coding) 403.
    fb_headers = getattr(fb_client, "_custom_headers", None) or getattr(fb_client, "default_headers", None)
    agent._client_kwargs = {"api_key": credential, "base_url": fb_base_url}
    if fb_headers:
        agent._client_kwargs["default_headers"] = dict(fb_headers)
    if timeout is not None:
        agent._client_kwargs["timeout"] = timeout
        # Rebuild now so the timeout applies to the very next request, not only after a rotation rebuild.
        agent._replace_primary_openai_client(reason="fallback_timeout_apply")


class ClientLifecycleMixin:
    def _close_task_resources(self, task_id: str) -> None:
        """Release task resources without treating a shared environment as process ownership."""
        from run_agent import _quietly

        def kill_processes() -> None:
            from terminal_backends.process_owner import started_in_profile
            from terminal_backends.process_registry import process_registry
            # A session can run several task IDs; delegated IDs also differ from session_id.
            # Never match the environment key (e.g. "default"), shared by parent and siblings.
            owners, home = getattr(self, "_process_owner_task_ids", ()), getattr(self, "_process_owner_home", "")
            for process in process_registry.list_sessions():
                if process["owner_task_id"] in owners and process["status"] == "running":
                    # An explicitly persisted job (terminal persist_on_release=true) survives
                    # agent close — session end, compression, error recovery (#41225). The
                    # user can still stop it on purpose via process_manage kill.
                    if process.get("persist_on_release"):
                        continue
                    # An API client names its session, so another profile can have the same task ID.
                    if home and not started_in_profile(process_registry.get(process["session_id"]), home):
                        continue
                    process_registry.kill_process(
                        process["session_id"], source="agent_close", consume_output=True,
                    )

        def release_computer_use() -> None:
            from tools.computer_use.tool import release_computer_use_session
            release_computer_use_session(task_id)

        def forget_file_state() -> None:
            # File tools key their read stamps / writer claims by the per-turn task_id (cron:
            # ``cron:<job>:<uuid>``, subagents: ``subagent-N-xxxx``), which differs from session_id;
            # cleanup_vm(session_id) alone leaves a finished run looking like a live sibling (#114446).
            from tools.builtin.files.tool import clear_file_ops_cache
            for owner in getattr(self, "_process_owner_task_ids", ()):
                if owner and owner != task_id:
                    clear_file_ops_cache(owner)

        for step in (kill_processes, lambda: cleanup_vm(task_id), lambda: cleanup_browser(task_id),
                     release_computer_use, forget_file_state):
            _quietly(step)

    def _client_log_context(self) -> str:
        thread = threading.current_thread()
        return (
            f"thread={thread.name}:{thread.ident} provider={getattr(self, 'provider', 'unknown')} "
            f"base_url={getattr(self, 'base_url', 'unknown')} model={getattr(self, 'model', 'unknown')}"
        )

    def _anthropic_log_context(self) -> str:
        return f"provider={getattr(self, 'provider', None)} model={getattr(self, 'model', None)}"

    def _openai_client_lock(self) -> threading.RLock:
        if getattr(self, "_client_lock", None) is None:
            self._client_lock = threading.RLock()
        return self._client_lock

    @staticmethod
    def _is_openai_client_closed(client: Any) -> bool:
        """Check if an OpenAI client is closed.

        Handles both property and method forms of is_closed:
        - httpx.Client.is_closed is a bool property
        - openai.OpenAI.is_closed is a method returning bool

        Prior bug: getattr(client, "is_closed", False) returned the bound method,
        which is always truthy, causing unnecessary client recreation on every call.
        """
        from unittest.mock import Mock

        if isinstance(client, Mock):
            return False

        is_closed_attr = getattr(client, "is_closed", None)
        if is_closed_attr is not None:
            # Handle method (openai SDK) vs property (httpx)
            if callable(is_closed_attr):
                if is_closed_attr():
                    return True
            elif bool(is_closed_attr):
                return True

        http_client = getattr(client, "_client", None)
        if http_client is not None:
            return bool(getattr(http_client, "is_closed", False))
        return False

    @staticmethod
    def _build_keepalive_http_client(base_url: str = "", *, verify: Any = True) -> Any:
        """Build the shared OpenAI httpx client used by main and aux paths."""
        from agent.process_bootstrap import build_keepalive_http_client
        return build_keepalive_http_client(base_url, verify=verify)

    _create_openai_client = _forward("agent.agent_runtime_helpers", "create_openai_client")
    _force_close_tcp_sockets = _forward_static("agent.agent_runtime_helpers", "force_close_tcp_sockets")
    _cleanup_dead_connections = _forward("agent.agent_runtime_helpers_dead_connections", "cleanup_dead_connections")
    _run_codex_stream = _forward("agent.codex_runtime", "run_codex_stream")
    _recover_with_credential_pool = _forward("agent.agent_runtime_helpers", "recover_with_credential_pool")

    def _close_openai_client(self, client: Any, *, reason: str, shared: bool) -> None:
        if client is None:
            return
        ctx = self._client_log_context()
        # Force-close TCP sockets first (no CLOSE-WAIT accumulation), then the graceful SDK close.
        force_closed = self._force_close_tcp_sockets(client)
        try:
            client.close()
            logger.info("OpenAI client closed (%s, shared=%s, tcp_force_closed=%d) %s", reason, shared, force_closed, ctx)
        except Exception as exc:
            logger.debug("OpenAI client close failed (%s, shared=%s) %s error=%s", reason, shared, ctx, exc)

    def _retire_shared_openai_client(self, client: Any, *, reason: str) -> None:
        """Ownership-safe retirement of a replaced shared OpenAI client: ``shutdown()`` sockets only, FDs to GC.

        ``close()`` releases FDs from the calling thread while other threads may still hold the fd in an SSL BIO;
        a recycled fd then gets a TLS record written into an unrelated file (SQLite-header corruption).

        The shared primary client has no single owning thread — worker threads from stale-killed attempts
        may still be unwinding their SSL BIOs, and the codex-direct / MoA paths stream on the shared client
        itself. If we release an FD while another thread's SSL layer still caches the raw integer fd, the
        kernel can recycle it into an unrelated ``open()`` (e.g. ``kanban.db``) and the unwinding TLS flush
        then writes an application-data record into that file — the SQLite-header corruption documented in
        #29507/#70773.
        """
        if client is None:
            return
        try:
            shutdown_count = self._force_close_tcp_sockets(client)
            logger.info(
                "Shared OpenAI client retired (%s, tcp_shutdown=%d, fd_release=deferred_to_gc) %s",
                reason, shutdown_count, self._client_log_context(),
            )
        except Exception as exc:
            logger.debug("Shared OpenAI client retire failed (%s) %s error=%s", reason, self._client_log_context(), exc)

    def _drain_transports_after_abandonment(self, *, reason: str) -> int:
        """FD-safe transport drain for an abandoned (timed-out) worker; returns sockets shut down.

        The worker may be blocked in an OpenSSL read; hard-closing from the timeout thread releases FDs under a
        live BIO (native corruption / SIGSEGV). Only ``shutdown()`` so the read sees EOF and the worker closes itself.

        See #94248.
        A delegation deadline abandons this agent's daemon worker while it may still be blocked inside an
        in-flight OpenSSL ``read`` (Codex Responses stream, httpx request). This helper only ``shutdown()``s
        pooled sockets (safe from any thread), settling blocked reads with EOF/EPIPE so the worker can
        unwind and run the real close from its own thread. See #70773, #94248.
        """
        drained = 0
        # Shared primary client (codex-direct / MoA stream on it directly).
        try:
            client = getattr(self, "client", None)
            if client is not None:
                drained += self._force_close_tcp_sockets(client)
        except Exception:
            logger.debug("Abandoned-worker drain: shared client sweep failed", exc_info=True)
        # Cached per-request wire clients: abort (shutdown + poison the reuse slot) so the unwinding
        # worker discards them instead of re-caching.
        for slot_attr, abort, label in (
            (_OPENAI_SLOT, self._abort_request_openai_client, "request"),
            (_ANTHROPIC_SLOT, self._abort_request_anthropic_client, "anthropic"),
        ):
            try:
                with self._openai_client_lock():
                    cache = getattr(self, slot_attr, None)
                    cached = cache["client"] if cache else None
                if cached is not None:
                    abort(cached, reason=reason)
            except Exception:
                logger.debug("Abandoned-worker drain: %s client abort failed", label, exc_info=True)
        # Codex app-server session watches a private interrupt event.
        try:
            request_interrupt = getattr(getattr(self, "_codex_session", None), "request_interrupt", None)
            if callable(request_interrupt):
                request_interrupt()
        except Exception:
            logger.debug("Abandoned-worker drain: codex interrupt failed", exc_info=True)
        # Inline (cron-style) request abort hook, when registered.
        try:
            abort_active = getattr(self, "_active_request_abort", None)
            if callable(abort_active):
                abort_active(reason)
        except Exception:
            logger.debug("Abandoned-worker drain: active request abort failed", exc_info=True)
        logger.info(
            "Abandoned-worker transports drained (%s, tcp_shutdown=%d, fd_release=deferred_to_worker) %s",
            reason, drained, self._client_log_context(),
        )
        return drained

    def _replace_primary_openai_client(self, *, reason: str) -> bool:
        with self._openai_client_lock():
            old_client = getattr(self, "client", None)
            try:
                # MoA's ``client`` is an in-process facade, not an SDK client; generic rebuilds must preserve that.
                if (getattr(self, "provider", "") or "").strip().lower() == "moa":
                    from agent.moa_loop import build_moa_facade
                    new_client = build_moa_facade(self, self.model)
                else:
                    new_client = self._create_openai_client(self._client_kwargs, reason=reason, shared=True)
            except Exception as exc:
                logger.warning(
                    "Failed to rebuild shared primary client (%s) %s error=%s", reason, self._client_log_context(), exc,
                )
                return False
            self.client = new_client
        # Drain and retire any replaced MoA facade before retiring its sockets.
        from agent.moa_accounting import retire_moa_facade
        retire_moa_facade(self, old_client, new_client)
        # Never hard-close the replaced shared client (another thread may still be unwinding on the old pool).
        # #70773: never hard-close the replaced shared client from here — the caller may not be the thread
        # whose request is still unwinding on the old pool (credential rotation and dead-connection cleanup
        # run on the turn thread while stale-killed workers unwind; the codex-direct path streams on the
        # shared client itself). Retire it instead: sockets are shut down (FD-safe), FD release deferred to
        # GC.
        retire_client(
            self, old_client,
            lambda: self._retire_shared_openai_client(old_client, reason=f"replace:{reason}"),
        )
        return True

    def _ensure_primary_openai_client(self, *, reason: str) -> Any:
        with self._openai_client_lock():
            client = getattr(self, "client", None)
            if client is not None and not self._is_openai_client_closed(client):
                return client
            try:
                new_client = self._create_openai_client(self._client_kwargs, reason=reason, shared=True)
            except Exception as exc:
                logger.warning(
                    "Failed to recreate closed OpenAI client (%s) %s error=%s", reason, self._client_log_context(), exc,
                )
                raise RuntimeError("Failed to recreate closed OpenAI client") from exc
            self.client = new_client
        logger.warning(
            "Detected closed shared OpenAI client; recreated before use (%s) %s", reason, self._client_log_context(),
        )
        self._close_openai_client(client, reason=f"replace:{reason}", shared=True)
        return new_client

    @staticmethod
    def _api_kwargs_have_image_parts(api_kwargs: dict) -> bool:
        """True when the outbound request still has native image parts (Chat ``messages`` / Responses ``input``)."""
        if not isinstance(api_kwargs, dict):
            return False

        def _contains_image(value: Any) -> bool:
            if isinstance(value, dict):
                _part_type = value.get("type")
                return (isinstance(_part_type, str) and _part_type in {"image_url", "input_image"}) or any(
                    _contains_image(v) for v in value.values()
                )
            return isinstance(value, list) and any(_contains_image(v) for v in value)
        return any(
            _contains_image(item)
            for field in ("messages", "input")
            if isinstance(api_kwargs.get(field), list)
            for item in api_kwargs[field]
        )

    # ------------------------------------------------------------------ per-request client slots
    # One single-slot cache per client kind: {"client", "key", "poisoned", "in_use"}. Reuse keeps the warm httpx
    # pool between sequential calls; ``in_use`` keeps concurrent calls off one pool; ``poisoned`` marks a pool
    # whose sockets were shut from a stranger thread (never reuse it).
    # Reuse reasons: closes from the FD-owning worker's own finally after a response — the only closes that
    # attest a healthy pool. Poisoning still wins.
    _REQUEST_CLIENT_REUSE_REASONS = frozenset({"request_complete", "stream_request_complete"})

    def _request_slot(self, slot_attr: str) -> dict:
        cache = getattr(self, slot_attr, None)  # lazy: tests build agents via AIAgent.__new__ without __init__
        if cache is None:
            setattr(self, slot_attr, cache := {})
            _reset_slot(cache)
        return cache

    def _checkout_request_slot(self, slot_attr: str, key: Any) -> tuple:
        """Return ``(reusable_client, stale_client)``; at most one is non-None."""
        with self._openai_client_lock():
            cache = self._request_slot(slot_attr)
            cached = cache["client"]
            if cached is None or cache["in_use"]:
                return None, None
            if not cache["poisoned"] and cache["key"] == key and not self._is_openai_client_closed(cached):
                cache["in_use"] = True
                return cached, None
            # Key changed / poisoned / externally closed — rebuild. in_use was False, so closing the stale
            # client from this thread is FD-safe (no worker owns it).
            _reset_slot(cache)
            return None, cached

    def _store_request_slot(self, slot_attr: str, client: Any, key: Any) -> None:
        with self._openai_client_lock():
            cache = self._request_slot(slot_attr)
            if cache["client"] is None:
                cache.update(client=client, key=key, poisoned=False, in_use=True)
            # else: a concurrent call holds the slot — hand this client out untracked (fully closed later).

    def _release_request_slot(self, slot_attr: str, client: Any, reason: str) -> bool:
        """Owner-thread release; True when the client stays cached (clean finish, not poisoned)."""
        with self._openai_client_lock():
            cache = self._request_slot(slot_attr)
            if cache["client"] is client:
                if reason in self._REQUEST_CLIENT_REUSE_REASONS and not cache["poisoned"]:
                    cache["in_use"] = False
                    return True
                _reset_slot(cache)
        return False

    def _take_request_slot(self, slot_attr: str) -> tuple:
        """Teardown: empty the slot and return ``(client, was_in_use)``."""
        with self._openai_client_lock():
            cache = getattr(self, slot_attr, None)
            client, in_use = (cache["client"], bool(cache["in_use"])) if cache else (None, False)
            if cache is not None:
                _reset_slot(cache)
        return client, in_use

    def _abort_request_slot_client(self, slot_attr: str, client: Any, *, reason: str) -> None:
        """Cross-thread abort (interrupt loop, stale detector): ``shutdown(SHUT_RDWR)`` without releasing FDs.

        ``close()`` from a non-owning thread races the live SSL BIO and corrupts unrelated FDs; shutdown unblocks
        the owner's recv/send so it closes from its own context. The slot is poisoned so the pool is never reused.
        """
        if client is None:
            return
        anthropic = slot_attr == _ANTHROPIC_SLOT
        label = "Anthropic" if anthropic else "OpenAI"
        context = self._anthropic_log_context() if anthropic else self._client_log_context()
        with self._openai_client_lock():
            cache = self._request_slot(slot_attr)
            if cache["client"] is client:
                cache["poisoned"] = True
        try:
            # Non-HTTP providers cancel without closing owner-thread file descriptors.
            if callable(getattr(type(client), "cancel", None)):
                client.cancel()
                return
            shutdown_count = self._force_close_tcp_sockets(client)
            if codex_socket := vars(self).get("_codex_socket"):
                shutdown_count += codex_socket.abort(client, reason)
            # Zero sockets shut down means the worker stays blocked — WARN, not success.
            # tcp_force_closed=0 means the stranger-thread abort found no sockets to shut down — the worker
            # stays blocked in recv and the provider keeps the slot (#72975). Surface that as WARNING so it
            # cannot be mistaken for a successful abort in the logs.
            # See #72975.
            _log = logger.warning if shutdown_count == 0 else logger.info
            _log(
                "%s client aborted (%s, shared=False, tcp_force_closed=%d, deferred_close=stranger_thread) %s%s",
                label, reason, shutdown_count, context, _NO_SOCKETS_SUFFIX if shutdown_count == 0 else "",
            )
        except Exception as exc:
            logger.debug("%s client abort failed (%s, shared=False) %s error=%s", label, reason, context, exc)

    def _create_request_openai_client(self, *, reason: str, api_kwargs: Optional[dict] = None) -> Any:
        from unittest.mock import Mock
        primary_client = self._ensure_primary_openai_client(reason=reason)
        if self.provider == "moa" or isinstance(primary_client, Mock):
            return primary_client
        with self._openai_client_lock():
            request_kwargs = dict(self._client_kwargs)
        # No SDK retry loop: the outer loop owns retries/rotation/fallback, and SDK retries stretch a hung
        # request ~3x past our stale detector.
        request_kwargs["max_retries"] = 0
        if self._api_kwargs_have_image_parts(api_kwargs or {}):
            # Image requests get the route's image client headers on a request-scoped client (cache-keyed apart).
            from agent.provider_route_hooks import route_answer
            image_headers = route_answer("client_headers", provider=self.provider or "", scope=self,
                                         base_url=str(request_kwargs.get("base_url", "")),
                                         api_key=str(request_kwargs.get("api_key", "") or ""), has_images=True)
            if image_headers:
                request_kwargs["default_headers"] = {**(request_kwargs.get("default_headers") or {}), **image_headers}
        cached, stale = self._checkout_request_slot(_OPENAI_SLOT, request_kwargs)
        if cached is not None:
            return cached
        if stale is not None:
            self._close_openai_client(stale, reason=f"reuse_evict:{reason}", shared=False)
        client = self._create_openai_client(request_kwargs, reason=reason, shared=False)
        # Snapshot nested dicts (default_headers) so an aliased inner object can't mutate the cache key.
        snapshot = {k: dict(v) if isinstance(v, dict) else v for k, v in request_kwargs.items()}
        self._store_request_slot(_OPENAI_SLOT, client, snapshot)
        return client

    def _close_request_openai_client(self, client: Any, *, reason: str) -> None:
        if not self._release_request_slot(_OPENAI_SLOT, client, reason):
            self._close_openai_client(client, reason=reason, shared=False)

    def _close_cached_request_openai_client(self, *, reason: str) -> None:
        """Teardown hook: really close the cached per-request wire client (and the Codex WebSocket)."""
        if codex_socket := vars(self).get("_codex_socket"):
            codex_socket.close()
        client, in_use = self._take_request_slot(_OPENAI_SLOT)
        if client is None:
            return
        if in_use:
            # Checked out by a worker: close() here would release FDs from a stranger thread. Abort the
            # sockets; the worker's own finally does the real close.
            self._abort_request_openai_client(client, reason=f"{reason}_in_flight")
        else:
            self._close_openai_client(client, reason=reason, shared=False)

    def _abort_request_openai_client(self, client: Any, *, reason: str) -> None:
        self._abort_request_slot_client(_OPENAI_SLOT, client, reason=reason)

    def _request_anthropic_client_key(self) -> tuple:
        """Cache key over everything forcing a fresh client: credential, base URL/region, timeout, 1M-beta flag, provider.

        ``key[0]`` is the provider discriminator that ``_build_anthropic_client_for_key``
        dispatches on, so every provider needing a non-default SDK MUST have a branch here
        as well as there. A provider missing from this function silently keys as ``"direct"``
        and gets a direct-Anthropic client pointed at a non-Anthropic base_url.
        """
        _provider = getattr(self, "provider", None)
        if _provider == "bedrock":
            return ("bedrock", getattr(self, "_bedrock_region", "us-east-1") or "us-east-1",
                    get_provider_request_timeout(self.provider, self.model))
        if _provider == "vertex":
            # Claude-on-Vertex. The timeout belongs in the key because
            # ``build_anthropic_vertex_client`` bakes it into the client (a
            # ``/model`` switch changes it); project and region because they
            # decide the publisher route. No API key — ADC, not a bearer.
            return (
                "vertex",
                getattr(self, "_vertex_project_id", None),
                getattr(self, "_vertex_region", None) or "global",
                get_provider_request_timeout(_provider, getattr(self, "model", None)),
            )
        return (
            "direct", self._anthropic_api_key, getattr(self, "_anthropic_base_url", None),
            get_provider_request_timeout(self.provider, self.model), bool(getattr(self, "_oauth_1m_beta_disabled", False)),
            getattr(self, "provider", None), getattr(self, "requested_provider", None),
        )

    def _build_direct_anthropic_client(self, token: str, base_url: Any) -> Any:
        """Native Anthropic client for ``token``/``base_url`` with the provider/model request timeout."""
        if getattr(self, "provider", None) == "vertex":  # ADC-only: a pool key never authenticates Claude-on-Vertex
            return self._build_anthropic_client_for_key(self._request_anthropic_client_key())
        from agent.anthropic_adapter import build_anthropic_client
        # Only a named route passes its name (it binds that entry's extra_headers); a bare route stays URL-matched.
        named = {"requested_provider": rp} if (rp := getattr(self, "requested_provider", None)) else {}
        return build_anthropic_client(token, base_url, timeout=get_provider_request_timeout(self.provider, self.model),
                                      provider=self.provider, **named)

    def _anthropic_oauth_flag(self, token: str) -> bool:
        """OAuth flag only on native Anthropic routes; third-party Anthropic-protocol endpoints must not trip OAuth paths."""
        from agent.anthropic_credentials import anthropic_route_is_oauth
        return anthropic_route_is_oauth(getattr(self, "_anthropic_base_url", None), token, provider=self.provider)

    def _build_anthropic_client_for_key(self, key: tuple) -> Any:
        """Construct the SDK client for a ``_request_anthropic_client_key()`` tuple.

        Dispatch MUST stay in sync with ``_request_anthropic_client_key``: this client
        carries every in-flight request and is also what ``_rebuild_anthropic_client``
        swaps in, so a provider special-cased in the key function but not here (or the
        reverse) silently regresses to a direct-Anthropic client on a non-Anthropic URL.
        """
        from agent.anthropic_adapter import build_anthropic_bedrock_client, build_anthropic_client
        if key[0] == "bedrock":
            return build_anthropic_bedrock_client(key[1], timeout=key[2])
        if key[0] == "vertex":
            # Claude-on-Vertex. Only reachable when api_mode resolved to
            # anthropic_messages (Gemini on Vertex uses chat_completions and never
            # builds an Anthropic client). Project + region were stashed on the agent
            # during init from the runtime dict and travel in the cache key.
            #
            # Without this branch the fallthrough below builds a direct Anthropic
            # client whose base_url is the display-only Vertex publisher URL, so the
            # SDK POSTs to ``…/publishers/anthropic/v1/messages`` instead of
            # ``…/publishers/anthropic/models/<model>:rawPredict`` and every call 404s.
            from agent.anthropic_vertex_adapter import build_anthropic_vertex_client
            return build_anthropic_vertex_client(key[1], key[2], timeout=key[3])
        return build_anthropic_client(key[1], key[2], timeout=key[3], drop_context_1m_beta=key[4], provider=key[5],
                                      requested_provider=key[6])

    def _create_request_anthropic_client(self, *, reason: str) -> Any:
        """Build (or reuse) a request-local Anthropic client for one in-flight call.

        The watchdog must never ``close()`` a client a worker is still reading (fd recycled under a live SSL BIO →
        TLS record in a SQLite header); per-request clients let the stranger ``shutdown()`` while the owner closes.
        """
        if self.api_mode == "anthropic_messages":
            self._try_refresh_anthropic_client_credentials()
        key = self._request_anthropic_client_key()
        cached, stale = self._checkout_request_slot(_ANTHROPIC_SLOT, key)
        if cached is not None:
            return cached
        if stale is not None:
            self._close_request_anthropic_client(stale, reason=f"reuse_evict:{reason}")
        client = self._build_anthropic_client_for_key(key)
        logger.debug("Anthropic request client created (%s, shared=False) %s", reason, self._anthropic_log_context())
        self._store_request_slot(_ANTHROPIC_SLOT, client, key)
        return client

    def _close_request_anthropic_client(self, client: Any, *, reason: str) -> None:
        """Owner-thread close: clean finish keeps the pool warm; otherwise force-close sockets (CLOSE-WAIT) + SDK close."""
        if client is None or self._release_request_slot(_ANTHROPIC_SLOT, client, reason):
            return
        try:
            self._force_close_tcp_sockets(client)
            client.close()
            logger.info("Anthropic client closed (%s, shared=False) %s", reason, self._anthropic_log_context())
        except Exception as exc:
            logger.debug(
                "Anthropic client close failed (%s, shared=False) %s error=%s", reason, self._anthropic_log_context(), exc,
            )

    def _close_cached_request_anthropic_client(self, *, reason: str) -> None:
        """Teardown hook: really close the cached per-request Anthropic client."""
        client, in_use = self._take_request_slot(_ANTHROPIC_SLOT)
        if client is None:
            return
        if in_use:  # checked out by a worker — same reasoning as the OpenAI teardown hook
            self._abort_request_anthropic_client(client, reason=f"{reason}_in_flight")
            return
        with suppress(Exception):
            self._force_close_tcp_sockets(client)
            client.close()

    def _abort_request_anthropic_client(self, client: Any, *, reason: str) -> None:
        self._abort_request_slot_client(_ANTHROPIC_SLOT, client, reason=reason)

    def _close_retired_wire_clients(self) -> None:
        """Teardown hook: close the wire clients a credential rotation retired; one a keep-alive still holds
        is only socket-shut and left to that thread's ``release_client`` (see ``close_retired_clients``)."""
        close_retired_clients(self, self._force_close_tcp_sockets)

    # ------------------------------------------------------------------ credential refresh
    def _sync_client_kwargs_credentials(self) -> None:
        """Mirror ``self.api_key`` / ``self.base_url`` into the OpenAI-style client kwargs."""
        self._client_kwargs["api_key"] = self.api_key
        self._client_kwargs["base_url"] = self.base_url

    def _adopt_openai_credentials(self, api_key: str, base_url: str, *, reason: str) -> bool:
        """Apply a fresh key/base_url to the OpenAI-style kwargs and rebuild the shared client."""
        from agent.route_verdicts import reset_route_verdicts_if_moved
        prior_base_url = self.base_url
        self.api_key, self.base_url = api_key.strip(), base_url.strip().rstrip("/")
        route_changed = normalize_route_base_url(prior_base_url) != normalize_route_base_url(self.base_url)
        reset_route_verdicts_if_moved(self, prior_base_url)
        self._sync_client_kwargs_credentials()
        if route_changed and callable(getattr(self, "_reapply_route_client_config", None)):
            self._reapply_route_client_config(route_changed=True)
        return self._replace_primary_openai_client(reason=reason)

    @_credential_locked
    def _try_refresh_codex_client_credentials(self, *, force: bool = True) -> bool:
        if self.api_mode != "codex_responses" or self.provider not in {"openai-codex", "xai-oauth"}:
            return False
        # No silent account/workspace swap: a non-singleton credential (manual pool entry, explicit api_key=)
        # must not be replaced by a different account/workspace's tokens.
        provider_name = str(getattr(self, "provider", "") or "")

        def _same_principal(new_tok: str, cur_tok: str) -> bool:
            if provider_name == "openai-codex":
                from agent.credential_pool.entries import _codex_principal_identity
                id_new = _codex_principal_identity(new_tok)
                id_cur = _codex_principal_identity(cur_tok)
                return id_new is not None and id_new == id_cur
            return provider_name == "xai-oauth" and _same_jwt_subject(new_tok, cur_tok)

        try:
            from hermes_cli import auth as _auth
            resolve = (
                _auth.resolve_codex_runtime_credentials if provider_name == "openai-codex"
                else _auth.resolve_xai_oauth_runtime_credentials
            )
            singleton_now = resolve(refresh_if_expiring=False)
        except Exception as exc:
            logger.debug("%s singleton read failed: %s", provider_name, exc)
            return False
        singleton_key = str(singleton_now.get("api_key") or "").strip()
        old_key = str(self.api_key or "").strip()
        if singleton_key and old_key and singleton_key != old_key:
            if _same_principal(singleton_key, old_key):
                if not _jwt_expired(singleton_key):
                    return self._adopt_openai_credentials(
                        singleton_key, str(singleton_now.get("base_url") or self.base_url or ""),
                        reason=f"{provider_name}_same_account_adoption",
                    )
            else:
                logger.debug(
                    "%s singleton tokens differ from the active api_key; skipping singleton force-refresh to avoid "
                    "silent account swap. Reactive credential rotation should go through the pool.", provider_name,
                )
                return False
        if not force:
            return False
        try:
            expected_tok = singleton_key or old_key
            if expected_tok:
                creds = resolve(force_refresh=True, expected_access_token=expected_tok)
            else:
                creds = resolve(force_refresh=True)
        except Exception as exc:
            logger.debug("%s credential refresh failed: %s", provider_name, exc)
            return False
        api_key, base_url = creds.get("api_key"), creds.get("base_url")
        if not _valid_credential_pair(api_key, base_url):
            return False
        new_key = str(api_key).strip()
        if old_key and new_key == old_key:
            logger.debug("%s credential refresh returned the same token; refresh likely failed silently", provider_name)
            return False
        if old_key and not _same_principal(new_key, old_key):
            # Opaque non-JWT xAI OAuth tokens carry no subject claim to compare;
            # on an explicit forced refresh whose pre-read already matched old_key,
            # allow adoption when neither token is a JWT with a subject claim.
            opaque_xai_force = (
                force
                and provider_name == "xai-oauth"
                and not _decode_jwt_claims(new_key).get("sub")
                and not _decode_jwt_claims(old_key).get("sub")
            )
            if not opaque_xai_force:
                logger.debug("%s refreshed token belongs to a different principal; keeping current credential", provider_name)
                return False
        return self._adopt_openai_credentials(new_key, str(base_url), reason=f"{provider_name}_credential_refresh")

    @_credential_locked
    def _try_refresh_nous_client_credentials(self, *, force: bool = True, require_account: str | None = None) -> bool:
        # Portal serves anthropic/* on the native Messages route, so either client kind may hold the expiring JWT.
        if self.provider != "nous" or self.api_mode not in ("chat_completions", "anthropic_messages"):
            return False
        try:
            from hermes_cli.auth import resolve_nous_runtime_credentials
            timeout = env_float("HERMES_NOUS_TIMEOUT_SECONDS", 15)
            # Pass the bearer that just 401'd so a refresh already done by a sibling process is
            # adopted instead of rotating the grant again.
            creds = resolve_nous_runtime_credentials(
                timeout_seconds=timeout, force_refresh=force, stale_access_token=self.api_key or None,
            )
        except Exception as exc:
            logger.debug("Nous credential refresh failed: %s", exc)
            return False
        api_key, base_url = creds.get("api_key"), creds.get("base_url")
        if not _valid_credential_pair(api_key, base_url):
            return False
        if (str(api_key).strip() == str(self.api_key or "").strip()
                and str(base_url).strip().rstrip("/") == str(self.base_url or "").strip().rstrip("/")):
            return False  # store holds the same key on the same route: nothing to adopt, no client rebuild
        if require_account is not None:
            try:
                from hermes_cli.auth_constants import _decode_jwt_claims
                new_account = _decode_jwt_claims(str(api_key)).get("sub")
            except Exception:
                new_account = None
            if str(new_account or "") != require_account:
                logger.info(
                    "Nous pre-expiry adoption skipped: the store's key belongs to a different account "
                    "than the one in hand; keeping the current credential."
                )
                return False
        if self.api_mode == "anthropic_messages":
            from agent.route_verdicts import reset_route_verdicts_if_moved
            prior_base_url = self.base_url
            self.api_key, self.base_url = api_key.strip(), base_url.strip().rstrip("/")
            reset_route_verdicts_if_moved(self, prior_base_url)
            self._anthropic_api_key, self._anthropic_base_url = self.api_key, self.base_url
            self._rebuild_anthropic_client()
            return True
        # Nous requests should not inherit OpenRouter-only attribution headers.
        self._client_kwargs.pop("default_headers", None)
        return self._adopt_openai_credentials(api_key, base_url, reason="nous_credential_refresh")

    # Adopt a fresh key this many seconds before the one in hand expires. Wider than the store's
    # own refresh skew (120 s) so the keepalive has normally already minted the replacement.
    _NOUS_KEY_ADOPT_SKEW_S = 180

    def _adopt_nous_key_before_expiry(self) -> bool:
        """Swap in a fresh Nous agent key BEFORE the one in hand expires, so the request never 401s.

        The agent key is a JWT; its ``exp`` is read locally (no network). Inside the skew the store
        is re-read under the auth-store lock: the keepalive thread normally holds a fresh key already
        (adopt, no POST), otherwise ONE refresh runs and every peer adopts its result. Before this,
        every agent in a process learned about the hourly expiry from its own 401, all in the same
        minute (620 in one 200-subagent run), and the pool benched the sole credential for all of
        them. Returns True when a new key was adopted.

        Identity guard: the replacement must belong to the SAME account (``sub`` claim) as the key
        in hand. The store holds the logged-in singleton; an agent running on an explicitly supplied
        or pool-selected key for a different account must never be silently moved onto it (that
        changes who is billed). When either side lacks a ``sub`` nothing is adopted here; the
        reactive 401 path is unchanged.
        """
        if getattr(self, "provider", "") != "nous" or not getattr(self, "api_key", None):
            return False
        try:
            from hermes_cli.auth_constants import _decode_jwt_claims
            claims = _decode_jwt_claims(self.api_key)
        except Exception:
            return False
        exp, account = claims.get("exp"), claims.get("sub")
        if not account or not isinstance(exp, (int, float)) or exp - time.time() > self._NOUS_KEY_ADOPT_SKEW_S:
            return False
        try:
            return self._try_refresh_nous_client_credentials(force=False, require_account=str(account))
        except Exception:
            logger.debug("Nous key pre-expiry adoption failed", exc_info=True)
            return False


    def _refresh_request_credentials(self) -> None:
        """The credential step the turn loop takes before each main-model request, for a sender outside
        the loop (the prompt-cache keep-alive): adopt a Nous key about to expire (every loop iteration
        does) and re-resolve a rotating Anthropic credential (every Messages request client does). Each
        rebuilds ``client`` / ``_anthropic_client`` when it adopts a new credential."""
        self._adopt_nous_key_before_expiry()
        if self.api_mode == "anthropic_messages":
            self._try_refresh_anthropic_client_credentials()

    def _resolve_env_credentials(self) -> Optional[tuple]:
        """Current ``.env``-sourced ``(api_key, base_url, default_base)`` for this provider, or ``None``.

        Covers registry api-key providers and named custom providers with ``key_env``.
        """
        try:
            from agent.credential_pool import get_env_prefer_dotenv
            from hermes_cli.auth import PROVIDER_REGISTRY
        except ImportError:
            return None
        pconfig = PROVIDER_REGISTRY.get(self.provider)
        if pconfig and getattr(pconfig, "auth_type", "") == "api_key" and getattr(pconfig, "api_key_env_vars", ()):
            # First non-empty env var wins (lazy: later vars are not read).
            api_key = next((k for k in (get_env_prefer_dotenv(v).strip() for v in pconfig.api_key_env_vars) if k), "")
            if not api_key:
                return None
            url_var = pconfig.base_url_env_var
            env_url = get_env_prefer_dotenv(url_var).strip().rstrip("/") if url_var else ""
            default_base = (pconfig.inference_base_url or "").strip().rstrip("/")
            base_url = env_url or default_base
            if self.provider in {"actual", "kimi-coding", "zai"}:
                from hermes_cli.auth import resolve_provider_base_url

                if self.provider == "actual":
                    from hermes_cli.runtime_provider import _config_base_url_for_provider, _get_model_config
                    env_url = _config_base_url_for_provider(_get_model_config(), "actual") or env_url
                base_url = resolve_provider_base_url(
                    self.provider, api_key, pconfig.inference_base_url, env_url, bundled_only=True,
                ).rstrip("/")
        elif self.provider == "custom":
            # Named custom provider: identity in config, credential in key_env; no key_env → nothing to watch.
            try:
                from hermes_cli.runtime_provider import _get_named_custom_provider
            except ImportError:
                return None
            custom_provider = _get_named_custom_provider(getattr(self, "requested_provider", "") or "")
            key_env = str((custom_provider or {}).get("key_env") or "").strip()
            api_key = get_env_prefer_dotenv(key_env).strip() if key_env else ""
            if not custom_provider or not api_key:
                return None
            # Custom providers pin base_url in config, so only key edits are adopted here.
            base_url = default_base = str(custom_provider.get("base_url") or "").strip().rstrip("/")
        else:
            return None
        if not base_url:
            return None
        return api_key, base_url, default_base

    def _should_adopt_env_credentials(self, api_key: str, base_url: str, default_base: str) -> bool:
        """Adopt only env *edits* (resolved value changed since last look), never drift from ``self.*``:
        pool rotation/failover and a config ``model.base_url`` legitimately move the session."""
        if self.api_key and self.api_key == getattr(self, "_launch_api_key", None):
            # An explicit launch key (``--api-key``) outranks .env in the route's own resolver every
            # turn; .env is not this session's credential source, so neither a first look nor a later
            # edit may swap it out (#142362).
            return False
        from gateway.session_policy import pinned_by_launch
        if pinned_by_launch(self.base_url):
            return False  # typed with --base-url: being the registry default does not make it the boot default
        prev = getattr(self, "_env_creds_seen", None)
        current_base = (self.base_url or "").strip().rstrip("/")
        unchanged = base_url == current_base and api_key == self.api_key
        if prev is None:
            # First look: adopt only the boot-default case (anything else is unattributable on turn one), and
            # never stomp a pool-rotated key.
            pool_rotated = (
                api_key != self.api_key and getattr(self, "_credential_pool", None) is not None
                and getattr(self, "_credential_pool_entry_id", None)
            )
            return current_base == default_base and not unchanged and not pool_rotated
        # Adopt only while the session still runs on the registry default or the previously-seen env value.
        return (base_url, api_key) != prev and current_base in {default_base, prev[0]} and not unchanged

    @_credential_locked
    def _try_refresh_env_client_credentials(self) -> bool:
        """Adopt ``~/.hermes/.env`` credential/base-url edits at the turn boundary (a Settings save updates ``.env``
        but a live worker keeps init-time values). Adoption rule: ``_should_adopt_env_credentials``.

        Covers api-key registry providers and named custom providers with a ``key_env`` (#67935) — the
        latter resolve to ``provider="custom"`` with no registry entry, so they are matched through the
        runtime provider's config lookup instead.
        """
        if self.api_mode != "chat_completions" or getattr(self, "_fallback_activated", False):
            return False
        resolved = self._resolve_env_credentials()
        if resolved is None:
            return False
        api_key, base_url, default_base = resolved
        if not self._should_adopt_env_credentials(api_key, base_url, default_base):
            self._env_creds_seen = (base_url, api_key)
            return False
        route_changed = normalize_route_base_url(self.base_url) != normalize_route_base_url(base_url)
        prior_api_key, prior_base_url = self.api_key, self.base_url
        prior_client_kwargs = dict(self._client_kwargs)
        from agent.route_verdicts import apply_route_verdicts, snapshot_route_verdicts
        prior_verdicts = snapshot_route_verdicts(self)
        self.api_key, self.base_url = api_key, base_url
        self._sync_client_kwargs_credentials()
        # A base-url change moves the route: recompute TLS material and default headers.
        self._reapply_route_client_config(route_changed=route_changed)
        if not self._replace_primary_openai_client(reason="env_credential_refresh"):
            # Leave the baseline un-advanced (retry next turn); roll the agent back to match the live client.
            self.api_key, self.base_url = prior_api_key, prior_base_url
            self._client_kwargs.clear()
            self._client_kwargs.update(prior_client_kwargs)
            apply_route_verdicts(self, prior_verdicts)
            return False
        # Rebind the pool entry id to the adopted key, or the next 429 quarantines the wrong credential.
        try:
            from agent.agent_runtime_helpers import sync_credential_pool_entry_id
            sync_credential_pool_entry_id(self)
        except Exception:
            logger.debug("sync_credential_pool_entry_id after env refresh failed", exc_info=True)
        self._env_creds_seen = (base_url, api_key)
        logger.info("Applied updated .env credentials for %s: endpoint %s", self.provider, self.base_url)
        return True

    def _try_refresh_vertex_client_credentials(self) -> bool:
        """Re-mint the Vertex OAuth2 token (~1h TTL; long sessions 401 on the expired bearer) and rebuild the client."""
        if self.api_mode != "chat_completions" or self.provider != "vertex":
            return False
        try:
            from agent.vertex_adapter import get_vertex_config
            token, base_url = get_vertex_config()
        except Exception as exc:
            logger.debug("Vertex credential refresh failed: %s", exc)
            return False
        ok = _valid_credential_pair(token, base_url) and self._adopt_openai_credentials(
            token, base_url, reason="vertex_credential_refresh",
        )
        if ok:
            logger.info("Vertex AI OAuth token refreshed")
        return ok

    def _try_refresh_provider_runtime_credentials(self, *, reason: str) -> bool:
        """Re-mint the live credential through the provider profile's ``refresh_runtime_credentials``
        and rebuild the shared client (caller enforces the single-shot guard). ``reason``:
        ``unauthorized`` (401) or ``stale`` (a non-auth error the profile reads as a stale credential)."""
        from agent.conversation_loop import _credential_refresh_profile
        from agent.provider_route_hooks import ask_on_error_path
        profile = _credential_refresh_profile(self)
        refreshed = ask_on_error_path(profile, "refresh_runtime_credentials", None, reason=reason) if profile else None
        if not (isinstance(refreshed, (tuple, list)) and len(refreshed) == 2 and refreshed[0]):
            return False
        token, base_url = refreshed
        self.api_key = token
        if base_url:
            from agent.route_verdicts import reset_route_verdicts_if_moved
            prior_base_url, self.base_url = self.base_url, base_url.rstrip("/")
            reset_route_verdicts_if_moved(self, prior_base_url)
        self._sync_client_kwargs_credentials()
        self._apply_client_headers_for_base_url(str(self.base_url or ""))
        return self._replace_primary_openai_client(reason=f"{profile.name}_credential_{reason}")

    def _try_refresh_anthropic_client_credentials(self) -> bool:
        return self._refresh_anthropic_client_credentials(after_401=False)

    def _refresh_anthropic_after_401(self) -> bool:
        """401 recovery's second step, after ``_try_refresh_anthropic_client_credentials`` found nothing newer:
        force-refresh the credential that issued the rejected token (#149065). A bound pool already forced its row."""
        return self._refresh_anthropic_client_credentials(after_401=True)

    @_credential_locked
    def _refresh_anthropic_client_credentials(self, *, after_401: bool) -> bool:
        # Only native Anthropic rotates OAuth tokens; other anthropic_messages providers (MiniMax, Alibaba, ...)
        # and Azure use static keys — a refresh would pick up the ~/.claude OAuth token and break auth.
        anthropic_base_url = getattr(self, "_anthropic_base_url", "") or ""
        if (
            self.api_mode != "anthropic_messages" or not hasattr(self, "_anthropic_api_key")
            or self.provider != "anthropic" or base_url_host_matches(anthropic_base_url, "azure.com")
        ):
            return False
        # A key the route was bound with explicitly (fallback entry api_key/key_env) is the operator's choice:
        # re-resolving globally would swap in the ~/.claude OAuth token and silently undo the fallback, so it
        # follows only its own source. An explicit OAuth token is still the rotating kind, so it keeps refreshing
        # below. This applies only while that explicit key is the one in use, so any restore path that moves off
        # it re-enables refresh.
        explicit_key = getattr(self, "_explicit_route_api_key", None)
        if explicit_key and explicit_key == self._anthropic_api_key and not self._anthropic_oauth_flag(explicit_key):
            return self._refresh_explicit_route_key(explicit_key)
        # Off the official hosts (a /anthropic proxy the resolver accepts, or a URL-bearing alias,
        # #28660) rotate only a credential the endpoint already holds: swapping a custom key for
        # ANTHROPIC_API_KEY / the OAuth token would leak it (#17829). Hostname match, not substring,
        # so ``proxy.example/anthropic.com`` stays foreign.
        official_host = not anthropic_base_url or any(
            base_url_host_matches(anthropic_base_url, host) for host in ("anthropic.com", "claude.com"))
        current_key = str(self._anthropic_api_key or "")
        if not official_host and not (current_key.startswith("sk-ant-") or getattr(self, "_is_anthropic_oauth", False)):
            return False
        # A pool-bound agent renews only its own row: the global resolver below walks env vars,
        # Claude Code credentials and the pool's first row, so it would send another account's token
        # while errors were still attributed to the bound row.
        pool = self._bound_anthropic_pool()
        if pool is not None:
            return not after_401 and self._refresh_bound_anthropic_pool_entry(pool)
        from agent.anthropic_credentials import refresh_anthropic_token_for_failed_key, resolve_anthropic_token
        launch_key = getattr(self, "_launch_api_key", None)
        if launch_key and launch_key == current_key:
            # An explicit launch key (``--api-key``, a session credential ref) outranks the ambient resolver,
            # which answers with ANTHROPIC_API_KEY or another login. Only a 401 renews it, and only through
            # the credential that issued it.
            return after_401 and self._adopt_launch_key_refresh(launch_key, refresh_anthropic_token_for_failed_key)
        # One 401, one resolution: the second step reuses the first step's answer, because the resolver itself
        # refreshes an expired Claude Code login and asking again would spend that grant a second time.
        seen = self.__dict__.pop("_anthropic_401_resolution", None) if after_401 else None
        new_token = seen[1] if seen and seen[0] == current_key else None
        if new_token is None:
            try:
                new_token = resolve_anthropic_token(model=self.model)
            except Exception:
                logger.debug("Anthropic credential refresh failed", exc_info=True)
                return False
            new_token = new_token.strip() if isinstance(new_token, str) else ""
            self._anthropic_401_resolution = (current_key, new_token)
        if after_401 and new_token and new_token == current_key.strip():
            # The resolver does not refresh pool rows, so the expired token comes straight back and the 401 is
            # final (#149065). Refresh the credential that issued it (that path adopts a peer's rotation itself).
            try:
                new_token = refresh_anthropic_token_for_failed_key(new_token) or ""
            except Exception:
                logger.debug("Anthropic credential refresh after 401 failed", exc_info=True)
                return False
        return self._adopt_anthropic_token(new_token)

    def _adopt_launch_key_refresh(self, launch_key: str, refresh) -> bool:
        try:
            new_token = refresh(launch_key) or ""
        except Exception:
            logger.debug("Anthropic launch-key refresh after 401 failed", exc_info=True)
            return False
        if not self._adopt_anthropic_token(new_token):
            return False
        self._launch_api_key = new_token  # the session keeps owning the renewed token
        return True

    def _refresh_explicit_route_key(self, explicit_key: str) -> bool:
        """Re-read an explicit fallback key from its own source: a rotated ``key_env`` value goes out on the
        next request, while an inline ``api_key`` (or an unset variable) keeps the key in hand."""
        from hermes_cli.fallback_config import resolve_entry_api_key
        new_token = resolve_entry_api_key(getattr(self, "_explicit_route_entry", None)) or ""
        if not new_token or new_token == explicit_key or not self._adopt_anthropic_token(new_token):
            return False
        self._explicit_route_api_key = new_token
        return True

    def _adopt_anthropic_token(self, new_token: str) -> bool:
        """Rebuild the Anthropic client on ``new_token`` and move every holder of the old one."""
        if not new_token or new_token == self._anthropic_api_key:
            return False
        try:
            base_url = getattr(self, "_anthropic_base_url", None)
            client = self._build_direct_anthropic_client(new_token, base_url)
        except Exception as exc:
            logger.warning("Failed to rebuild Anthropic client after credential refresh: %s", exc, exc_info=True)
            return False
        with credential_refresh_lock(self):
            old_token, old_client = self._anthropic_api_key, getattr(self, "_anthropic_client", None)
            self._anthropic_client = client
            self._anthropic_api_key, self._is_anthropic_oauth = new_token, self._anthropic_oauth_flag(new_token)
            if self.api_key == old_token:
                self.api_key = new_token
        if old_client is not None:  # a failed rebuild above left the live client untouched
            retire_client(self, old_client, lambda c=old_client: c.close())
        self._move_anthropic_token_holders(old_token, new_token)
        return True

    def _move_anthropic_token_holders(self, old_token: str, new_token: str) -> None:
        # A refresh revokes the old token: every holder of it (the compressor's main_runtime, the
        # fallback-restore snapshot, the turn's aux runtime) must move too, or compression 401s for
        # the session's life.
        if not old_token or old_token == new_token:
            return
        cc = getattr(self, "context_compressor", None)
        if cc is not None and getattr(cc, "api_key", None) == old_token:
            cc.api_key = new_token
        rt = getattr(self, "_primary_runtime", None) or {}
        if rt.get("anthropic_api_key") == old_token:  # fallback restore rebuilds from the key + flag pair
            rt["is_anthropic_oauth"] = self._is_anthropic_oauth
        for k in ("api_key", "anthropic_api_key", "compressor_api_key"):
            if rt.get(k) == old_token:
                rt[k] = new_token
        # The turn's aux runtime was published before the first request triggered this refresh, so
        # same-turn `auto` aux calls (approvals, goal judge, plugin llm) would still send the revoked token.
        from agent.auxiliary_key_rotation import rotate_runtime_main_api_key
        rotate_runtime_main_api_key(old_token, new_token)

    def _bound_anthropic_pool(self):
        """The Anthropic credential pool this agent is bound to, or ``None``: a bound agent's credential
        is one pool row, renewed and rotated only through the pool."""
        pool = getattr(self, "_credential_pool", None)
        return pool if pool is not None and getattr(pool, "provider", None) == "anthropic" else None

    def _refresh_rejected_bound_anthropic_row(self) -> bool:
        """The bound pool row's token was rejected before its local expiry: force-refresh that row
        (``try_refresh_matching``, the turn's pool recovery's renewal) and adopt it, never rotating to or
        benching another row. For a sender outside the turn's pool recovery (the prompt-cache keep-alive)."""
        pool = self._bound_anthropic_pool()
        if pool is None or self.provider != "anthropic":
            return False
        key_hint = getattr(self, "api_key", None) or None
        entry = pool.try_refresh_matching(api_key_hint=key_hint, credential_id=getattr(self, "_credential_pool_entry_id", None))
        if entry is None or not entry.runtime_api_key or entry.runtime_api_key == key_hint:
            return False
        old_token = str(self._anthropic_api_key or "")
        if not self._swap_credential(entry):
            return False
        self._move_anthropic_token_holders(old_token, entry.runtime_api_key)
        return True

    def _refresh_bound_anthropic_pool_entry(self, pool) -> bool:
        """Credential refresh (pre-request and the one-shot 401 retry) for a pool-bound agent: renew
        only the bound row, never another account.

        The binding is the key the agent sends (``api_key``), else ``_credential_pool_entry_id`` (a
        sibling or the Claude Code CLI rotated the row's token). A benched, DEAD or vanished row
        leaves the agent on its key; reactive recovery owns those. ``_swap_credential`` moves the wire
        key, ``api_key`` and the entry id together so a later 429/401 is attributed to the credential
        that actually sent the request.
        """
        from agent.credential_pool_bound_refresh import refresh_bound_entry
        try:
            key_hint = getattr(self, "api_key", None) or None
            credential_id = (pool.entry_id_for_api_key(key_hint) if key_hint else None) or getattr(
                self, "_credential_pool_entry_id", None)
            entry = refresh_bound_entry(pool, credential_id) if credential_id else None
        except Exception as exc:  # health: allow BLE001 -- a broken pool must not fail the request; logged with traceback
            log = logger.debug if getattr(self, "_anthropic_pool_refresh_warned", False) else logger.warning
            self._anthropic_pool_refresh_warned = True
            log("Anthropic pool credential refresh failed (%s); keeping the current key. "
                "Check the anthropic rows with `hermes auth list anthropic`.", exc, exc_info=True)
            return False
        if entry is None or not getattr(entry, "runtime_api_key", None):
            return False
        runtime_key = entry.runtime_api_key
        if (runtime_key == self._anthropic_api_key and runtime_key == key_hint
                and entry.id == getattr(self, "_credential_pool_entry_id", None)):
            return False
        old_token = str(self._anthropic_api_key or "")
        # A refused swap (route cannot serve the model) leaves the agent untouched: "no refresh".
        if not self._swap_credential(entry):
            return False
        self._move_anthropic_token_holders(old_token, runtime_key)
        return True

    # ------------------------------------------------------------------ route-derived client config
    def _apply_client_headers_for_base_url(self, base_url: str, *, apply_user_headers: bool = True) -> None:
        for host, build in _ROUTE_DEFAULT_HEADERS:
            if base_url_host_matches(base_url, host) and (built := build(self, base_url)):
                self._client_kwargs["default_headers"] = built
                break
        else:
            # No URL-specific headers — a profile's endpoint headers, else profile.default_headers, else clear.
            self._client_kwargs.pop("default_headers", None)
            from agent.provider_route_hooks import route_answer
            route_headers = route_answer("client_headers", provider=self.provider or "", base_url=base_url, scope=self,
                                         api_key=str(self._client_kwargs.get("api_key", "") or ""))
            if route_headers:
                self._client_kwargs["default_headers"] = dict(route_headers)
            with suppress(Exception):
                from providers import get_provider_profile
                profile = get_provider_profile(self.provider)
                if (not route_headers and profile and profile.default_headers
                        and (profile_headers := dict(profile.default_headers))):
                    self._client_kwargs["default_headers"] = profile_headers
        # User overrides win over URL/profile defaults for the same route; a swap to another endpoint must not
        # inherit them.
        if apply_user_headers:
            self._apply_user_default_headers()
        # Per-provider extra_headers last so they survive swaps/rebuilds. SECURITY: may carry credentials; never log.
        if self.api_mode not in ("anthropic_messages", "bedrock_converse"):
            try:
                from agent.custom_entry_pool import custom_header_name
                from hermes_cli.config import apply_custom_provider_extra_headers_to_client_kwargs
                apply_custom_provider_extra_headers_to_client_kwargs(self._client_kwargs, base_url, provider_name=(
                    custom_header_name(getattr(self, "provider", None), getattr(self, "requested_provider", None), base_url,
                                       getattr(self, "api_key", None))))
            except Exception:
                logger.debug("custom-provider extra_headers skipped", exc_info=True)

    def _apply_user_default_headers(self) -> None:
        """Merge config ``model.default_headers`` onto the OpenAI client (user wins; WAFs rejecting SDK headers).
        Delegates to ``agent.auxiliary_client`` so main and aux clients cannot drift. No-op for Anthropic/Bedrock."""
        if self.api_mode in ("anthropic_messages", "bedrock_converse"):
            return
        from agent.auxiliary_client import _apply_user_default_headers as _merge_user_headers
        kwargs = self._client_kwargs
        if merged := _merge_user_headers(kwargs.get("default_headers"), kwargs.get("base_url")):
            kwargs["default_headers"] = merged

    def _swap_credential(self, entry) -> bool:
        """Adopt *entry* as the live credential. Returns False, changing nothing, when the entry's
        route cannot serve this conversation's model (a conversation's model is never rewritten by a
        rotation; the caller treats a refused swap as "no entry")."""
        runtime_key = getattr(entry, "runtime_api_key", None) or getattr(entry, "access_token", "")
        runtime_key = _prepared_pool_key(getattr(self, "provider", None), entry, runtime_key)
        if _blank_key(runtime_key):  # an exchange that yielded nothing must not install an empty bearer
            logger.info("Credential %s skipped: no usable key after preparation", getattr(entry, "id", "?"))
            return False
        runtime_base = getattr(entry, "runtime_base_url", None) or getattr(entry, "base_url", None) or self.base_url
        if getattr(self, "provider", None) == "xai-oauth":
            from hermes_cli.runtime_provider import pool_row_route_override
            runtime_base = pool_row_route_override("xai-oauth", runtime_base) or runtime_base
        from hermes_cli.providers import is_actual_route
        actual_route = is_actual_route(getattr(self, "provider", ""), runtime_base)
        if actual_route:
            from hermes_cli.auth import normalize_actual_base_url
            runtime_base = normalize_actual_base_url(runtime_base)
        stripped_base = runtime_base.rstrip("/") if isinstance(runtime_base, str) else runtime_base
        # Refuse BEFORE any state changes below: a refused swap must leave the agent exactly as it was.
        from hermes_cli.anon_auth import route_can_serve_model
        if not route_can_serve_model(getattr(self, "provider", None), stripped_base, getattr(self, "model", None)):
            logger.info("Credential %s skipped: its route cannot serve model %s", getattr(entry, "id", "?"), self.model)
            return False
        if getattr(self, "provider", None) == "anthropic" and base_url_host_matches(str(stripped_base or ""), "azure.com"):
            from hermes_cli.runtime_provider import anthropic_foundry_entry_ok
            if not anthropic_foundry_entry_ok(entry, stripped_base):  # an OAuth/unbound row never reaches Foundry (#154242)
                logger.info("Credential %s skipped: not a key bound to this Foundry endpoint", getattr(entry, "id", "?"))
                return False
        if actual_route:
            self.api_mode = "chat_completions"
            if hasattr(self, "_transport_cache"):
                self._transport_cache.clear()
        entry_id = getattr(entry, "id", None)
        route_changed = normalize_route_base_url(self.base_url) != normalize_route_base_url(runtime_base)
        if self.api_mode == "anthropic_messages":
            # Built before anything is published: a slow build must leave the identity a keep-alive's 401 is
            # attributed to (the key and row that sent it) untouched until its client is in place.
            client = self._build_direct_anthropic_client(runtime_key, stripped_base)
            with credential_refresh_lock(self):
                old_key, old_client = getattr(self, "api_key", None), getattr(self, "_anthropic_client", None)
                self._anthropic_client = client
                self._anthropic_api_key, self._anthropic_base_url = runtime_key, stripped_base
                self._is_anthropic_oauth = self._anthropic_oauth_flag(runtime_key)
                self.api_key, self.base_url, self._credential_pool_entry_id = runtime_key, stripped_base, entry_id
            if old_client is not None:
                retire_client(self, old_client, lambda c=old_client: c.close())
            # A moved route's copies belong to the old endpoint; adopt_main_credential re-checks them.
            if route_changed:
                from agent.route_verdicts import reset_route_verdicts
                reset_route_verdicts(self)
            else:
                _follow_swap(self, old_key, runtime_key)
            return True
        with credential_refresh_lock(self):
            old_key = getattr(self, "api_key", None)
            self.api_key, self.base_url, self._credential_pool_entry_id = runtime_key, stripped_base, entry_id
        if not route_changed:
            _follow_swap(self, old_key, runtime_key)
        # Inlined (not _sync_client_kwargs_credentials): tests call this unbound on a SimpleNamespace agent.
        self._client_kwargs["api_key"] = self.api_key
        self._client_kwargs["base_url"] = self.base_url
        self._reapply_route_client_config(route_changed=route_changed)
        self._replace_primary_openai_client(reason="credential_rotation")
        return True

    def _reapply_route_client_config(self, *, route_changed: bool) -> None:
        """Recompute route-derived client kwargs (TLS material, default headers) for ``self.base_url``.

        Any rebuild that may have moved ``base_url`` must call this, or (for code that assigns a
        refreshed ``base_url`` directly) ``route_verdicts.reset_route_verdicts_if_moved``; otherwise the
        new endpoint inherits the old config (including the old endpoint's rejection verdicts).
        """
        if route_changed:
            from agent.route_verdicts import reset_route_verdicts
            reset_route_verdicts(self)
        self._client_kwargs.pop("ssl_verify", None)
        self._client_kwargs.pop("ssl_ca_cert", None)
        try:
            from hermes_cli.config import (
                apply_custom_provider_tls_to_client_kwargs, get_compatible_custom_providers, load_config_readonly,
            )
            apply_custom_provider_tls_to_client_kwargs(
                self._client_kwargs, str(self.base_url or ""), get_compatible_custom_providers(load_config_readonly()),
            )
        except Exception:
            logger.debug("custom-provider TLS resolution skipped on credential rotation", exc_info=True)
        self._apply_client_headers_for_base_url(self.base_url, apply_user_headers=not route_changed)

    def _anthropic_messages_create(self, api_kwargs: dict, *, client: Any = None):
        # A supplied request-local client was already refreshed in _create_request_anthropic_client.
        if client is None and self.api_mode == "anthropic_messages":
            self._try_refresh_anthropic_client_credentials()
        # Strips Responses-only kwargs that leak in under an api_mode-flip race.
        from agent.anthropic_adapter import create_anthropic_message
        # on_response: rate-limit + credits state live in response headers, which the parsed Message drops.
        return create_anthropic_message(
            client or self._anthropic_client, api_kwargs, log_prefix=getattr(self, "log_prefix", ""),
            prefer_stream=not bool(getattr(self, "_disable_streaming", False)),
            on_response=self._capture_anthropic_response_headers,
        )

    def _rebuild_anthropic_client(self) -> None:
        """Rebuild the Anthropic client after an interrupt/stale call.

        Per-provider SDK selection (Bedrock, Claude-on-Vertex, direct + 1M-beta flag) lives
        entirely in ``_request_anthropic_client_key`` / ``_build_anthropic_client_for_key``,
        so this path and the request-local client can never drift apart.
        """
        self._anthropic_client = self._build_anthropic_client_for_key(self._request_anthropic_client_key())
