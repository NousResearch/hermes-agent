from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin, urlsplit

import anyio

from tools.mcp.oauth_provider import HermesProviderMixin

logger = logging.getLogger(__name__)

try:
    from mcp.client.auth.oauth2 import OAuthClientProvider as _SDKOAuthClientProvider
    _SDK_BASES: tuple = (_SDKOAuthClientProvider,)
except ImportError:
    _SDK_BASES = ()


def _config_fingerprint(oauth_config: Optional[dict]) -> str:
    if not oauth_config:
        return ""
    try:
        raw = json.dumps(oauth_config, sort_keys=True, default=str).encode("utf-8")
    except TypeError:
        raw = repr(oauth_config).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class _ProviderEntry:
    server_url: str
    oauth_config: Optional[dict]
    config_fingerprint: str = ""
    provider: Optional[Any] = None
    last_mtime_ns: int = 0
    last_version: tuple = ()
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_401: dict[str, asyncio.Future[bool]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.config_fingerprint:
            self.config_fingerprint = _config_fingerprint(self.oauth_config)


class HermesMCPOAuthProvider(HermesProviderMixin, *_SDK_BASES):
    _hermes_logger = logger

    def __init__(
        self,
        *args: Any,
        server_name: str = "",
        preregistered: bool = False,
        hermes_home: str = "",
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        # mcp 2.x uses a task-owned anyio.Lock held across the yielded request; HTTPX may close from another task.
        self.context.lock = anyio.Semaphore(1, max_value=1)
        self._hermes_server_name = server_name
        self._hermes_home = hermes_home
        self._hermes_preregistered = preregistered

    def _hermes_storage(self):
        from tools.mcp.oauth import HermesTokenStorage
        return self.context.storage if isinstance(self.context.storage, HermesTokenStorage) else None

    def _log_nonfatal(self, what: str, exc: BaseException) -> None:
        logger.debug("MCP OAuth '%s': %s failed (non-fatal): %s", self._hermes_server_name, what, exc)

    async def _initialize(self) -> None:
        await super()._initialize()
        tokens = self.context.current_tokens
        if tokens is not None and tokens.expires_in is not None:
            if tokens.expires_in <= 0:
                self.context.token_expiry_time = time.time() - 1
            else:
                self.context.update_token_expiry(tokens)
        if tokens is not None and self.context.oauth_metadata is None:
            try:
                await self._prefetch_oauth_metadata()
            except Exception as exc:
                self._log_nonfatal("pre-flight metadata discovery", exc)
            else:
                from tools.mcp.oauth_provider import enforce_refresh_token_issuer
                enforce_refresh_token_issuer(self.context)

    async def _prefetch_oauth_metadata(self) -> None:
        from tools.mcp.client import sdk_httpx  # health: allow PLC0415 -- avoid coordinator<->client cycle
        httpx = sdk_httpx()
        if httpx is None:
            return
        from mcp.client.auth.utils import (  # health: allow PLC0415 -- keep mcp SDK lazy on startup
            build_oauth_authorization_server_metadata_discovery_urls,
            build_protected_resource_metadata_discovery_urls,
            create_oauth_metadata_request,
            handle_auth_metadata_response,
            handle_protected_resource_response,
        )
        from tools.mcp.oauth_provider import stamp_default_user_agent  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        server_url = self.context.server_url

        async def _send(client, url: str, label: str):
            try:
                return await client.send(stamp_default_user_agent(create_oauth_metadata_request(url)))
            except httpx.HTTPError as exc:
                logger.debug("MCP OAuth '%s': %s discovery to %s failed: %s", self._hermes_server_name, label, url, exc)
                return None

        async def _first_valid(urls: list[str], label: str, parse_fn):
            tasks = [asyncio.create_task(_send(client, url, label)) for url in urls]
            try:
                for idx, task in enumerate(tasks):
                    resp = await task
                    if resp is None:
                        continue
                    done, value = await parse_fn(resp)
                    if done:
                        for tail in tasks[idx + 1:]:
                            tail.cancel()
                        return value
                return None
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        async def _parse_prm(resp):
            prm = await handle_protected_resource_response(resp)
            return (True, prm) if prm else (False, None)

        async def _parse_asm(resp):
            ok, asm = await handle_auth_metadata_response(resp)
            if not ok:
                return True, None
            return (True, asm) if asm else (False, None)

        async with httpx.AsyncClient(timeout=10.0) as client:
            prm_urls = build_protected_resource_metadata_discovery_urls(None, server_url)
            prm = await _first_valid(prm_urls, "PRM", _parse_prm)
            if prm:
                self.context.protected_resource_metadata = prm
                if prm.authorization_servers:
                    self.context.auth_server_url = str(prm.authorization_servers[0])
            asm_urls = build_oauth_authorization_server_metadata_discovery_urls(
                self.context.auth_server_url, server_url
            )
            asm = await _first_valid(asm_urls, "ASM", _parse_asm)
            if asm:
                self.context.oauth_metadata = asm
                storage = self._hermes_storage()
                if storage is not None:
                    storage.save_oauth_metadata(asm)
                logger.debug(
                    "MCP OAuth '%s': pre-flight ASM discovered token_endpoint=%s",
                    self._hermes_server_name,
                    asm.token_endpoint,
                )

    def _persist_oauth_metadata_if_changed(self) -> None:
        meta = self.context.oauth_metadata
        storage = self._hermes_storage()
        if meta is None or storage is None:
            return
        existing = storage.load_oauth_metadata()
        if existing is None or str(existing.token_endpoint) != str(meta.token_endpoint):
            storage.save_oauth_metadata(meta)

    async def _is_invalid_client_at_token_endpoint(self, response: Any) -> bool:
        token_endpoint = getattr(getattr(self.context, "oauth_metadata", None), "token_endpoint", None)
        req = getattr(response, "request", None)
        if not token_endpoint or req is None:
            return False
        try:
            pa, pb = urlsplit(str(req.url)), urlsplit(str(token_endpoint))
        except ValueError:
            return False
        if (pa.scheme, pa.netloc.lower(), pa.path.rstrip("/")) != (
            pb.scheme,
            pb.netloc.lower(),
            pb.path.rstrip("/"),
        ):
            return False
        return re.search(rb"\binvalid_client\b", (await response.aread()).lower()) is not None

    async def _maybe_flag_poisoned_client(self, response: Any) -> None:
        try:
            if (
                self._hermes_preregistered
                or getattr(response, "status_code", None) not in (400, 401)
                or not await self._is_invalid_client_at_token_endpoint(response)
            ):
                return
            storage = self._hermes_storage()
            cimd_url = getattr(self.context, "client_metadata_url", None)
            if cimd_url and getattr(self.context.client_info, "client_id", None) == cimd_url:
                logger.warning(
                    "MCP OAuth '%s': authorization server rejected our Client ID Metadata Document (%s) "
                    "with invalid_client — falling back to dynamic client registration.",
                    self._hermes_server_name,
                    cimd_url,
                )
                self.context.client_metadata_url = None
                if storage is not None:
                    storage.mark_cimd_rejected()
            if storage is not None:
                storage.poison_client_registration()
            self.context.client_info = None
            self._initialized = False
        except Exception as exc:
            self._log_nonfatal("invalid_client detection", exc)

    async def _maybe_reject_fabricated_registration(self, outgoing: Any) -> None:
        meta = getattr(self.context, "oauth_metadata", None)
        if meta is None or getattr(meta, "registration_endpoint", None) or getattr(outgoing, "method", None) != "POST":
            return
        url = outgoing.url
        expected = type(url)(urljoin(self.context.get_authorization_base_url(self.context.server_url), "/register"))
        if (url.scheme, url.host, url.port, url.path) != (expected.scheme, expected.host, expected.port, expected.path):
            return
        from mcp.client.auth.oauth2 import OAuthRegistrationError
        name = self._hermes_server_name
        raise OAuthRegistrationError(
            f"MCP OAuth '{name}': this provider does not support automatic client registration (its authorization "
            f"server advertises no registration_endpoint), so the SDK's fallback would POST {expected} and fail "
            "(Google's hosted Gmail/Drive MCP servers and similar providers return 404 for it). Create an OAuth "
            "client for this provider and add it under config.yaml mcp_servers.<name>.oauth (client_id, "
            f"client_secret), then run `hermes mcp login {name}`."
        )

    async def async_auth_flow(self, request):  # type: ignore[override]
        try:
            await get_manager().invalidate_if_disk_changed(self._hermes_server_name, hermes_home=self._hermes_home or None)
        except Exception as exc:
            self._log_nonfatal("pre-flow disk-watch", exc)
        # Forward HTTPX's .asend(response) into the SDK generator; async-for drops sent responses.
        inner = super().async_auth_flow(request)
        resource_lock_released = retry_after_concurrent_auth = False
        sent_access_token = None
        try:
            outgoing = await inner.__anext__()
            while True:
                if outgoing is request:
                    tokens = self.context.current_tokens
                    sent_access_token = tokens.access_token if tokens is not None else None
                    self.context.lock.release()
                    resource_lock_released = True
                else:
                    try:
                        await self._maybe_reject_fabricated_registration(outgoing)
                    except Exception:
                        await inner.aclose()
                        raise
                incoming = yield outgoing
                if resource_lock_released:
                    await self.context.lock.acquire()
                    resource_lock_released = False
                tokens = self.context.current_tokens
                if (
                    getattr(incoming, "status_code", None) in (401, 403)
                    and self.context.is_token_valid()
                    and tokens is not None
                    and tokens.access_token != sent_access_token
                ):
                    self._add_auth_header(request)
                    await inner.aclose()
                    retry_after_concurrent_auth = True
                    break
                await self._maybe_flag_poisoned_client(incoming)
                outgoing = await inner.asend(incoming)
        except StopAsyncIteration:
            self._persist_oauth_metadata_if_changed()
        finally:
            if resource_lock_released:
                with anyio.CancelScope(shield=True):
                    await self.context.lock.acquire()
        if retry_after_concurrent_auth:
            yield request
            self._persist_oauth_metadata_if_changed()


_HERMES_PROVIDER_CLS: Optional[type] = HermesMCPOAuthProvider if _SDK_BASES else None


class MCPOAuthManager:
    def __init__(self) -> None:
        self._entries: dict[tuple[str, str], _ProviderEntry] = {}
        self._entries_lock = threading.Lock()
        self._inflight_tasks: set[asyncio.Task] = set()

    def get_or_build_provider(self, server_name: str, server_url: str, oauth_config: Optional[dict]) -> Optional[Any]:
        key = self._key(server_name)
        fp = _config_fingerprint(oauth_config)
        with self._entries_lock:
            entry = self._entries.get(key)
            if entry is not None and (entry.server_url != server_url or entry.config_fingerprint != fp):
                logger.info("MCP OAuth '%s': endpoint/config changed, discarding cache", server_name)
                entry = None
            if entry is None:
                entry = self._entries[key] = _ProviderEntry(
                    server_url=server_url,
                    oauth_config=oauth_config,
                    config_fingerprint=fp,
                )
            if entry.provider is None:
                entry.provider = self._build_provider(server_name, entry, key[0])
            return entry.provider

    @staticmethod
    def _key(server_name: str, hermes_home: str | Path | None = None) -> tuple[str, str]:
        from hermes_constants import get_hermes_home
        home = Path(hermes_home) if hermes_home is not None else get_hermes_home()
        return (str(home.expanduser().resolve(strict=False)), server_name)

    def _build_provider(self, server_name: str, entry: _ProviderEntry, home_key: str) -> Optional[Any]:
        if _HERMES_PROVIDER_CLS is None:
            logger.warning("MCP OAuth '%s': SDK auth module unavailable", server_name)
            return None
        from tools.mcp.auth.flows import get_dashboard_oauth_flow
        from tools.mcp.oauth import _OAUTH_AVAILABLE, OAuthNonInteractiveError, _is_interactive
        from tools.mcp.oauth_provider import build_provider_kwargs, prepare_oauth_config
        if not _OAUTH_AVAILABLE:
            return None
        cfg, storage = prepare_oauth_config(server_name, entry.server_url, entry.oauth_config)
        if get_dashboard_oauth_flow() is None and not _is_interactive() and not storage.has_cached_tokens():
            raise OAuthNonInteractiveError(
                f"MCP OAuth for '{server_name}': non-interactive environment and no cached tokens found. "
                f"Run `hermes mcp login {server_name}` interactively first to complete initial authorization."
            )
        return _HERMES_PROVIDER_CLS(
            server_name=server_name,
            preregistered=bool(cfg.get("client_id")),
            hermes_home=home_key,
            server_url=entry.server_url,
            **build_provider_kwargs(cfg, storage, ssh_proxy_hint=False),
        )

    def remove(self, server_name: str, *, hermes_home: str | Path | None = None) -> _ProviderEntry | None:
        entry = self.evict(server_name, hermes_home=hermes_home)
        from tools.mcp.oauth import remove_oauth_tokens
        remove_oauth_tokens(server_name, hermes_home=hermes_home)
        logger.info("MCP OAuth '%s': evicted from cache and removed from disk", server_name)
        return entry

    def restore_entry(self, server_name: str, entry: _ProviderEntry | None, *, hermes_home: str | Path | None = None) -> None:
        if entry is None:
            return
        with self._entries_lock:
            self._entries.setdefault(self._key(server_name, hermes_home), entry)

    def evict(self, server_name: str, *, hermes_home: str | Path | None = None) -> _ProviderEntry | None:
        with self._entries_lock:
            return self._entries.pop(self._key(server_name, hermes_home), None)

    def close(self, *, loop: Optional[asyncio.AbstractEventLoop] = None, clear_entries: bool = True) -> None:
        with self._entries_lock:
            entries = list(self._entries.values())
            if clear_entries:
                self._entries.clear()
        for task in list(self._inflight_tasks):
            if loop is not None and task.get_loop() is not loop:
                continue
            if not task.done():
                task.cancel()
            self._inflight_tasks.discard(task)
        for entry in entries:
            for key, fut in list(entry.pending_401.items()):
                if loop is not None and fut.get_loop() is not loop:
                    continue
                if not fut.done():
                    fut.set_result(False)
                entry.pending_401.pop(key, None)

    async def invalidate_if_disk_changed(self, server_name: str, *, hermes_home: str | Path | None = None) -> bool:
        from tools.mcp.oauth import _get_token_dir, _safe_filename
        from utils import file_cache_version
        with self._entries_lock:
            entry = self._entries.get(self._key(server_name, hermes_home))
        if entry is None or entry.provider is None:
            return False
        async with entry.lock:
            try:
                version = file_cache_version(
                    _get_token_dir(hermes_home) / f"{_safe_filename(server_name)}.json",
                    always_digest=True,
                )
            except OSError:
                return False
            if version == entry.last_version:
                return False
            mtime_ns, entry.last_version = version[0], version
            old, entry.last_mtime_ns = entry.last_mtime_ns, mtime_ns
            if old == 0 and getattr(getattr(entry.provider, "context", None), "current_tokens", None) is not None:
                return False
            if hasattr(entry.provider, "_initialized"):
                entry.provider._initialized = False
            logger.info("MCP OAuth '%s': tokens file changed (mtime %d -> %d), forcing reload", server_name, old, mtime_ns)
            return True

    async def _recover_401(
        self,
        server_name: str,
        entry: _ProviderEntry,
        key: str,
        pending: asyncio.Future[bool],
        hermes_home: str | None,
    ) -> None:
        try:
            can_refresh = await self.invalidate_if_disk_changed(server_name, hermes_home=hermes_home)
            if not can_refresh:
                try:
                    can_refresh = bool(entry.provider.context.can_refresh_token())
                except Exception:
                    can_refresh = False
        except Exception as exc:
            logger.warning("MCP OAuth '%s': 401 handler failed: %s", server_name, exc)
            can_refresh = False
        finally:
            async with entry.lock:
                entry.pending_401.pop(key, None)
        if not pending.done():
            pending.set_result(can_refresh)

    async def handle_401(
        self,
        server_name: str,
        failed_access_token: Optional[str] = None,
        *,
        hermes_home: str | Path | None = None,
    ) -> bool:
        resolved_key = self._key(server_name, hermes_home)
        with self._entries_lock:
            entry = self._entries.get(resolved_key)
        if entry is None or entry.provider is None:
            return False
        token_key = failed_access_token or "<unknown>"
        owner_home = getattr(entry.provider, "_hermes_home", "") or resolved_key[0]
        async with entry.lock:
            pending = entry.pending_401.get(token_key)
            if pending is None:
                pending = entry.pending_401[token_key] = asyncio.get_running_loop().create_future()
                task = asyncio.create_task(self._recover_401(server_name, entry, token_key, pending, owner_home))
                self._inflight_tasks.add(task)
                task.add_done_callback(self._inflight_tasks.discard)
        try:
            return await pending
        except Exception:
            logger.warning("MCP OAuth '%s': awaiting 401 handler failed", server_name, exc_info=True)
            return False


_MANAGER: Optional[MCPOAuthManager] = None
_MANAGER_LOCK = threading.Lock()


def get_manager() -> MCPOAuthManager:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is None:
            _MANAGER = MCPOAuthManager()
        return _MANAGER


def reset_manager_for_tests() -> None:
    global _MANAGER
    with _MANAGER_LOCK:
        if _MANAGER is not None:
            _MANAGER.close()
        _MANAGER = None
