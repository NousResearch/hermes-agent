from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import errno
import importlib.util as _importlib_util
import json
import logging
import math
import os
import re
import shutil
import stat
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import partialmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse, urlsplit

try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None

from hermes_cli.auth_store_read import read_store_text
from hermes_constants import get_hermes_home, secure_parent_dir
from utils.files import atomic_json_write, atomic_replace, atomic_write_bytes
from utils.urls import base_url_origin

if TYPE_CHECKING:
    from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

logger = logging.getLogger(__name__)

_OAUTH_AVAILABLE = bool(_importlib_util.find_spec("mcp"))
_SDK_CLASS_NAMES = ("OAuthClientProvider", "OAuthClientInformationFull", "OAuthClientMetadata", "OAuthMetadata", "OAuthToken")
_SDK_CLASSES: dict[str, Any] = {}
_REFRESH_FENCE_TIMEOUT_SECONDS = 60.0
_FENCE_CONTENTION_ERRNOS = frozenset({errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, errno.EDEADLK})
_TOKEN_DIR_NAME = "mcp-tokens"
# Marks a client record Hermes wrote from ``oauth.client_id``. A registration response cannot carry it:
# the SDK validates it into its model, which drops unknown keys, and ``set_client_info`` writes that.
_CONFIGURED_CLIENT_MARK = "hermes_configured"
# The authorization server a saved metadata document was fetched for (the PRM-advertised server). Its
# ``issuer`` cannot stand in: path-scoped servers on one host may all name that host as their issuer.
_METADATA_SERVER_KEY = "hermes_server"
# The origin the document was read from, taken from the response URL. ``save_oauth_metadata`` always writes
# it, so a key of this name in the document itself never counts.
_SERVED_FROM_KEY = "hermes_served_from"
# The MCP server URL a token file was granted for, or a metadata file was discovered from. The files are
# keyed by the server's name, which survives a ``url`` edit, so without this a grant made at one URL would
# be sent to the next one, and a sign-in to the next one could run at the first one's authorization server.
_RESOURCE_KEY = "hermes_resource"
_BINDING_LOCK_TIMEOUT_SECONDS = 30.0
_binding_lock_holders: dict[str, threading.local] = {}
_binding_lock_holders_guard = threading.Lock()

class RefreshFenceTimeout(RuntimeError):
    """The refresh fence could not be acquired within its bound.

    Raised so the caller FAILS CLOSED. Submitting a refresh token we are not
    certain we own is the whole defect class this fence exists to close: on a
    provider with single-use refresh tokens it burns the credential and logs
    the user out of a working session. Aborting this one refresh attempt is
    strictly cheaper -- the next request retries, and by then the peer that
    held the fence has published its replacement.
    """

def _refresh_lock_path(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".refresh.lock")


async def acquire_refresh_fence(path: Path, *, timeout: float = _REFRESH_FENCE_TIMEOUT_SECONDS) -> int:
    """Take the fence that owns one refresh generation across read -> POST -> persist.

    Token files are written atomically (``_write_json``), so a reader never
    sees a torn file; the only cross-process hazard is the read-modify-write
    of a single-use refresh token. The damaging interleaving is:

        A: get_tokens() -> R1
        B: get_tokens() -> R1
        A: POST R1              -> 200, receives R2
        B: POST R1              -> 400, credential already burned
        B: clear_tokens()       -> user is logged out of a live session

    No lock scoped to one file read or write can prevent it: the fence must
    be held across the POST. It lives in a ``.refresh.lock`` sibling of the
    token file so the holder can still read/write the tokens normally.

    Entered from the SDK's coroutine-driven auth flow, so the wait is an
    ``asyncio.sleep`` poll on a non-blocking lock: a peer's slow network
    round trip must not freeze every other task on this event loop. No
    in-process lock layer is needed: an advisory lock on a fresh descriptor
    already excludes sibling tasks and threads of the same process.

    Acquisition failure RAISES. Degrading to "proceed unlocked" would
    reintroduce the exact race. Returns the locked descriptor; the caller
    hands it back to ``release_refresh_fence`` from its own exit path (the
    SDK drives the refresh as a generator, so no single ``with`` block can
    span the critical section).
    """
    lock_path = _refresh_lock_path(path)
    try:
        from hermes_constants import mkdir_under_hermes_home

        mkdir_under_hermes_home(lock_path.parent)
        secure_parent_dir(lock_path)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise RefreshFenceTimeout(
            f"refresh fence unavailable ({lock_path.name}): {exc}"
        ) from exc

    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                elif sys.platform == "win32" and msvcrt is not None:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover - no advisory locking primitive
                    raise RefreshFenceTimeout(
                        "refresh fence unsupported: no flock/msvcrt on this platform"
                    )
                return fd
            except OSError as exc:
                if exc.errno not in _FENCE_CONTENTION_ERRNOS:
                    # Not "a peer holds it" but "this filesystem cannot lock"
                    # (e.g. some network mounts). Still fail closed, but say so
                    # now instead of spinning to the deadline and blaming a peer.
                    raise RefreshFenceTimeout(
                        f"refresh fence unavailable on this filesystem: {exc}"
                    ) from exc
                if time.monotonic() >= deadline:
                    raise RefreshFenceTimeout(
                        f"refresh fence held by a peer for {timeout:.0f}s ({lock_path.name})"
                    ) from None
                await asyncio.sleep(0.05)
    except BaseException:
        os.close(fd)
        raise


def release_refresh_fence(fd: int) -> None:
    """Unlock and close a descriptor returned by ``acquire_refresh_fence``. Never raises."""
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_UN)
        elif sys.platform == "win32" and msvcrt is not None:
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            os.close(fd)

def _sdk_class(name: str) -> Any:
    """SDK OAuth class *name*, importing the SDK on first call; None when unavailable (a broken SDK is probed once)."""
    global _OAUTH_AVAILABLE
    if not _SDK_CLASSES:
        try:
            from mcp.client import auth as _client_auth
            from mcp.shared import auth as _shared_auth

            _SDK_CLASSES["OAuthClientProvider"] = _client_auth.OAuthClientProvider
            for _name in _SDK_CLASS_NAMES[1:]:
                _SDK_CLASSES[_name] = getattr(_shared_auth, _name)
        except (ImportError, AttributeError):
            _SDK_CLASSES.update(dict.fromkeys(_SDK_CLASS_NAMES))
            _OAUTH_AVAILABLE = False
            logger.debug("MCP OAuth types not available -- OAuth MCP auth disabled")
    return _SDK_CLASSES.get(name)

# Where the OAuth state of a sign-in in progress lives (``coordinator.staged_sign_in``). A ContextVar, so
# only that sign-in's own connection sees it: live connections in this process keep the profile's files.
_staged_home: contextvars.ContextVar[Path | None] = contextvars.ContextVar("_mcp_oauth_staged_home", default=None)


def oauth_home(hermes_home: str | Path | None = None) -> Path:
    """The home whose ``mcp-tokens/`` holds the OAuth state: *hermes_home* when given, else the staged one
    of the sign-in in progress, else the profile's."""
    return Path(hermes_home if hermes_home is not None else _staged_home.get() or get_hermes_home())


def _get_token_dir(hermes_home: str | Path | None = None) -> Path:
    """``HERMES_HOME/mcp-tokens/`` — per-profile token directory."""
    return oauth_home(hermes_home) / "mcp-tokens"


def _safe_filename(name: str) -> str:
    """Sanitize a server name for use as a filename (no path separators)."""
    return re.sub(r"[^\w\-]", "_", name).strip("_")[:128] or "default"

def _cached_client_info(storage: HermesTokenStorage | None) -> dict | None:
    """The on-disk client registration for *storage*, or None."""
    try:
        info = _read_json(storage._client_info_path()) if storage is not None else None
    except (AttributeError, TypeError, ValueError):
        return None
    return info if isinstance(info, dict) else None


def loopback_callback_port(raw: Any) -> int | None:
    """The port of an ``http://127.0.0.1|localhost:<port>/callback`` URI, the shape Hermes' own listener serves;
    None for any other (a proxy, the dashboard's callback route, no port, malformed)."""
    try:
        parsed = urlparse(str(raw))
        # .port/.hostname are lazy properties that can raise ValueError on access.
        ours = parsed.scheme == "http" and parsed.path == "/callback" and parsed.hostname in {"127.0.0.1", "localhost"}
        return parsed.port if ours else None
    except (TypeError, ValueError):
        return None


def configured_callback_port(cfg: dict) -> int:
    """The loopback port the ``oauth`` block pins, 0 when none: ``redirect_port``, else the port of a loopback
    ``redirect_uri``. The provider redirects to that URI verbatim, so a listener on any other port never
    hears the approval (#99503)."""
    return int(cfg.get("redirect_port") or 0) or loopback_callback_port(cfg.get("redirect_uri")) or 0


def pinned_loopback(cfg: dict) -> bool:
    """True when a card sign-in must keep the configured loopback callback instead of its own receiver: a
    pre-registered client with a pinned port (the vendor matches the URI exactly), or a loopback ``redirect_uri``."""
    return bool(cfg.get("client_id") and cfg.get("redirect_port")) or loopback_callback_port(cfg.get("redirect_uri")) is not None


def _cached_redirect(storage: HermesTokenStorage | None) -> tuple[str | None, int | None]:
    """``(https proxy URI, loopback callback port)`` from the cached client registration (None when
    absent): a DCR ``client_id`` is bound to its registered redirect URI, so a new random port under
    it gets ``redirect_uri does not match any registered URIs``."""
    uri = port = None
    info = _cached_client_info(storage)
    uris = info.get("redirect_uris") if isinstance(info, dict) else None
    for raw in uris if isinstance(uris, (list, tuple)) else ():
        try:
            parsed = urlparse(str(raw))
            _ = parsed.hostname, parsed.port  # a malformed entry raises here and is skipped, not fatal
        except (TypeError, ValueError):
            continue
        if uri is None and parsed.scheme == "https" and parsed.netloc:
            uri = str(raw)
        port = port if port is not None else loopback_callback_port(raw)
    return uri, port

def _read_json(path: Path) -> dict | None:
    """Read a JSON file: None when it is absent or corrupt. A file that exists but cannot be read
    (EACCES, EIO, EMFILE) RAISES: reporting it as absent makes the SDK register a new client over
    the stored one and ask for a fresh sign-in, although the saved grant is fine."""
    try:
        return json.loads(read_store_text(path))  # rides out a Windows reader colliding with an atomic save
    except FileNotFoundError:
        return None
    except ValueError as exc:  # unparseable JSON or non-UTF-8 bytes
        logger.warning("Failed to read %s: %s", path, exc)
        return None


def _write_json(path: Path, data: dict) -> None:
    """OAuth tokens/client info at 0600 from creation, parent tightened to 0700 (``secure_parent_dir``
    refuses ``/``, top-level dirs and the install tree — #25821, #93050)."""
    from hermes_constants import mkdir_under_hermes_home

    mkdir_under_hermes_home(path.parent)
    secure_parent_dir(path)
    atomic_json_write(path, data, mode=0o600, default=str)


def _remaining_seconds(absolute_expiry: Any) -> int:
    """Whole seconds until the epoch timestamp *absolute_expiry*, 0 when past or not a finite number."""
    if isinstance(absolute_expiry, bool) or not isinstance(absolute_expiry, (int, float)):
        return 0
    try:
        remaining = float(absolute_expiry) - time.time()
    except OverflowError:
        return 0
    return int(remaining) if math.isfinite(remaining) and remaining > 0 else 0


def _resource_key(url: Any) -> str | None:
    """Normalize HTTP origins and path-ending slashes, not path case or query values."""
    if not isinstance(url, str) or not (raw := url.strip()):
        return None
    try:
        parsed = urlsplit(raw)
        host, port = parsed.hostname, parsed.port
    except ValueError:
        return raw  # A malformed record is not an unbound legacy grant.
    if not host or parsed.scheme not in {"http", "https"}:
        return raw
    # urlsplit lowercases the scheme and hostname. Keep user info and IPv6 brackets.
    userinfo, at, authority = parsed.netloc.rpartition("@")
    if authority.startswith("["):
        host = f"[{host}]"
    if port is not None and port != {"http": 80, "https": 443}[parsed.scheme]:
        host = f"{host}:{port}"
    return parsed._replace(netloc=userinfo + at + host, path=parsed.path.rstrip("/")).geturl()


def served_by_advertised_server(auth_server_url: str | None, response_url: str) -> bool:
    """Whether *response_url* is on the advertised server's origin, or is its https upgrade: http to https
    on the same host, both on their default ports. The MCP SDK follows discovery redirects by the same rule
    (``mcp.shared._httpx_utils._within_origin``, private there)."""
    advertised, served = base_url_origin(str(auth_server_url or "")), base_url_origin(response_url)
    scheme, host, port = advertised
    return bool(host) and (served == advertised
                           or ((scheme, port) == ("http", 80) and served == ("https", host, 443)))


def _saved_metadata_usable(metadata: Any, known: bool, server: str | None, served_from: str | None) -> bool:
    """Whether a saved document may be used without fetching it again. An issuer that is exactly the
    advertised server needs nothing more. In any other spelling (root slash, origin of a path-scoped server,
    Entra template) the document counts when that server served it, as for a live one. A document without
    that record counts while every endpoint is the server's own, so nothing can be sent elsewhere.

    Without an advertised server (no protected-resource metadata, or saved before the server was recorded)
    the issuer stands in for it, as in device login (``flows._named_issuer_metadata``): the endpoints are
    its own, or it served the document."""
    issuer = str(metadata.issuer)
    if known and issuer == server:
        return True
    if server and urlsplit(server).path.strip("/") and issuer.rstrip("/") == server.rstrip("/"):
        return True  # a slash after a path: only device login accepts it, from the server's own URLs
    endpoints = (getattr(metadata, f"{name}_endpoint", None)
                 for name in ("authorization", "token", "registration", "device_authorization"))
    if server and served_from:
        return served_by_advertised_server(server, served_from)
    return (all(served_by_advertised_server(server or issuer, str(url)) for url in endpoints if url)
            or served_by_advertised_server(issuer, served_from or ""))


def _model_json(model: Any) -> dict:
    """The on-disk JSON shape of an SDK pydantic model."""
    return model.model_dump(mode="json", exclude_none=True)


class HermesTokenStorage:
    """Persist OAuth state as ``HERMES_HOME/mcp-tokens/<server_name>`` + ``.json`` (tokens),
    ``.client.json`` (client info), ``.meta.json`` (server metadata), ``.cimd-off`` (CIMD refused),
    ``.client-binding.json`` (the authorization server a configured ``oauth.client_id`` is bound to).
    With *server_url*, tokens and metadata are stamped with it, and those of another URL read as absent."""

    def __init__(self, server_name: str, *, hermes_home: str | Path | None = None, server_url: str | None = None):
        self._server_name = _safe_filename(server_name)
        self._hermes_home = Path(hermes_home) if hermes_home is not None else None
        self._resource = _resource_key(server_url)
        self._loaded_resource: str | None = None
        self.loaded_issuer: str | None = None
        # Whether the client record ``get_client_info`` last returned is the configured client
        # (``write_configured_client_info``), read in the same load: never a registration of its own.
        self.loaded_client_configured = False
        # What ``load_oauth_metadata`` last read recorded for its document (``save_oauth_metadata``):
        # (recorded at all, the PRM-advertised server or None without PRM). A cache from before the
        # record existed reads (False, None): which server it belongs to is unknown.
        self.loaded_metadata_server: tuple[bool, str | None] = (False, None)
        self.loaded_metadata_served_from: str | None = None
        # The saved document ``load_oauth_metadata`` last declined to use (``_saved_metadata_usable``), and
        # the advertised server recorded with it.
        self.declined_metadata: tuple[OAuthMetadata, str | None] | None = None
        self._bound_issuer: str | None = None

    def _path(self, suffix: str) -> Path:
        return _get_token_dir(self._hermes_home) / f"{self._server_name}{suffix}"

    _tokens_path = partialmethod(_path, ".json")
    _client_info_path = partialmethod(_path, ".client.json")
    _meta_path = partialmethod(_path, ".meta.json")
    _cimd_rejected_path = partialmethod(_path, ".cimd-off")
    _client_binding_path = partialmethod(_path, ".client-binding.json")
    _client_binding_lock_path = partialmethod(_path, ".client-binding.lock")

    @contextmanager
    def _binding_lock(self):
        """Serialize token adoption, saves and removal with client binding updates. Re-read the binding
        so a provider build recording evidence never replaces a binding another process's sign-in just
        completed, and two first sign-ins cannot both bind."""
        from hermes_cli.auth import _file_lock  # health: allow PLC0415 -- hermes_cli.auth is heavy; only binding writes need it

        lock_path = self._client_binding_lock_path()
        with _binding_lock_holders_guard:
            holder = _binding_lock_holders.setdefault(str(lock_path), threading.local())
        with _file_lock(lock_path, holder, _BINDING_LOCK_TIMEOUT_SECONDS,
                        f"Timed out waiting for the MCP OAuth client binding lock ({lock_path})"):
            yield

    @contextmanager
    def holding(self, tokens: Any) -> Iterator[bool]:
        """Under the lock that every save, removal and adoption of tokens takes: whether the token file still has
        the pair *tokens*. When another sign-in, refresh or removal replaced it, nothing decided for *tokens*
        applies to these files."""
        with self._binding_lock():
            data = _read_json(self._tokens_path())
            stored = (data.get("access_token"), data.get("refresh_token") or None) if isinstance(data, dict) else None
            yield stored == (tokens.access_token, tokens.refresh_token or None)

    def _state_paths(self) -> tuple[Path, Path, Path]:
        return self._tokens_path(), self._client_info_path(), self._meta_path()

    @staticmethod
    def _load_model(path: Path, sdk_name: str, label: str, fixup=None):
        """Read *path* into SDK model *sdk_name*; None if absent, no SDK, or corrupt.
        ``fixup(data)`` may rewrite the raw dict before validation."""
        data = _read_json(path)
        if data is not None and not isinstance(data, dict):
            logger.warning("Corrupt %s at %s -- ignoring: expected a JSON object, got %s",
                           label, path, type(data).__name__)
            return None
        cls = _sdk_class(sdk_name) if data is not None else None
        if (cls is not None and sdk_name == "OAuthMetadata" and isinstance(data, dict)
                and (data.get("device_authorization_endpoint") or not data.get("authorization_endpoint"))):
            from tools.mcp.auth.flows import _device_oauth_metadata_cls  # health: allow PLC0415 -- avoid flows<->storage cycle
            cls = _device_oauth_metadata_cls()
        if cls is None:
            return None
        if fixup is not None:
            fixup(data)
        try:
            return cls.model_validate(data)
        except (ValueError, TypeError, KeyError) as exc:
            # A pydantic ValidationError's str() echoes the raw input (the token material); log
            # only which fields failed.
            detail: Any = exc
            errors_fn = getattr(exc, "errors", None)
            if callable(errors_fn):
                detail = "validation failed for " + ", ".join(
                    ".".join(map(str, e.get("loc", ()))) for e in errors_fn(include_input=False))
            logger.warning("Corrupt %s at %s -- ignoring: %s", label, path, detail)
            return None

    def _rebase_expires_in(self, data: dict) -> None:
        """Rewrite ``expires_in`` to seconds remaining from the stored absolute ``expires_at`` (not an
        SDK field, so stripped): a relative value reloaded after restart would make ``is_token_valid()``
        True for tokens that expired while down. Legacy files without it use the file mtime, clamped
        to zero (self-heals on the next ``set_tokens``)."""
        absolute_expiry = data.pop("expires_at", None)
        if absolute_expiry is not None:
            data["expires_in"] = _remaining_seconds(absolute_expiry)
        elif data.get("expires_in") is not None:
            with contextlib.suppress(OSError, TypeError, ValueError, OverflowError):
                data["expires_in"] = _remaining_seconds(self._tokens_path().stat().st_mtime + int(data["expires_in"]))

    def _fixup_loaded_tokens(self, data: dict) -> None:
        # ``hermes_issuer`` is Hermes bookkeeping, not an SDK OAuthToken field: pop before validation.
        self.loaded_issuer = data.pop("hermes_issuer", None)
        self._loaded_resource = _resource_key(data.pop(_RESOURCE_KEY, None))
        self._rebase_expires_in(data)

    def _read_tokens(self) -> OAuthToken | None:
        self.loaded_issuer = self._loaded_resource = None
        return self._load_model(self._tokens_path(), "OAuthToken", "tokens", self._fixup_loaded_tokens)

    async def get_tokens(self) -> OAuthToken | None:
        tokens = self._read_tokens()
        if tokens is None or self._resource is None:
            return tokens
        if self._loaded_resource is None:
            # A peer may have replaced or adopted the legacy file since the first read.
            try:
                with self._binding_lock():
                    tokens = self._read_tokens()
                    if tokens is not None and self._loaded_resource is None:
                        self._stamp_resource()
            except OSError:
                tokens = self._read_tokens()
        if self._loaded_resource not in (None, self._resource):
            logger.warning("MCP OAuth '%s': stored tokens were granted for a different server URL; not using them",
                           self._server_name)
            self.loaded_issuer = None
            return None
        return tokens

    def _stamp_resource(self) -> None:
        try:
            path = self._tokens_path()
            data = _read_json(path)
            if isinstance(data, dict) and not data.get(_RESOURCE_KEY):
                if data.get("expires_at") is None and data.get("expires_in") is not None:
                    # This write moves the mtime an ``expires_in`` without ``expires_at`` is dated from.
                    with contextlib.suppress(TypeError, ValueError, OverflowError):
                        data["expires_at"] = path.stat().st_mtime + int(data["expires_in"])
                _write_json(path, {**data, _RESOURCE_KEY: self._resource})
        except OSError as exc:
            logger.debug("Could not stamp the server URL on tokens for %s: %s", self._server_name, exc)

    async def set_tokens(self, tokens: OAuthToken) -> None:
        record = _model_json(tokens)
        if record.get("expires_in") is not None:
            with contextlib.suppress(TypeError, ValueError, OverflowError):
                record["expires_at"] = time.time() + int(record["expires_in"])
        if self._bound_issuer:
            record["hermes_issuer"] = self._bound_issuer
            self.loaded_issuer = self._bound_issuer
        if self._resource:
            record[_RESOURCE_KEY] = self._resource
        with self._binding_lock():
            _write_json(self._tokens_path(), record)
        logger.debug("OAuth tokens saved for %s", self._server_name)

    def bind_issuer(self, issuer: str | None) -> None:
        """Set the authorization-server issuer stamped on future token writes."""
        self._bound_issuer = str(issuer) if issuer else None

    def stamp_issuer(self, issuer: str, tokens: Any, *, renamed_from: str | None = None) -> None:
        """Backfill ``hermes_issuer`` onto a pre-binding token file: adopt the currently discovered
        issuer once instead of forcing a re-login, so the *next* read is protected. A stamp that is
        *renamed_from*, a server whose own document spells its issuer as *issuer*, is replaced too. A file that
        already says it is left alone: a write makes every process read the sign-in again. Only while the file
        has the pair *tokens*: ``loaded_issuer`` speaks for the grant the caller holds."""
        try:
            with self.holding(tokens) as held:
                data = _read_json(self._tokens_path()) if held else None
                stamped, wanted = str((data or {}).get("hermes_issuer") or "").rstrip("/"), str(issuer).rstrip("/")
                if data is None or (stamped and stamped not in (wanted, (renamed_from or "").rstrip("/"))):
                    return
                if stamped != wanted:
                    data["hermes_issuer"] = str(issuer)
                    _write_json(self._tokens_path(), data)
        except OSError as exc:
            logger.debug("Could not stamp issuer on tokens for %s: %s", self._server_name, exc)
            return
        self.loaded_issuer = str(issuer)

    def strip_refresh_token(self, tokens: Any) -> None:
        """Drop the refresh token (and its issuer record) from disk, keeping the access token: the
        unexpired access token may still be used, but a refresh token must never go to a different
        issuer than the one that granted it. Only while the file has the pair *tokens*."""
        try:
            with self.holding(tokens) as held:
                data = _read_json(self._tokens_path()) if held else None
                if data is None or not data.get("refresh_token"):
                    return
                data.pop("refresh_token", None)
                data.pop("hermes_issuer", None)
                self.loaded_issuer = None
                _write_json(self._tokens_path(), data)
        except OSError as exc:
            logger.warning("Could not strip refresh token for %s: %s", self._server_name, exc)
            return
        logger.info("Removed issuer-mismatched refresh token for %s (re-authorization will be required "
                    "when the access token expires)", self._server_name)

    @staticmethod
    def _coerce_secret_auth_method(data: dict) -> bool:
        """Set ``client_secret_post`` when a secret is present but no method is: some DCR providers
        (Supabase) omit ``token_endpoint_auth_method``, the SDK defaults it to ``none`` and the
        exchange fails without the secret."""
        if data.get("client_secret") and data.get("token_endpoint_auth_method") in (None, "none", ""):
            data["token_endpoint_auth_method"] = "client_secret_post"
            return True
        return False

    async def get_client_info(self) -> OAuthClientInformationFull | None:
        coerced: list[bool] = []
        configured: list[bool] = []

        def fixup(data: dict) -> None:
            configured.append(data.pop(_CONFIGURED_CLIENT_MARK, None) is True)
            coerced.append(self._coerce_secret_auth_method(data))
        info = self._load_model(self._client_info_path(), "OAuthClientInformationFull", "client info", fixup)
        self.loaded_client_configured = info is not None and configured[0]
        if info is not None and coerced[0]:
            if self.loaded_client_configured:
                self.write_configured_client_info(info)
            else:
                _write_json(self._client_info_path(), _model_json(info))
        return info

    def write_configured_client_info(self, client_info: OAuthClientInformationFull) -> None:
        """Store the client record built from ``oauth.client_id``, marked as such: only that record may
        bind the configured client to a server (``coordinator.bind_configured_client``)."""
        _write_json(self._client_info_path(), {**_model_json(client_info), _CONFIGURED_CLIENT_MARK: True})

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        data = _model_json(client_info)
        self._coerce_secret_auth_method(data)
        _write_json(self._client_info_path(), data)
        logger.debug("OAuth client info saved for %s", self._server_name)

    def save_oauth_metadata(self, metadata: OAuthMetadata, *, server: str | None, known: bool = True,
                            served_from: str | None = None) -> None:
        """Persist server metadata so a restarted process can refresh without re-discovery;
        otherwise the SDK guesses ``{server_url}/token`` (404) and forces re-auth. *server* is the
        PRM-advertised server the document was fetched for (None without PRM); ``known=False`` keeps a
        document whose server is unknown unrecorded. *served_from* is the URL the document was read from;
        its origin is recorded, so a restart can judge the document as the live flow did."""
        label = {_METADATA_SERVER_KEY: str(server) if server else None} if known else {}
        if self._resource:
            label[_RESOURCE_KEY] = self._resource
        parts = urlsplit(served_from or "")
        label[_SERVED_FROM_KEY] = f"{parts.scheme}://{parts.netloc.rpartition('@')[2]}" if served_from else None
        _write_json(self._meta_path(), {**_model_json(metadata), **label})
        logger.debug("OAuth metadata saved for %s", self._server_name)

    def _metadata_resource(self, data: dict) -> str | None:
        """The server URL the metadata file *data* belongs to. One saved before the record existed belongs
        to the sign-in beside it, so the token file's record speaks for it; None when neither has one."""
        if recorded := _resource_key(data.get(_RESOURCE_KEY)):
            return recorded
        tokens = _read_json(self._tokens_path())
        return _resource_key(tokens.get(_RESOURCE_KEY)) if isinstance(tokens, dict) else None

    def load_oauth_metadata(self) -> OAuthMetadata | None:
        """Cached discovery, or None (also when it was discovered from another server URL, or when nothing
        shows that the server it was fetched for served it: ``declined_metadata`` then holds it). Unlike the
        token and client files, an unreadable cache reads as absent: it is replaceable by re-discovery, so it
        must not block a valid stored grant."""
        labels: list[tuple[bool, str | None]] = []
        served_from: list[str | None] = []
        self.declined_metadata = self.loaded_metadata_served_from = None
        resources: list[str | None] = []

        def fixup(data: dict) -> None:
            resources.append(self._metadata_resource(data) if self._resource else None)
            data.pop(_RESOURCE_KEY, None)
            known, server = _METADATA_SERVER_KEY in data, data.pop(_METADATA_SERVER_KEY, None)
            labels.append((known, server if isinstance(server, str) and server else None))
            origin = data.pop(_SERVED_FROM_KEY, None)
            served_from.append(origin if isinstance(origin, str) and origin else None)
        try:
            meta = self._load_model(self._meta_path(), "OAuthMetadata", "OAuth metadata", fixup)
            if resources and resources[0] not in (None, self._resource):
                logger.info("MCP OAuth '%s': stored metadata belongs to a different server URL; not using it",
                            self._server_name)
                meta = None
            if meta is not None and not _saved_metadata_usable(meta, *labels[0], served_from[0]):
                logger.info("MCP OAuth '%s': stored metadata does not show that its server served it; "
                            "discovering it again before the next refresh", self._server_name)
                self.declined_metadata, meta = (meta, labels[0][1]), None
            self.loaded_metadata_server = labels[0] if meta is not None and labels else (False, None)
            self.loaded_metadata_served_from = served_from[0] if meta is not None and served_from else None
            return meta
        except OSError as exc:
            logger.warning("Unreadable OAuth metadata cache for %s (re-discovering): %s", self._server_name, exc)
            return None

    def sign_in_servers(self) -> list[str]:
        """The names of the server that the sign-in with the declined document belongs to: the document's, unless
        the token file names another one."""
        if self.declined_metadata is None:
            return []
        declined, server = self.declined_metadata
        names, recorded = [url for url in (server, str(declined.issuer)) if url], self.loaded_issuer
        return names if not recorded or recorded.rstrip("/") in {url.rstrip("/") for url in names} else [recorded]

    def declined_login_flow(self) -> str:
        """The option for ``hermes mcp login`` that can replace the declined document: only device login saves a
        device endpoint, and the browser flow may not accept such a server."""
        declined = self.declined_metadata
        return " --flow device" if declined and getattr(declined[0], "device_authorization_endpoint", None) else ""

    def mark_cimd_rejected(self) -> None:
        """Durably record that this server refused our CIMD document so a restart does not re-present
        the refused client_id. Cleared by ``remove()`` so a fixed document gets a retry."""
        path = self._cimd_rejected_path()
        try:
            from hermes_constants import mkdir_under_hermes_home

            mkdir_under_hermes_home(path.parent)
            path.touch()
        except OSError as exc:
            logger.debug("Could not record CIMD rejection at %s: %s", path, exc)

    def configured_client_issuer(self, client_id: str) -> str | None:
        """The authorization server a configured ``oauth.client_id`` first signed in with, or None.
        Kept by ``remove()``: a re-login must not hand the configured secret to a server it moved to."""
        return self._configured_client_field(client_id, "issuer")

    def configured_client_evidence(self, client_id: str) -> str | None:
        """For an unbound configured client signed in before bindings existed: the issuer its tokens
        recorded, kept by ``remove()`` until the next discovery settles the binding from it."""
        return None if self.configured_client_issuer(client_id) else self._configured_client_field(client_id, "evidence")

    def _configured_client_field(self, client_id: str, key: str) -> str | None:
        data = _read_json(self._client_binding_path())
        value = data.get(key) if isinstance(data, dict) and data.get("client_id") == client_id else None
        return value if isinstance(value, str) and value else None

    def bind_configured_client(self, client_id: str, issuer: str) -> None:
        """Record *issuer* for the configured client unless one is already recorded for it."""
        with self._binding_lock():
            if self.configured_client_issuer(client_id) is None:
                _write_json(self._client_binding_path(), {"client_id": client_id, "issuer": issuer})

    def record_configured_client_evidence(self) -> None:
        """A client signed in by a Hermes from before bindings existed has no binding, but its sign-in left a
        record of the server: its tokens' ``hermes_issuer``, else the metadata saved with them (a device
        sign-in from back then stamped no ``hermes_issuer``). That holds whether or not the client record
        still carries the ``issuer`` a device login stamped on it. Keep that as evidence
        (``configured_client_evidence``) before a wipe or a rewrite loses it. Never touches an existing
        binding file: the check and the write happen under the binding lock."""
        if self._client_binding_path().exists() or not self._tokens_path().exists():
            return  # re-checked under the lock; nothing to record without a sign-in
        with self._binding_lock():
            self._record_configured_client_evidence_locked()

    def _record_configured_client_evidence_locked(self) -> None:
        if self._client_binding_path().exists():
            return
        client, tokens = _read_json(self._client_info_path()), _read_json(self._tokens_path())
        if not (isinstance(client, dict) and isinstance(tokens, dict)):
            return
        client_id = client.get("client_id")
        if not (isinstance(client_id, str) and client_id):
            return
        recorded = tokens.get("hermes_issuer")
        if not recorded:
            # Whatever URL it was discovered from: this says where the client signed in, and a client left
            # without that evidence after a ``url`` edit would hand its secret to the new URL's server.
            any_url = copy.copy(self)
            any_url._resource = None
            # An unreadable cache reads as absent. Only the issuer is taken, never an endpoint, so a document
            # that must be discovered again still says it.
            meta = any_url.load_oauth_metadata() or (any_url.declined_metadata or (None,))[0]
            recorded = str(meta.issuer) if meta is not None else None
        if isinstance(recorded, str) and recorded:
            _write_json(self._client_binding_path(), {"client_id": client_id, "evidence": recorded})

    def forget_configured_client(self) -> None:
        """Drop the configured-client binding (the server entry itself was removed)."""
        if not self._client_binding_path().exists():
            return  # a server that never bound a configured client: touch nothing
        with self._binding_lock():
            self._client_binding_path().unlink(missing_ok=True)

    def cimd_rejected(self) -> bool:
        """True when this server has refused our metadata document before."""
        return self._cimd_rejected_path().exists()

    def seed_sign_in(self, staged: HermesTokenStorage) -> None:
        """Give a new sign-in what it needs from this state: the configured-client binding, and the
        discovered metadata, without which it cannot announce the ``authorization_endpoint`` when the
        authorization server's document cannot be re-fetched (#115329). Tokens, the client registration
        and the CIMD refusal stay behind: a stale registration is a common reason to sign in again."""
        try:
            self.record_configured_client_evidence()
            metadata = _read_json(self._meta_path())
            if isinstance(metadata, dict) and (resource := self._metadata_resource(metadata)):
                metadata[_RESOURCE_KEY] = resource  # no token file is seeded that could speak for it
        except OSError as exc:  # signing in again is how a user replaces unreadable files
            logger.warning("New MCP OAuth sign-in for %s: stored state is unreadable: %s", self._server_name, exc)
            metadata = None
        for target, data in ((staged._meta_path(), metadata),
                             (staged._client_binding_path(), _read_json(self._client_binding_path()))):
            if data is not None:
                _write_json(target, data)

    def adopt_sign_in(self, staged: HermesTokenStorage) -> None:
        """Replace this state with the finished sign-in in *staged*. The caller holds the refresh fence,
        so a refresh of the old grant cannot land on top. The token file goes last: its change is what
        makes a running process reload, and by then the client it belongs to is in place."""
        binding = _read_json(staged._client_binding_path())
        moves = [(staged._client_info_path(), self._client_info_path()), (staged._meta_path(), self._meta_path()),
                 (staged._cimd_rejected_path(), self._cimd_rejected_path()),
                 (staged._tokens_path(), self._tokens_path())]

        def move(pairs: list[tuple[Path, Path]]) -> None:
            for source, target in pairs:
                if source.exists():
                    atomic_replace(source, target)
                else:
                    target.unlink(missing_ok=True)

        with self._binding_lock():
            # A step that fails (a file held open, a full disk) puts back what the earlier ones replaced.
            previous = [(staged._tokens_path().with_name(f"{path.name}.previous"), path)
                        for path in (self._client_binding_path(), *(target for _, target in moves))]
            for copy, path in previous:
                if path.exists():
                    shutil.copy2(path, copy)
            try:
                if isinstance(binding, dict) and binding.get("issuer"):
                    self.bind_configured_client(binding["client_id"], binding["issuer"])
                move(moves)
            except OSError:
                move(previous)
                raise

    def remove(self) -> None:
        """Delete all stored OAuth state for this server."""
        # The ``.refresh.lock`` sidecar is deliberately kept: flock is inode-bound, so unlinking it
        # while a peer holds the fence would let the next acquirer lock a fresh inode (two holders).
        path = self._tokens_path()
        try:
            path.lstat()
        except FileNotFoundError:
            pass
        else:
            with self._binding_lock():
                self.record_configured_client_evidence()
                path.unlink(missing_ok=True)
        for p in (self._client_info_path(), self._cimd_rejected_path(), self._meta_path()):
            p.unlink(missing_ok=True)

    def snapshot(self) -> dict[str, bytes]:
        """filename -> bytes of the existing state files; ``restore()`` it to undo a ``remove()`` after
        a failed re-auth so a valid token survives."""
        snap: dict[str, bytes] = {}
        for p in self._state_paths():
            with contextlib.suppress(OSError):
                snap[p.name] = p.read_bytes()
        return snap

    def restore(self, snapshot: dict[str, bytes], *, only_if_absent: bool = False) -> None:
        """Revert to a snapshot without overwriting a concurrent successful write."""
        if only_if_absent and any(path.exists() for path in self._state_paths()):
            logger.info("Skipping OAuth rollback for %s because newer state exists", self._server_name)
            return
        self.remove()
        if not snapshot:
            return
        token_dir = _get_token_dir(self._hermes_home)
        from hermes_constants import mkdir_under_hermes_home

        mkdir_under_hermes_home(token_dir)
        for fname, data in snapshot.items():
            try:
                fd = os.open(str(token_dir / fname), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(data)
            except OSError as exc:
                logger.warning("Failed to restore OAuth state %s: %s", fname, exc)

    def poison_client_registration(self) -> bool:
        """Discard a dead DCR client (``invalid_client`` at the token endpoint) plus stale ``meta.json``
        so the SDK re-registers next flow; tokens are kept (a valid refresh token survives if
        re-registration never completes). Keeps one ``.bak``. True if a client file was removed."""
        client_path = self._client_info_path()
        if not client_path.exists():
            return False
        backup = client_path.with_name(client_path.name + ".bak")
        try:
            atomic_write_bytes(backup, client_path.read_bytes(), mode=0o600)
        except OSError as exc:
            logger.warning("Could not back up client info at %s: %s", client_path, exc)
        client_path.unlink(missing_ok=True)
        self._meta_path().unlink(missing_ok=True)
        logger.warning(
            "MCP OAuth '%s': cached client registration rejected as invalid_client; "
            "removed client.json + meta.json (backup at %s) to force re-registration",
            self._server_name, backup.name)
        return True

    def has_cached_tokens(self) -> bool:
        """True if we have tokens on disk (may be expired). A token file that exists but cannot be
        inspected (EACCES on its directory, EIO) RAISES, like :func:`_read_json`: ``Path.exists()``
        reports any ``stat()`` failure as absent on Python 3.14+, which parked a signed-in server with
        "no cached tokens found" and told the user to sign in again."""
        try:
            self._tokens_path().stat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        if self._resource is None:
            return True
        data = _read_json(self._tokens_path())
        stored = _resource_key(data.get(_RESOURCE_KEY)) if isinstance(data, dict) else None
        return stored in (None, self._resource)

    def credential_stamp(self) -> tuple:
        """``stat()`` of the token and client files: what any re-authorization rewrites. No bytes read."""
        stamp = []
        for path in (self._tokens_path(), self._client_info_path()):
            try:
                st = path.stat()
            except OSError:
                stamp.append(None)
            else:
                stamp.append((st.st_mtime_ns, st.st_size, st.st_ino))
        return tuple(stamp)

def remove_oauth_tokens(server_name: str, *, hermes_home: str | Path | None = None) -> None:
    """Delete stored OAuth tokens and client info for a server."""
    HermesTokenStorage(server_name, hermes_home=hermes_home).remove()
    logger.info("OAuth tokens removed for '%s'", server_name)
