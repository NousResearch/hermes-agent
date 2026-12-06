from __future__ import annotations

import asyncio
import contextlib
import contextvars
import errno
import hashlib
import importlib.util as _importlib_util
import json
import logging
import math
import os
import re
import secrets
import stat
import sys
import time
from dataclasses import dataclass
from functools import partialmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

try:
    import fcntl
except ImportError:
    fcntl = None
try:
    import msvcrt
except ImportError:
    msvcrt = None

import hermes_yaml as yaml
from hermes_cli import config_backend
from hermes_constants import mkdir_under_hermes_home, named_profile_home, secure_parent_dir
from utils.files import atomic_json_write, atomic_write_bytes

if TYPE_CHECKING:
    from mcp.shared.auth import OAuthClientInformationFull, OAuthMetadata, OAuthToken

logger = logging.getLogger(__name__)

_OAUTH_AVAILABLE = bool(_importlib_util.find_spec("mcp"))
_SDK_CLASS_NAMES = ("OAuthClientProvider", "OAuthClientInformationFull", "OAuthClientMetadata", "OAuthMetadata", "OAuthToken")
_SDK_CLASSES: dict[str, Any] = {}
_REFRESH_FENCE_TIMEOUT_SECONDS = 60.0
_FENCE_CONTENTION_ERRNOS = frozenset({errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, errno.EDEADLK})
_TOKEN_DIR_NAME = "mcp-tokens"

_STAGED_POOL = contextvars.ContextVar("_STAGED_POOL", default=None)


def staged_token_directory(pool_path: str) -> Path | None:
    """Redirect physical IO for this attempt only; authority still names the canonical pool."""
    staged = _STAGED_POOL.get()
    return staged[1] if staged is not None and staged[0] == pool_path else None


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


@contextlib.contextmanager
def hold_refresh_fence(path: Path, *, timeout: float = _REFRESH_FENCE_TIMEOUT_SECONDS):
    """Blocking twin of :func:`acquire_refresh_fence` for synchronous writers that must not
    interleave with a refresh generation: an owner revoking a shared pool takes it so no participant
    can persist a rotated token after the deletion (resurrecting the revoked grant). Waits for an
    in-flight refresh to publish, then holds the fence for the ``with`` body. Fails closed like the
    async form: ``RefreshFenceTimeout`` if the fence cannot be taken."""
    lock_path = _refresh_lock_path(path)

    try:
        mkdir_under_hermes_home(lock_path.parent)
        secure_parent_dir(lock_path)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise RefreshFenceTimeout(f"refresh fence unavailable ({lock_path.name}): {exc}") from exc
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                elif msvcrt is not None:
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover - no advisory locking primitive
                    raise RefreshFenceTimeout("refresh fence unsupported: no flock/msvcrt on this platform")
                break
            except OSError as exc:
                if exc.errno not in _FENCE_CONTENTION_ERRNOS:
                    raise RefreshFenceTimeout(f"refresh fence unavailable on this filesystem: {exc}") from exc
                if time.monotonic() >= deadline:
                    raise RefreshFenceTimeout(
                        f"refresh fence held by a peer for {timeout:.0f}s ({lock_path.name})") from None
                time.sleep(0.05)
    except BaseException:
        os.close(fd)
        raise
    try:
        yield
    finally:
        release_refresh_fence(fd)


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

class OAuthStorageDetachedError(RuntimeError):
    """Raised when a provider evicted from its token pool (server removed, re-identified, or moved
    off a shared pool) is asked to authenticate a request: it must not read or re-authorize the
    pool it left. The session reconnects and builds a fresh provider."""


_CONFIG_UNREADABLE = object()


def _read_config_as_written(home: Path) -> Any:
    """Read the as-written user layer afresh for credential authority, without overlays.

    Do not use the metadata-cached readonly reader: same-size/restored-mtime edits can
    leave that signature unchanged on Windows. The backend owns config access, including
    non-file stores; its uncached reader returns the raw document without interpolation.
    """


    try:
        data = config_backend.read_config_doc(home / "config.yaml")
    except FileNotFoundError:
        return None
    except (OSError, TypeError, ValueError, yaml.YAMLError):
        return _CONFIG_UNREADABLE
    return data if isinstance(data, dict) else {}


def _load_mcp_server_config(home: Path, server_name: str) -> dict[str, Any] | None:
    """One as-written ``mcp_servers`` entry from *home*'s ``config.yaml``; None when absent or
    unreadable (callers that must tell those apart use :func:`_read_config_as_written`)."""
    data = _read_config_as_written(home)
    servers = data.get("mcp_servers") if isinstance(data, dict) else None
    entry = servers.get(server_name) if isinstance(servers, dict) else None
    return dict(entry) if isinstance(entry, dict) else None


def _contains_config_reference(value: Any) -> bool:
    """True when any string under *value* carries a ``${...}`` reference (resolved per profile scope,
    so two profiles can read the same text as different endpoints or clients)."""
    if isinstance(value, str):
        return "${" in value
    if isinstance(value, dict):
        return any(_contains_config_reference(v) for v in value.values())
    if isinstance(value, list):
        return any(_contains_config_reference(v) for v in value)
    return False


# ``oauth:`` keys that choose HOW a grant is obtained or WHO may share it, never WHAT it is for.
# Neither may change a server's storage identity: ``hermes mcp login`` adds ``flow`` to the config
# it authorizes with, and toggling the export only moves participation.
_NON_IDENTITY_OAUTH_KEYS = frozenset({"share_with_profiles", "flow"})


def oauth_identity(oauth: Any) -> Any:
    """The part of an ``oauth:`` block a stored grant is bound to (non-dicts pass through)."""
    if not isinstance(oauth, dict):
        return oauth
    return {k: v for k, v in oauth.items() if k not in _NON_IDENTITY_OAUTH_KEYS}


def grant_identity(server_url: str | None, oauth: Any) -> str:
    """What a stored grant is FOR: the endpoint and the ``oauth:`` identity it was minted under.
    Stamped into the token file at write time and checked at read time, so a grant is never
    presented to, or wiped on behalf of, an identity it was not minted for. Hashed because the
    block may hold a resolved client secret."""
    material = json.dumps([server_url, oauth_identity(oauth or {})], sort_keys=True, default=str)
    return hashlib.sha256(material.encode()).hexdigest()


def _shared_server_identity(entry: dict[str, Any]) -> tuple[Any, ...] | None:
    """The identity two profiles must agree on before they may share one OAuth grant:
    ``(url, transport, oauth block minus share_with_profiles and flow)``. None fails closed — a
    non-OAuth server, a non-HTTP URL, or any dynamic ``${...}`` reference in the identity."""
    url = entry.get("url")
    if entry.get("auth") != "oauth" or not isinstance(url, str) or _contains_config_reference(url):
        return None
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    oauth = entry.get("oauth")
    if oauth is not None and not isinstance(oauth, dict):
        return None
    bound = oauth_identity(oauth or {})
    transport = entry.get("transport")
    if _contains_config_reference(bound) or _contains_config_reference(transport):
        return None
    return (url, transport, bound)


def _shared_token_home(active_home: Path, server_name: str, *, requested: dict | None = None) -> Path:
    """The home whose ``mcp-tokens/`` holds *server_name*'s grant for *active_home*.

    A named profile resolves to the ROOT home only when the root's own entry for the same name
    carries ``oauth.share_with_profiles: true`` AND both entries have an identical, fully static
    OAuth identity. Everything else — no root entry, no export flag, a differing URL/client/
    transport, a ``${...}`` reference on either side — keeps the profile's own pool. No other
    configuration is inherited; the profile still needs its own server entry to see the server.

    *requested* is the entry actually being connected or authorized when that may differ from
    the one on disk (an edit being authorized before it is saved, a provider built from a live
    config). Its WHOLE identity (``auth``, ``url``, ``transport``, ``oauth``) must match the root's
    too, or a grant for another endpoint/client/transport would be written into — and presented
    from — the shared pool.
    """

    if named_profile_home(active_home) != active_home:
        return active_home
    root_home = active_home.parent.parent
    root_entry = _load_mcp_server_config(root_home, server_name)
    profile_entry = _load_mcp_server_config(active_home, server_name)
    if root_entry is None or profile_entry is None:
        return active_home
    export = root_entry.get("oauth")
    if not isinstance(export, dict) or export.get("share_with_profiles") is not True:
        return active_home
    root_identity = _shared_server_identity(root_entry)
    if root_identity is None or root_identity != _shared_server_identity(profile_entry):
        logger.warning(
            "MCP OAuth '%s': root token pool export ignored — the profile's OAuth identity differs "
            "or one side carries a dynamic ${...} reference", server_name)
        return active_home
    if requested is not None and _shared_server_identity(_requested_identity(requested)) != root_identity:
        return active_home
    return root_home


def _requested_identity(requested: dict) -> dict:
    """The identity fields of a pending entry, taken from that entry alone — never merged over the
    saved one, where a stale saved ``transport`` would vouch for an edit that changes it."""
    return {"auth": requested.get("auth", "oauth"), "url": requested.get("url"),
            "transport": requested.get("transport"), "oauth": requested.get("oauth")}


class OAuthAuthorityUnavailableError(OAuthStorageDetachedError):
    """Authority could not be re-proved right now (a ``config.yaml`` is unreadable). The request
    fails closed, but the provider is NOT detached: it proceeds again once the file reads."""


def _storage_fingerprint(entry: Any) -> str | None:
    """Everything that decides where a server's grant lives and what it is for, verbatim (dynamic
    references included, unlike :func:`_shared_server_identity`): auth, url, transport and the
    oauth block minus the export flag and flow, which never change the owner's own storage."""
    if not isinstance(entry, dict):
        return None
    fields = _requested_identity(entry)
    fields["oauth"] = oauth_identity(fields["oauth"] or {})  # absent and empty blocks are one identity
    return json.dumps(fields, sort_keys=True, default=str)


@dataclass(frozen=True)
class PoolAuthority:
    """What a provider was granted when it was built, re-proved from disk before every use.

    Profiles run as separate processes, so an owner's withdrawal can only reach a live provider
    through disk. Four durable facts are checked, none of them in-memory state:

    * ``.removed`` tombstone next to the pool (the owner removed the server);
    * the pool's ``.epoch`` — advanced by every owner revocation and by lifting a tombstone, so a
      provider that sleeps through remove + re-add, or an A -> B -> A identity change, still sees
      that the grant it holds is not the pool's current one;
    * this home's own saved entry — any storage-identity change revokes, local pools included;
    * for a shared pool, re-resolving it from both ``config.yaml`` files (export off, root
      identity changed, root entry gone), whether the change was saved or hand-edited.

    A token file that is merely absent (a sibling re-authorizing) is none of these, so it never
    revokes."""
    pool_path: str
    hermes_home: str
    server_name: str
    requested: dict | None
    saved_fingerprint: str | None
    epoch: str | None

    @classmethod
    def capture(cls, pool_path: str, hermes_home: str | Path, server_name: str,
                requested: dict | None) -> PoolAuthority:
        home = Path(hermes_home)
        return cls(pool_path=pool_path, hermes_home=str(home), server_name=server_name,
                   requested=dict(requested) if requested is not None else None,
                   saved_fingerprint=_storage_fingerprint(_load_mcp_server_config(home, server_name)),
                   epoch=read_pool_epoch(Path(pool_path)))

    def revocation(self) -> tuple[str, bool] | None:
        """``(reason, permanent)`` when this authority no longer holds, else None. ``permanent`` is
        False only when authority could not be read — the caller fails closed without detaching."""
        pool = Path(self.pool_path)
        if _pool_sidecar(pool, ".quarantined").exists():
            return "the pool's previous identity is being revoked", False
        if _pool_sidecar(pool, ".removed").exists():
            return "the server was removed by the pool's owner", True
        epoch = read_pool_epoch(pool)
        if epoch == "unreadable":
            return "the pool epoch is unreadable, so authority cannot be proved", False
        if epoch != self.epoch:
            return "the pool's owner revoked the grant this provider was built with", True
        home = Path(self.hermes_home)
        homes = [home]
        if named_profile_home(home) == home:
            homes.append(home.parent.parent)
        if any(_read_config_as_written(h) is _CONFIG_UNREADABLE for h in homes):
            return "a config.yaml is unreadable, so pool authority cannot be proved", False
        current = _storage_fingerprint(_load_mcp_server_config(home, self.server_name))
        if current != self.saved_fingerprint and current != _storage_fingerprint(self.requested):
            return "this profile's server entry changed since the provider was built", True
        own = (home / "mcp-tokens" / f"{_safe_filename(self.server_name)}.json").resolve(strict=False)
        if pool != own:
            resolved = _get_token_dir(home, server_name=self.server_name, requested=self.requested)
            if (resolved / f"{_safe_filename(self.server_name)}.json").resolve(strict=False) != pool:
                return "the pool's owner no longer shares it with this profile", True
        return None


def _pool_sidecar(pool: Path, suffix: str) -> Path:
    return pool.with_name(pool.name[: -len(".json")] + suffix)


def read_pool_epoch(pool: Path) -> str | None:
    """The revocation epoch, None before first revocation, or "unreadable" on invalid state.
    Callers must reject the latter even when it was already unreadable at capture time."""
    path = _pool_sidecar(pool, ".epoch")
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return "unreadable"
    epoch = data.get("epoch") if isinstance(data, dict) else None
    return epoch if isinstance(epoch, str) and epoch else "unreadable"


def advance_pool_epoch(pool: Path) -> None:
    """Invalidate every provider built against *pool* so far, in every process."""

    _write_json(_pool_sidecar(pool, ".epoch"), {"epoch": secrets.token_hex(16)})


def _get_token_dir(hermes_home: str | Path | None = None, *, server_name: str | None = None,
                   requested: dict | None = None) -> Path:
    """``<home>/mcp-tokens/`` — per-profile token directory. With *server_name*, *home* is first
    resolved through :func:`_shared_token_home`, so a named profile using a root-exported pool
    lands on the root's directory."""
    from hermes_constants import get_hermes_home

    base = Path(hermes_home if hermes_home is not None else get_hermes_home())
    if server_name is not None:
        base = _shared_token_home(base, server_name, requested=requested)
    return base / "mcp-tokens"




def _safe_filename(name: str) -> str:
    """Filename component for a server name. Plain names keep their historical path; a name that
    needs sanitizing gets a digest suffix so ``a/b`` and ``a_b`` can never share OAuth state. ``~``
    is outside the plain alphabet, so no plain name can impersonate the encoded namespace."""
    if re.fullmatch(r"[\w-]{1,128}", name) and name.strip("_"):
        return name

    stem = re.sub(r"[^\w-]", "_", name).strip("_") or "default"
    return f"~u~{stem[:111]}-{hashlib.sha256(name.encode('utf-8')).hexdigest()[:12]}"

def _cached_client_info(storage: HermesTokenStorage | None) -> dict | None:
    """The on-disk client registration for *storage*, or None."""
    try:
        info = _read_json(storage._client_info_path()) if storage is not None else None
    except (AttributeError, TypeError, ValueError):
        return None
    return info if isinstance(info, dict) else None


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
            # .port/.hostname are lazy properties that can raise ValueError on access —
            # resolve them inside the try so a malformed entry is skipped, not fatal.
            parsed_hostname, parsed_port = parsed.hostname, parsed.port
        except (TypeError, ValueError):
            continue
        if uri is None and parsed.scheme == "https" and parsed.netloc:
            uri = str(raw)
        is_loopback_callback = parsed.scheme == "http" and parsed.path == "/callback" and parsed_hostname in {"127.0.0.1", "localhost"}
        if port is None and is_loopback_callback and parsed_port is not None:
            port = int(parsed_port)
    return uri, port

def _read_json(path: Path) -> dict | None:
    """Read a JSON file, returning None if it doesn't exist or is invalid."""
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return None


def _write_json(path: Path, data: dict) -> None:
    """OAuth tokens/client info at 0600 from creation, parent tightened to 0700 (``secure_parent_dir``
    refuses ``/``, top-level dirs and the install tree — #25821, #93050)."""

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


def _model_json(model: Any) -> dict:
    """The on-disk JSON shape of an SDK pydantic model."""
    return model.model_dump(mode="json", exclude_none=True)


_UNREAD = object()  # sentinel: "read the file yourself" for HermesTokenStorage._load_model


class _TokenSnapshot(dict[str, bytes]):
    """Rollback bytes retain their revocation generation without making it a restorable file."""

    def __init__(self, epoch: str | None):
        super().__init__()
        self.epoch = epoch


class HermesTokenStorage:
    """Persist OAuth state as ``<pool>/mcp-tokens/<server_name>`` + ``.json`` (tokens),
    ``.client.json`` (client info), ``.meta.json`` (server metadata), ``.cimd-off`` (CIMD refused),
    ``.removed`` (permanent-removal tombstone: no provider is rebuilt until the server is re-added).

    The pool directory is resolved ONCE at construction (``_shared_token_home``): a live provider
    keeps the pool it was built against even if the profile's config changes underneath it, and
    the manager pins that path on the provider entry. ``token_dir`` overrides the lookup for callers
    that already hold a pinned path; ``requested`` is the entry being used when it may differ from
    the one on disk (see ``_shared_token_home``).
    """

    def __init__(self, server_name: str, *, hermes_home: str | Path | None = None,
                 token_dir: str | Path | None = None, requested: dict | None = None,
                 canonical: bool = False):
        self._config_server_name = server_name
        self._server_name = _safe_filename(server_name)
        self._hermes_home = Path(hermes_home) if hermes_home is not None else None
        self._token_dir = (Path(token_dir) if token_dir is not None
                           else _get_token_dir(self._hermes_home, server_name=server_name, requested=requested))
        self._logical_pool_path = str(self._tokens_path().resolve(strict=False))
        if not canonical:

            self._token_dir = staged_token_directory(self._logical_pool_path) or self._token_dir
        # Issuer binding: ``loaded_issuer`` is what the token file on disk recorded (the authorization
        # server that granted the stored refresh token); ``_bound_issuer`` is stamped onto the next
        # ``set_tokens`` write. See ``tools.mcp.auth.coordinator.enforce_refresh_token_issuer``.
        self.loaded_issuer: str | None = None
        self._bound_issuer: str | None = None
        # Grant identity (see ``grant_identity``): stamped on writes, checked on reads. None for
        # storages opened only to manage files (remove, restore, tombstones), which check nothing.
        self._bound_identity: str | None = None
        if requested is not None:
            self.bind_identity(grant_identity(requested.get("url"), requested.get("oauth")))

    @property
    def pool_path(self) -> str:
        """Resolved tokens-file path: the identity of the pool this storage reads and writes."""
        return self._logical_pool_path

    def _path(self, suffix: str) -> Path:
        return self._token_dir / f"{self._server_name}{suffix}"

    _tokens_path = partialmethod(_path, ".json")
    _client_info_path = partialmethod(_path, ".client.json")
    _meta_path = partialmethod(_path, ".meta.json")
    _cimd_rejected_path = partialmethod(_path, ".cimd-off")
    _removed_path = partialmethod(_path, ".removed")
    _quarantine_path = partialmethod(_path, ".quarantined")

    def _state_paths(self) -> tuple[Path, Path, Path]:
        return self._tokens_path(), self._client_info_path(), self._meta_path()

    @staticmethod
    def _load_model(path: Path, sdk_name: str, label: str, fixup=None, *, payload: Any = _UNREAD):
        """Read *path* into SDK model *sdk_name*; None if absent, no SDK, or corrupt.
        ``fixup(data)`` may rewrite the raw dict before validation. ``payload``, when given, is
        the already-read file content: checks on it and the returned model then see one read."""
        data = _read_json(path) if payload is _UNREAD else payload
        if data is not None and not isinstance(data, dict):
            logger.warning("Corrupt %s at %s -- ignoring: expected a JSON object, got %s",
                           label, path, type(data).__name__)
            return None
        cls = _sdk_class(sdk_name) if data is not None else None
        if (cls is not None and sdk_name == "OAuthMetadata" and isinstance(data, dict)
                and data.get("device_authorization_endpoint")):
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
        # ``hermes_issuer`` / ``hermes_identity`` are Hermes bookkeeping, not OAuthToken fields.
        self.loaded_issuer = data.pop("hermes_issuer", None)
        data.pop("hermes_identity", None)
        self._rebase_expires_in(data)

    def bind_identity(self, identity: str | None) -> None:
        """Set the grant identity this storage serves (see :func:`grant_identity`)."""
        self._bound_identity = identity

    @staticmethod
    def _stamp_of(data: Any) -> str | None:
        identity = data.get("hermes_identity") if isinstance(data, dict) else None
        return identity if isinstance(identity, str) else None

    def stored_identity(self) -> str | None:
        """The identity stamped on the stored grant; None when absent or written before stamping."""
        return self._stamp_of(_read_json(self._tokens_path()))

    def _payload_is_foreign(self, data: Any) -> bool:
        """True when *data* (one read of the token file) was minted for a different identity than
        this storage's. An unstamped grant (written before stamping) is not foreign: it is adopted
        and stamped on its next write."""
        stored = self._stamp_of(data) if self._bound_identity else None
        return stored is not None and stored != self._bound_identity

    def _grant_is_foreign(self) -> bool:
        return self._payload_is_foreign(_read_json(self._tokens_path()))

    def holds_grant_for_bound_identity(self) -> bool:
        return self._bound_identity is not None and self.stored_identity() == self._bound_identity

    async def get_tokens(self) -> OAuthToken | None:
        self.loaded_issuer = None
        if self.rebuild_blocked():
            raise OAuthStorageDetachedError("The pool is blocked by a pending or completed revocation")
        # One read: the identity check must cover the exact bytes returned. A second read could see
        # another process's atomic replacement (a grant for a different endpoint) after the check.
        data = _read_json(self._tokens_path())
        if self._payload_is_foreign(data):
            logger.warning("MCP OAuth '%s': the stored grant was minted for a different endpoint or "
                           "client; not presenting it", self._server_name)
            return None
        return self._load_model(self._tokens_path(), "OAuthToken", "tokens", self._fixup_loaded_tokens,
                                payload=data)

    async def set_tokens(self, tokens: OAuthToken) -> None:
        payload = _model_json(tokens)
        if payload.get("expires_in") is not None:
            with contextlib.suppress(TypeError, ValueError, OverflowError):
                payload["expires_at"] = time.time() + int(payload["expires_in"])
        if self._bound_issuer:
            payload["hermes_issuer"] = self._bound_issuer
            self.loaded_issuer = self._bound_issuer
        if self._bound_identity:  # what the grant is for (see grant_identity; never sent on the wire)
            payload["hermes_identity"] = self._bound_identity
        _write_json(self._tokens_path(), payload)
        logger.debug("OAuth tokens saved for %s", self._server_name)

    def bind_issuer(self, issuer: str | None) -> None:
        """Set the authorization-server issuer stamped on future token writes."""
        self._bound_issuer = str(issuer) if issuer else None

    def stamp_issuer(self, issuer: str) -> None:
        """Backfill ``hermes_issuer`` onto a pre-binding token file: adopt the currently discovered
        issuer once instead of forcing a re-login, so the *next* read is protected."""
        data = _read_json(self._tokens_path())
        if data is None or data.get("hermes_issuer"):
            return
        data["hermes_issuer"] = str(issuer)
        try:
            _write_json(self._tokens_path(), data)
        except OSError as exc:
            logger.debug("Could not stamp issuer on tokens for %s: %s", self._server_name, exc)
            return
        self.loaded_issuer = str(issuer)

    def strip_refresh_token(self) -> None:
        """Drop the refresh token (and its issuer record) from disk, keeping the access token: the
        unexpired access token may still be used, but a refresh token must never go to a different
        issuer than the one that granted it."""
        data = _read_json(self._tokens_path())
        if data is None or not data.get("refresh_token"):
            return
        data.pop("refresh_token", None)
        data.pop("hermes_issuer", None)
        self.loaded_issuer = None
        try:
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
        info = self._load_model(
            self._client_info_path(), "OAuthClientInformationFull", "client info",
            lambda data: coerced.append(self._coerce_secret_auth_method(data)))
        if info is not None and coerced[0]:
            _write_json(self._client_info_path(), _model_json(info))
        return info

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        data = _model_json(client_info)
        self._coerce_secret_auth_method(data)
        _write_json(self._client_info_path(), data)
        logger.debug("OAuth client info saved for %s", self._server_name)

    def save_oauth_metadata(self, metadata: OAuthMetadata) -> None:
        """Persist server metadata so a restarted process can refresh without re-discovery;
        otherwise the SDK guesses ``{server_url}/token`` (404) and forces re-auth."""
        _write_json(self._meta_path(), _model_json(metadata))
        logger.debug("OAuth metadata saved for %s", self._server_name)

    def load_oauth_metadata(self) -> OAuthMetadata | None:
        return self._load_model(self._meta_path(), "OAuthMetadata", "OAuth metadata")

    def mark_cimd_rejected(self) -> None:
        """Durably record that this server refused our CIMD document so a restart does not re-present
        the refused client_id. Cleared by ``remove()`` so a fixed document gets a retry."""
        path = self._cimd_rejected_path()
        try:

            mkdir_under_hermes_home(path.parent)
            path.touch()
        except OSError as exc:
            logger.debug("Could not record CIMD rejection at %s: %s", path, exc)

    def cimd_rejected(self) -> bool:
        """True when this server has refused our metadata document before."""
        return self._cimd_rejected_path().exists()

    def remove(self, *, keep_metadata: bool = False, permanent: bool = False) -> None:
        """Delete all stored OAuth state for this server. ``keep_metadata`` spares ``.meta.json`` so a
        re-login can still announce the discovered ``authorization_endpoint`` when the authorization
        server's metadata document cannot be re-fetched (#115329). ``permanent`` also leaves a
        ``.removed`` tombstone so no process rebuilds a provider for the pool until
        :meth:`unblock_rebuild`."""
        # The ``.refresh.lock`` sidecar is deliberately kept: flock is inode-bound, so unlinking it
        # while a peer holds the fence would let the next acquirer lock a fresh inode (two holders).
        if permanent:
            # Tombstone BEFORE deleting: live providers in other processes check it before each use,
            # so there is no window where the grant is gone but a peer could still re-mint into it.
            _write_json(self._removed_path(), {"removed": True})
            advance_pool_epoch(self._tokens_path())
        for p in (self._tokens_path(), self._client_info_path(), self._cimd_rejected_path(),
                  self._client_backup_path(), *(() if keep_metadata else (self._meta_path(),))):
            p.unlink(missing_ok=True)

    def _client_backup_path(self) -> Path:
        client_path = self._client_info_path()
        return client_path.with_name(client_path.name + ".bak")

    def write_removal_tombstone(self) -> None:
        """Mark the pool permanently removed (see :meth:`remove`), without deleting anything yet."""
        _write_json(self._removed_path(), {"removed": True})

    def rebuild_blocked(self) -> bool:
        """True while a permanent-removal tombstone stands for this pool."""
        return self._removed_path().exists() or self._quarantine_path().exists()

    def quarantine(self, *, recoverable: bool = False, owner: str | None = None) -> str:
        """Hide old bytes before publishing config. Concurrent writers retain independent claims."""
        owner = owner or secrets.token_hex(16)
        with hold_refresh_fence(_pool_sidecar(self._tokens_path(), ".authority")):
            current = _read_json(self._quarantine_path())
            if current is None and not self._quarantine_path().exists():
                current = {"owners": {}}
            owners = current.get("owners") if isinstance(current, dict) else None
            if not isinstance(owners, dict):
                raise OAuthAuthorityUnavailableError("The pool quarantine is unreadable")
            owners[owner] = recoverable
            _write_json(self._quarantine_path(), current)
        return owner

    def cancel_quarantine(self, owner: str) -> None:
        """Release only this writer's claim, atomically with respect to other claim writers."""
        with hold_refresh_fence(_pool_sidecar(self._tokens_path(), ".authority")):
            current = _read_json(self._quarantine_path())
            owners = current.get("owners") if isinstance(current, dict) else None
            if isinstance(owners, dict) and owner in owners:
                del owners[owner]
                if owners:
                    _write_json(self._quarantine_path(), current)
                else:
                    self._quarantine_path().unlink(missing_ok=True)

    def begin_reauthorization(self, *, keep_metadata: bool = False) -> dict[str, bytes]:
        """Capture rollback state and clear it as ONE refresh-fenced transaction.

        A peer that rotates before we acquire the fence supplies the snapshot's new generation;
        a peer that rotates after the clear wins over rollback via ``only_if_absent``. Never put
        a gap between snapshot and clear: it can discard the only valid rotating refresh token.
        """
        with hold_refresh_fence(self._tokens_path()):
            if self.rebuild_blocked():
                raise OAuthStorageDetachedError("The pool is removed or being revoked")
            backup = self.snapshot(fence_held=True)
            try:
                self.remove(keep_metadata=keep_metadata)
            except OSError:
                self._restore_snapshot_files(backup)
                raise
            return backup

    def prepare_authorization(self) -> None:
        """A participant may renew a live pool but cannot lift the owner's fences."""
        local = (_get_token_dir(self._hermes_home) / self._tokens_path().name).resolve(strict=False)
        if Path(self.pool_path) != local:
            if self.rebuild_blocked():
                raise OAuthStorageDetachedError("The root profile must re-enable this shared grant")
            return
        self.unblock_rebuild()

    def unblock_rebuild(self) -> None:
        """Discard revoked bytes before re-enabling an owner-controlled pool."""
        if not self.rebuild_blocked():
            return
        with hold_refresh_fence(self._tokens_path()), hold_refresh_fence(
            _pool_sidecar(self._tokens_path(), ".authority")
        ):
            if not self.rebuild_blocked():
                return
            quarantine = self._quarantine_path()
            if quarantine.exists():
                marker = _read_json(quarantine)
                owners = marker.get("owners") if isinstance(marker, dict) else None
                if not isinstance(owners, dict) or not owners or not all(v is True for v in owners.values()):
                    raise OAuthAuthorityUnavailableError("The pool has a config transaction in progress")
            self.remove()
            advance_pool_epoch(self._tokens_path())
            quarantine.unlink(missing_ok=True)
            self._removed_path().unlink(missing_ok=True)

    def snapshot(self, *, fence_held: bool = False) -> dict[str, bytes]:
        """filename -> bytes of the existing state files (tokens, client, metadata, CIMD marker);
        ``restore()`` it to undo a ``remove()`` after a failed re-auth so a valid token survives."""
        fence = contextlib.nullcontext() if fence_held else hold_refresh_fence(self._tokens_path())
        with fence:
            snap = _TokenSnapshot(read_pool_epoch(self._tokens_path()))
            for p in (*self._state_paths(), self._cimd_rejected_path()):
                with contextlib.suppress(FileNotFoundError):
                    snap[p.name] = p.read_bytes()
            return snap

    def restore(self, snapshot: dict[str, bytes], *, only_if_absent: bool = False,
                fence_held: bool = False) -> None:
        """Roll back within the snapshot's revocation generation, serialized with refresh/revoke.

        Device login already holds the fence while committing its files. Other rollback callers
        must take it here so checking the generation and restoring bytes cannot race deletion.
        Only a token file proves a newer authorization succeeded; failed client/metadata writes
        must not suppress restoring the previous valid grant.
        """
        fence = contextlib.nullcontext() if fence_held else hold_refresh_fence(self._tokens_path())
        with fence:
            epoch = read_pool_epoch(self._tokens_path())
            if (self.rebuild_blocked() or epoch == "unreadable"
                    or isinstance(snapshot, _TokenSnapshot) and snapshot.epoch != epoch):
                logger.info("Skipping OAuth rollback for %s because pool authority changed", self._server_name)
                return
            if only_if_absent and self._tokens_path().exists():
                logger.info("Skipping OAuth rollback for %s because a newer token exists", self._server_name)
                return
            self.remove()
            self._restore_snapshot_files(snapshot)

    def _restore_snapshot_files(self, snapshot: dict[str, bytes]) -> None:
        """Restore bytes without another destructive clear (also used if the first clear failed)."""
        if not snapshot:
            return

        mkdir_under_hermes_home(self._token_dir)
        for fname, data in snapshot.items():
            atomic_write_bytes(self._token_dir / fname, data, mode=0o600)

    def poison_client_registration(self) -> bool:
        """Discard a dead DCR client (``invalid_client`` at the token endpoint) plus stale ``meta.json``
        so the SDK re-registers next flow; tokens are kept (a valid refresh token survives if
        re-registration never completes). Keeps one ``.bak``. True if a client file was removed."""
        client_path = self._client_info_path()
        if not client_path.exists():
            return False
        backup = self._client_backup_path()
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
        """True if we have tokens on disk (may be expired) that this storage may present."""
        return not self.rebuild_blocked() and self._tokens_path().exists() and not self._grant_is_foreign()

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
    HermesTokenStorage(server_name, hermes_home=hermes_home, canonical=True).remove()
    logger.info("OAuth tokens removed for '%s'", server_name)
