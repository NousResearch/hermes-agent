"""Bitwarden Secrets Manager (`bws` CLI) integration.

Pulls API keys from BSM at startup so they need not live in ``~/.hermes/.env``.
``bws`` is auto-installed into the PM tool store (one pinned version,
SHA-256-verified against the published checksum). The one bootstrap secret is
the access token in ``.env``; every other key can live in BSM. One
``bws secret list <project_id>`` call per fetch, cached in-process and on disk
for ``cache_ttl_seconds``. Failures NEVER block startup. Subprocess-driven on
purpose: one cross-platform binary beats the ``bitwarden-sdk-secrets`` Rust wheel.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import shutil
import time
import urllib.parse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from agent.secret_sources._cache import (
    CachedFetch as _CachedFetch, SecretCache, atomic_write_json, entry_from_payload,
    current_cache_path, fingerprint as _token_fingerprint, remove_cache_file, resolve_cache_home,
)
from agent.secret_sources.base import (
    ErrorKind, FetchResult, SecretSource, classify_cli_error, coerce_float,
    is_valid_env_name as _is_valid_env_name, build_minimal_provider_env, get_source_environment, run_cli,
)
from agent.secret_sources.cli_errors import mask_cli_auth

logger = logging.getLogger(__name__)

# bws's global env options (besides the token, which callers pass explicitly).
# BWS_CONFIG_FILE / BWS_PROFILE can select a self-hosted server; dropping them
# would send the token to the default (US Cloud) endpoint instead.
BWS_ENV_ALLOW = ("BWS_SERVER_URL", "BWS_CONFIG_FILE", "BWS_PROFILE")

_BWS_RUN_TIMEOUT = 30

# Rate-limit retry: gateways of several profiles share one machine account and
# start together, so Bitwarden answers the burst with "429 ... Try again in Ns"
# (#126831). Bounded retries honour that hint instead of failing the profile.
_BWS_RATE_LIMIT_RETRIES = 2
_RETRY_AFTER_RE = re.compile(r"try again in (\d+)\s*s", re.IGNORECASE)
_BWS_RETRY_MAX_DELAY = 5.0

# <hermes_home>/bws_cache.json holds only secret VALUES (never the access
# token); kept out of .env so users editing .env don't commit BSM-sourced secrets.
_CacheKey = tuple[str, str, str]  # (access_token_fingerprint, project_id, server_url)
_DISK_CACHE_BASENAME = "bws_cache.json"
_ENCRYPTED_CACHE_BASENAME = "bws_cache.enc.json"
_ENCRYPTED_CACHE_VERSION = 1
_ENCRYPTED_CACHE_INFO = b"hermes-bws-encrypted-cache-v1"


def _cache_key_str(cache_key: _CacheKey) -> str:
    return "|".join(cache_key)


_STORE: SecretCache[_CacheKey] = SecretCache(_DISK_CACHE_BASENAME, key_serializer=_cache_key_str)
# Test seams: L1 dict, L2 DiskCache, and its path.
_CACHE = _STORE.memory
_DISK_CACHE = _STORE.disk
_disk_cache_path = _DISK_CACHE.path


def _encrypted_disk_cache_path(home_path: Optional[Path] = None) -> Path:
    return resolve_cache_home(home_path) / _ENCRYPTED_CACHE_BASENAME


def _current_encrypted_disk_cache_path(home_path: Optional[Path] = None) -> Path:
    return current_cache_path(resolve_cache_home(home_path), _ENCRYPTED_CACHE_BASENAME)


# --- Validation for the values that reach the bws child ----------------------

# BSM project ids are UUIDs: what the `project_id` config key is documented to
# hold and the only shape `bws secret list` accepts.
_PROJECT_ID_RE = re.compile(
    r"\A[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z"
)
# Plaintext HTTP is tolerated only against the local machine, where there is no
# network to sniff. Everything else carries the access token, so it must be TLS.
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "[::1]"})


class BitwardenConfigError(RuntimeError):
    """A configured value failed validation before bws ran; nothing was sent."""


def validate_project_id(project_id: str) -> str:
    """Return ``project_id`` stripped, or raise ``ValueError``. The value goes into the
    ``bws`` argv, so a non-UUID is rejected before the spawn rather than handed to the CLI."""
    candidate = (project_id or "").strip()
    if not candidate:
        raise ValueError("Bitwarden project_id is empty")
    if not _PROJECT_ID_RE.match(candidate):
        raise ValueError(f"secrets.bitwarden.project_id {candidate!r} is not a project UUID "
                         "(xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx).  Run "
                         "`hermes secrets bitwarden setup` to pick a project.")
    return candidate


def validate_server_url(server_url: str) -> str:
    """Return ``server_url`` stripped, or raise ``ValueError``.

    The access token is sent to whatever endpoint this names, so a bad value is an
    exfiltration channel rather than a typo: a phished setup answer or a committed config
    pointing at ``http://attacker.example`` ships the token off in cleartext. Empty is valid
    (``bws`` default, US Cloud). Rules: HTTPS, a real host, no embedded credentials;
    plaintext HTTP only for loopback (self-hosted users tunnelling to a local port)."""
    candidate = (server_url or "").strip()
    if not candidate:
        return ""
    try:
        parts = urllib.parse.urlsplit(candidate)
    except ValueError as exc:  # malformed IPv6 literal, bad port, …
        raise ValueError(f"secrets.bitwarden.server_url {candidate!r} is not a valid URL: {exc}") from exc
    if parts.scheme not in ("https", "http"):
        raise ValueError(f"secrets.bitwarden.server_url {candidate!r} must be an https:// URL")
    if not parts.hostname:
        raise ValueError(f"secrets.bitwarden.server_url {candidate!r} has no host")
    # `user:pass@host` lets a hostile value read as the real vault while pointing
    # somewhere else — and it would put credentials in the env var.
    if parts.username or parts.password:
        raise ValueError("secrets.bitwarden.server_url must not embed credentials (user:pass@host)")
    if parts.scheme == "http" and parts.hostname.lower() not in _LOOPBACK_HOSTS:
        raise ValueError(f"secrets.bitwarden.server_url {candidate!r} uses plaintext http:// "
                         "— the access token would cross the network unencrypted.  Use "
                         "https:// (http:// is accepted only for localhost).")
    return candidate


def apply_server_url_to_env(env: dict[str, str], server_url: str) -> Optional[str]:
    """Set ``BWS_SERVER_URL`` on ``env`` for a bws child. Returns a warning.

    Every value that reaches ``BWS_SERVER_URL`` passes :func:`validate_server_url` here,
    whichever way it arrived, because this is the one place that writes the variable. The
    endpoint it names receives ``BWS_ACCESS_TOKEN``, so an unchecked value is an exfiltration
    channel, and a caller that forgets to validate must not be able to open one.

    ``server_url`` is the configured value and wins when set. When it is empty, ``bws``
    would otherwise inherit whatever ``BWS_SERVER_URL`` the parent shell happened to carry —
    an ambient value nothing validated.

    A value that fails validation is dropped rather than raised on: callers here are status
    and verification paths that should still report on the rest of the setup. Dropping falls
    back to the ``bws`` default (US Cloud), Bitwarden's own endpoint, so the fallback cannot
    leak the token either. Fetch callers validate ahead of this (see
    :func:`fetch_bitwarden_secrets`) and fail loudly instead.

    Returns a human-readable warning when a value was dropped, else ``None``."""
    if server_url:
        try:
            env["BWS_SERVER_URL"] = validate_server_url(server_url)
        except ValueError as exc:
            env.pop("BWS_SERVER_URL", None)
            return (f"Ignoring the configured Bitwarden server_url: {exc}.  "
                    "Falling back to the bws default (US Cloud).")
        return None
    inherited = (env.get("BWS_SERVER_URL") or "").strip()
    if not inherited:
        return None
    try:
        validate_server_url(inherited)
    except ValueError as exc:
        env.pop("BWS_SERVER_URL", None)
        return (f"Ignoring BWS_SERVER_URL from the environment: {exc}.  "
                "Falling back to the bws default (US Cloud).")
    env["BWS_SERVER_URL"] = inherited
    return None


# HTTP failures classify on bws's status field alone: the SDK reports a server
# answer as `[<code> <reason>]` at the start of a cause ("...from server: [429 Too
# Many Requests] {...}"). Response bodies, request ids, URLs and retry hints are
# free text, so no number or phrase inside them may change the kind: a
# `[503 ...] request-id abc-403-def` stays NETWORK, a 429 body that mentions the
# access token stays RATE_LIMITED.
# Auth statuses outrank transient ones because RATE_LIMITED, TIMEOUT and NETWORK
# may be answered from the stale cache: a chain that also carries an auth reject
# must fail closed instead of serving last-good secrets over a revoked token. The
# BSM identity endpoint rejects a revoked / expired machine-account token with an
# OAuth-style `[400 Bad Request] {"error":"invalid_client"}`, hence 400. The burst
# answer to profiles sharing one machine account is `[429 Too Many Requests] ...
# Try again in 1s` (#126831); a 5xx is as transient as a DNS blip.
_BWS_HTTP_STATUS = re.compile(r"(?:^|[:;]\s*)\[(\d{3})(?=[ \]])", re.MULTILINE)
_BWS_STATUS_RULES = (
    (ErrorKind.AUTH_FAILED, lambda code: code in (400, 401, 403)),
    (ErrorKind.RATE_LIMITED, lambda code: code == 429),
    (ErrorKind.NETWORK, lambda code: 500 <= code <= 599),
)

# Text rules apply only to a chain without a classified status (local and
# transport failures); first matching rule wins.
_BWS_ERROR_RULES = (
    (ErrorKind.BINARY_MISSING, ("binary not available", "failed to invoke")),
    (ErrorKind.AUTH_FAILED, ("unauthorized", "invalid token", "access token",
                             "invalid_client", "invalid_grant")),
    (ErrorKind.RATE_LIMITED, ("too many requests", "slow down", "rate limit")),
    (ErrorKind.TIMEOUT, ("timed out",)),
    (ErrorKind.NETWORK, ("network", "connection", "resolve", "download", "dns")),
)


class BwsCommandError(RuntimeError):
    """A failed ``bws`` run. The message carries a display-length excerpt; ``detail``
    keeps the WHOLE error summary, which classification and the retry hint read."""

    def __init__(self, message: str, detail: str) -> None:
        super().__init__(message)
        self.detail = detail


def _classify_bws_error(message: str) -> ErrorKind:
    codes = {int(code) for code in _BWS_HTTP_STATUS.findall(message)}
    for kind, matches in _BWS_STATUS_RULES:
        if any(matches(code) for code in codes):
            return kind
    return classify_cli_error(message, _BWS_ERROR_RULES)


def _bws_error_detail(exc: BaseException) -> str:
    return exc.detail if isinstance(exc, BwsCommandError) else str(exc)


def _bws_error_kind(exc: BaseException) -> ErrorKind:
    return _classify_bws_error(_bws_error_detail(exc))


# --- Binary discovery + lazy install ----------------------------------------


def find_bws(*, install_if_missing: bool = False) -> Optional[Path]:
    """External tools do not require PM platform support; acquire only on a miss."""
    if system := shutil.which("bws"):
        return Path(system)
    import pm

    selected = pm.installed_package("bws")
    if selected is not None:
        return selected.binary
    if install_if_missing:
        try:
            pm.ensure("bws")
            return pm.installed_package("bws").binary
        except Exception as exc:
            logger.warning("bws auto-install failed: %s", exc)
    return None


def install_bws(*, force: bool = False) -> Path:
    """Explicit setup/repair; PM re-verifies even a warm entry (including force)."""
    import pm

    pm.ensure("bws", explicit=True)
    return pm.installed_package("bws").binary


# --- Encrypted last-good cache (opt-in) -------------------------------------


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _derive_encrypted_cache_key(access_token: str, salt: bytes) -> bytes:
    """HKDF the local cache key from the bootstrap BWS token. cryptography is imported
    lazily: eagerly mapping ``_rust.pyd`` on Windows blocks the updater replacing it."""
    # Keep the native cryptography extension lazy. Most CLI commands import this module while building
    # argparse, even though only encrypted-cache reads/writes need it. See #73381.
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    return HKDF(algorithm=hashes.SHA256(), length=32, salt=salt,
                info=_ENCRYPTED_CACHE_INFO).derive(access_token.encode("utf-8"))


def _write_encrypted_disk_cache(*, cache_key: _CacheKey, access_token: str, entry: _CachedFetch,
                                home_path: Optional[Path] = None) -> None:
    """Persist an AES-GCM encrypted last-good entry atomically (best-effort). The raw
    token only derives the key; a successful write removes the legacy plaintext cache."""
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        salt = os.urandom(16)
        nonce = os.urandom(12)
        serialized_key = _cache_key_str(cache_key)
        key = _derive_encrypted_cache_key(access_token, salt)
        plaintext = json.dumps(
            {"secrets": entry.secrets, "fetched_at": entry.fetched_at}, separators=(",", ":"),
        ).encode("utf-8")
        ciphertext = AESGCM(key).encrypt(nonce, plaintext, serialized_key.encode("utf-8"))
        payload = {"version": _ENCRYPTED_CACHE_VERSION, "key": serialized_key,
                   "salt": _b64e(salt), "nonce": _b64e(nonce), "ciphertext": _b64e(ciphertext)}
        atomic_write_json(_current_encrypted_disk_cache_path(home_path), payload)
        _STORE.disk.clear(home_path)
    except Exception:
        return


def _read_encrypted_disk_cache(*, cache_key: _CacheKey, access_token: str, max_age_seconds: float,
                               home_path: Optional[Path] = None) -> Optional[_CachedFetch]:
    """Decrypted encrypted-cache entry if it matches ``cache_key`` and is in-window."""
    if max_age_seconds <= 0:
        return None
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        payload = json.loads(_current_encrypted_disk_cache_path(home_path).read_text(encoding="utf-8-sig"))
        serialized_key = _cache_key_str(cache_key)
        if (not isinstance(payload, dict)
                or payload.get("version") != _ENCRYPTED_CACHE_VERSION
                or payload.get("key") != serialized_key):
            return None
        salt, nonce, ciphertext = (base64.b64decode(str(payload.get(k, "")).encode("ascii"), validate=True)
                                   for k in ("salt", "nonce", "ciphertext"))
        key = _derive_encrypted_cache_key(access_token, salt)
        entry = entry_from_payload(json.loads(
            AESGCM(key).decrypt(nonce, ciphertext, serialized_key.encode("utf-8")).decode("utf-8")
        ))
        if entry is None:
            return None
        entry_age = time.time() - entry.fetched_at
        return None if entry_age < 0 or entry_age > max_age_seconds else entry
    except Exception:
        return None


# --- Secret fetch -----------------------------------------------------------


def _fetch_with_rate_limit_retry(
    bws: Path, access_token: str, project_id: str, server_url: str,
) -> tuple[dict[str, str], list[str]]:
    """One ``bws secret list`` with bounded retries on server-side 429s.

    A RATE_LIMITED failure sleeps per the server's "Try again in Ns" hint
    (capped at ``_BWS_RETRY_MAX_DELAY``) and retries up to
    ``_BWS_RATE_LIMIT_RETRIES`` times; any other failure raises immediately,
    and an exhausted budget re-raises so the stale-cache fallback can apply.
    """
    for attempt in range(_BWS_RATE_LIMIT_RETRIES + 1):
        try:
            return _run_bws_list(bws, access_token, project_id, server_url)
        except RuntimeError as exc:
            if (attempt >= _BWS_RATE_LIMIT_RETRIES
                    or _bws_error_kind(exc) != ErrorKind.RATE_LIMITED):
                raise
            match = _RETRY_AFTER_RE.search(_bws_error_detail(exc))
            delay = min(float(match.group(1)) + 0.5, _BWS_RETRY_MAX_DELAY) if match else 1.0
            logger.warning("bws rate-limited (attempt %d/%d), retrying in %.1fs",
                           attempt + 1, _BWS_RATE_LIMIT_RETRIES + 1, delay)
            time.sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def fetch_bitwarden_secrets(
    *, access_token: str, project_id: str, binary: Optional[Path] = None,
    cache_ttl_seconds: float = 300, use_cache: bool = True, server_url: str = "",
    home_path: Optional[Path] = None, encrypted_cache_enabled: bool = False,
    encrypted_cache_max_stale_seconds: float = 0,
) -> tuple[dict[str, str], list[str]]:
    """Pull the secrets for ``project_id`` from BSM → ``(secrets, warnings)``.

    ``server_url``: region / self-hosted instance (empty = US Cloud). Both ``project_id``
    and ``server_url`` are validated first (:func:`validate_project_id`,
    :func:`validate_server_url`). With
    ``encrypted_cache_enabled`` fresh entries are written AES-GCM encrypted and a
    last-good entry may be served after NETWORK/TIMEOUT/RATE_LIMITED failures for
    up to ``encrypted_cache_max_stale_seconds`` — independent of the fresh TTL, so
    ``cache_ttl_seconds: 0`` can coexist with a break-glass offline cache.
    RATE_LIMITED failures are first retried with backoff (see
    ``_fetch_with_rate_limit_retry``).
    Raises ``RuntimeError`` on fatal conditions (missing binary, auth failure,
    unparseable output); env_loader catches, the setup wizard lets it propagate.
    """
    if not access_token:
        raise RuntimeError("Bitwarden access token is empty")
    # Validate BEFORE the cache lookup: a rejected value must never be able to
    # serve a cache entry, and the cache key should hold the checked form.
    try:
        project_id = validate_project_id(project_id)
        server_url = validate_server_url(server_url)
    except ValueError as exc:
        raise BitwardenConfigError(str(exc)) from exc

    cache_key = (_token_fingerprint(access_token), project_id, server_url)

    def _read_encrypted(max_age: float) -> Optional[_CachedFetch]:
        return _read_encrypted_disk_cache(cache_key=cache_key, access_token=access_token,
                                          max_age_seconds=max_age, home_path=home_path)

    if use_cache and cache_ttl_seconds > 0:
        # L2 (~5ms) vs ~380ms for `bws secret list`.
        cached = _STORE.lookup(
            cache_key, cache_ttl_seconds, home_path,
            read_disk=(lambda: _read_encrypted(cache_ttl_seconds)) if encrypted_cache_enabled else None,
        )
        if cached is not None:
            return cached.secrets, []

    bws = binary or find_bws(install_if_missing=True)
    if bws is None:
        raise RuntimeError("bws binary not available — auto-install failed and `bws` is "
                           "not on PATH.  Install manually from "
                           "https://github.com/bitwarden/sdk-sm/releases or re-run "
                           "`hermes secrets bitwarden setup`.")

    try:
        secrets, warnings = _fetch_with_rate_limit_retry(bws, access_token, project_id, server_url)
    except RuntimeError as exc:
        # Stale fallback ONLY for transport failures — never AUTH_FAILED / INTERNAL,
        # where old secrets would mask a real problem (without it a fleet sharing
        # one project all stops on a network blip). With the encrypted cache on it
        # is the ONLY fallback (at-rest payload must never be plaintext); else the
        # plain DiskCache is read with ttl=inf, but only when the real TTL > 0.
        if use_cache and _bws_error_kind(exc) in (
                ErrorKind.NETWORK, ErrorKind.TIMEOUT, ErrorKind.RATE_LIMITED):
            stale = label = None
            if encrypted_cache_enabled:
                stale = _read_encrypted(encrypted_cache_max_stale_seconds)
                label = "stale ENCRYPTED disk cache"
            elif cache_ttl_seconds > 0:
                stale = _STORE.disk.read(cache_key, float("inf"), home_path)
                label = "stale disk cache"
            if stale is not None:
                age = max(0.0, time.time() - stale.fetched_at)
                _STORE.memory[cache_key] = stale
                return stale.secrets, [
                    f"bws live fetch failed ({exc}); falling back to {label} ({int(age)}s old)"
                ]
        raise
    entry = _CachedFetch(secrets=secrets, fetched_at=time.time())
    if use_cache:
        if cache_ttl_seconds > 0:
            _STORE.memory[cache_key] = entry
        if encrypted_cache_enabled:  # storage policy; max_stale only gates outage reads
            _write_encrypted_disk_cache(cache_key=cache_key, access_token=access_token,
                                        entry=entry, home_path=home_path)
        else:
            _STORE.disk.write(cache_key, entry, cache_ttl_seconds, home_path)
    return secrets, warnings


def _summarize_bws_stderr(raw: str) -> str:
    """Reduce a bws (color-eyre) error dump to its numbered cause lines joined with
    ``; `` (dropping ``Location:``/``Backtrace`` on); raw text if unrecognized."""
    text = raw.replace("\x1b", "").strip()
    causes: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("Location:", "Backtrace omitted", "Run with ")):
            break
        if stripped not in ("", "Error:") and (cause := re.sub(r"^\d+:\s*", "", stripped)):
            causes.append(cause)
    return "; ".join(causes) if causes else text


def _run_bws_list(bws: Path, access_token: str, project_id: str, server_url: str = "") -> tuple[dict[str, str], list[str]]:
    # `--` terminates option parsing so the project id can never be read as a
    # bws flag, whatever it contains. Matches `op read` in onepassword.py.
    cmd = [str(bws), "secret", "list", "--output", "json", "--", project_id]
    # The bws child gets its access token and an allowlisted env, never the
    # post-dotenv provider credentials (or, under multiplex, a sibling's).
    env = build_minimal_provider_env(allow_env=BWS_ENV_ALLOW,
                                     extra_env={"BWS_ACCESS_TOKEN": access_token})
    # Empty server_url keeps whatever BWS_SERVER_URL the shell already had (manual
    # overrides keep working), but only once it validates — see apply_server_url_to_env.
    env_warnings: list[str] = []
    if inherited_warning := apply_server_url_to_env(env, server_url):
        logger.warning("%s", inherited_warning)
        env_warnings.append(inherited_warning)

    proc = run_cli(cmd, env=env, timeout=_BWS_RUN_TIMEOUT, label="bws",
                   timeout_message=f"bws timed out after {_BWS_RUN_TIMEOUT}s fetching secrets")

    if proc.returncode != 0:
        err = _summarize_bws_stderr(mask_cli_auth(proc.stderr or proc.stdout or "", env))
        raise BwsCommandError(f"bws exited {proc.returncode}: {err[:200]}", err)

    raw = proc.stdout.strip()
    if not raw:
        return {}, env_warnings + ["bws returned no output (empty project?)"]
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"bws returned non-JSON output: {exc}") from exc
    if not isinstance(payload, list):
        raise RuntimeError(f"bws returned unexpected shape: {type(payload).__name__}")

    secrets: dict[str, str] = {}
    warnings: list[str] = list(env_warnings)
    for item in payload:
        key, value = (item.get("key"), item.get("value")) if isinstance(item, dict) else (None, None)
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        if _is_valid_env_name(key):
            secrets[key] = value
        else:
            warnings.append(f"Skipping secret {key!r}: not a valid env-var name")
    return secrets, warnings


class BitwardenSource(SecretSource):
    """Bitwarden Secrets Manager as a registered **bulk** source (injects every
    secret in the project, so explicit mapped bindings outrank it)."""

    name = "bitwarden"
    label = "Bitwarden Secrets Manager"
    shape = "bulk"
    scheme = "bws"
    token_env_key = "access_token_env"
    default_token_env = "BWS_ACCESS_TOKEN"
    # override_existing defaults True: the point of BSM is centralized rotation
    # — a stale .env line must not have the final say.
    override_existing_default = True
    _AUTH_HINT = (
        "Run `hermes secrets bitwarden token` to paste a fresh access "
        "token (create one in the Bitwarden web app: Secrets Manager → "
        "Machine accounts → Access tokens).  Wrong region?  Re-run "
        "`hermes secrets bitwarden setup` and pick EU/self-hosted."
    )
    remediation_hints = {ErrorKind.AUTH_FAILED: _AUTH_HINT, ErrorKind.AUTH_EXPIRED: _AUTH_HINT}

    def config_schema(self) -> dict:
        return {
            "enabled": {"description": "Master switch", "default": False},
            "access_token_env": {"description": "Env var holding the machine-account access token",
                                 "default": "BWS_ACCESS_TOKEN"},
            "project_id": {"description": "BSM project UUID", "default": ""},
            "cache_ttl_seconds": {"description": "Fresh disk+memory cache TTL; 0 disables fresh-cache reuse",
                                  "default": 300},
            "encrypted_cache": {"description": "Encrypted last-good cache for network/timeout/rate-limit fallback",
                                "default": {"enabled": False, "max_stale_seconds": 0}},
            "override_existing": {"description": "BSM values overwrite .env/shell values", "default": True},
            "auto_install": {"description": "Auto-download the pinned bws binary", "default": True},
            "server_url": {"description": "Region / self-hosted endpoint, https:// (empty = US Cloud)",
                           "default": ""},
        }

    def fetch(self, cfg: dict, home_path: Path) -> FetchResult:
        cfg = cfg if isinstance(cfg, dict) else {}
        result = FetchResult()

        access_token_env = self.token_env(cfg)
        access_token = get_source_environment().get(access_token_env, "").strip()
        if not access_token:
            return result.fail(f"secrets.bitwarden.enabled is true but {access_token_env} is "
                               "not set.  Run `hermes secrets bitwarden setup`.", ErrorKind.NOT_CONFIGURED)
        project_id = str(cfg.get("project_id") or "")
        if not project_id:
            return result.fail("secrets.bitwarden.project_id is empty.  Run `hermes secrets bitwarden setup`.",
                               ErrorKind.NOT_CONFIGURED)
        binary = find_bws(install_if_missing=bool(cfg.get("auto_install", True)))
        result.binary_path = binary
        if binary is None:
            return result.fail("bws binary not available and auto-install is disabled.  "
                               "Run `hermes secrets bitwarden setup` to install.", ErrorKind.BINARY_MISSING)

        encrypted_cfg = cfg.get("encrypted_cache")
        encrypted_cfg = encrypted_cfg if isinstance(encrypted_cfg, dict) else {}

        try:
            secrets, warnings = fetch_bitwarden_secrets(
                access_token=access_token, project_id=project_id, binary=binary,
                cache_ttl_seconds=coerce_float(cfg.get("cache_ttl_seconds", 300), 300.0),
                server_url=str(cfg.get("server_url", "") or "").strip(), home_path=home_path,
                encrypted_cache_enabled=bool(encrypted_cfg.get("enabled", False)),
                encrypted_cache_max_stale_seconds=coerce_float(encrypted_cfg.get("max_stale_seconds", 0), 0.0),
            )
        except BitwardenConfigError as exc:  # refused before any spawn: not a token or network failure
            return result.fail(str(exc), ErrorKind.NOT_CONFIGURED)
        except RuntimeError as exc:
            result.fail(str(exc), _bws_error_kind(exc))
            if result.error_kind == ErrorKind.AUTH_FAILED:  # say what the raw OAuth reject means first
                result.error = ("Bitwarden rejected the machine-account access token "
                                f"({access_token_env}) — it was likely revoked, expired, "
                                f"or belongs to another region.  ({result.error})")
            return result

        result.secrets = secrets
        result.warnings.extend(warnings)
        return result


def clear_caches(home_path: Optional[Path] = None) -> None:
    """Drop in-process AND disk caches (plaintext and encrypted), e.g. after a token rotation."""
    _STORE.clear(home_path)
    remove_cache_file(resolve_cache_home(home_path), _ENCRYPTED_CACHE_BASENAME)


_reset_cache_for_tests = clear_caches
