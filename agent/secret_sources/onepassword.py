"""1Password (`op` CLI) secret source.

Users map env-var names to ``op://vault/item/field`` references in
``secrets.onepassword.env``; each is resolved with one ``op read -- <ref>``
call using whatever auth the user's ``op`` already has (``OP_SERVICE_ACCOUNT_TOKEN``
headless, ``OP_SESSION_*`` interactive) — Hermes never authenticates on the
user's behalf, and failures never block startup. Complete pulls are cached
in-process and under ``<hermes_home>/op_cache.json`` (values only; auth
material is fingerprinted, never stored).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess  # tests monkeypatch ``op.subprocess.run``; production goes through run_cli
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from agent.secret_sources._cache import CachedFetch, SecretCache, fingerprint as _fingerprint
from agent.secret_sources.base import (
    ErrorKind, FetchResult, SecretSource, classify_cli_error, coerce_float,
    build_minimal_provider_env, get_source_environment, is_valid_env_name, run_cli,
)
from agent.secret_sources.registry import overrides_existing
from hermes_constants import is_launch_only_env_key

logger = logging.getLogger(__name__)

_OP_RUN_TIMEOUT = 30

# `op` itself reads OP_SERVICE_ACCOUNT_TOKEN; `service_account_token_env` lets
# the user source it from another name, and _op_child_env normalizes it back.
_DEFAULT_TOKEN_ENV = "OP_SERVICE_ACCOUNT_TOKEN"

# Minimal allowlisted child env (never the full post-dotenv os.environ, which
# holds every provider credential). OP_SESSION_* and the token are added
# dynamically in _op_child_env().
_OP_ENV_ALLOWLIST = (
    "PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SystemRoot",
    "TMPDIR", "TMP", "TEMP", "XDG_CONFIG_HOME", "XDG_RUNTIME_DIR", "OP_CONFIG_DIR",
    "OP_ACCOUNT", "OP_CONNECT_HOST", "OP_CONNECT_TOKEN",
    # Lets a user skip op's desktop-app integration probe (which can hang with
    # no timeout on a wedged desktop container) and go straight to token auth.
    "OP_LOAD_DESKTOP_APP_SETTINGS",
)

# L1 key folds in str(home_path) so a HERMES_HOME switch inside one long-lived
# process (the gateway) can't return another profile's secrets. The disk key
# omits home because the file already lives in that home.
_CacheKey = tuple[str, str, str, str]  # (auth_fp, account, home, refs_fp)
_DISK_CACHE_BASENAME = "op_cache.json"


def _disk_key_str(cache_key: _CacheKey) -> str:
    auth_fp, account, _home, refs_fp = cache_key
    return f"{auth_fp}|{account}|{refs_fp}"


_STORE: SecretCache[_CacheKey] = SecretCache(_DISK_CACHE_BASENAME, key_serializer=_disk_key_str)
_CACHE = _STORE.memory  # tests flush L1 directly

_MISSING_BINARY_HINT = (
    "Install the 1Password CLI (https://developer.1password.com/docs/cli/get-started/) "
    "or set secrets.onepassword.binary_path."
)

# First matching rule wins.
_OP_ERROR_RULES = (
    (ErrorKind.TIMEOUT, ("timed out",)),
    (ErrorKind.BINARY_MISSING, ("not found on path", "not an executable", "failed to invoke")),
    (ErrorKind.AUTH_FAILED, ("unauthorized", "not signed in", "session expired",
                             "authentication", "401", "403")),
    (ErrorKind.EMPTY_VALUE, ("empty value",)),
    (ErrorKind.NETWORK, ("network", "connection", "resolve host", "dns")),
)

# Transient transport failures: the credential was never the problem, the 1Password
# service was unreachable or mid-deploy ("failed to request.DoUnencrypted", "failed to
# auth.LookupAuth", "Network:"). A real bad credential says "failed to parseToken" /
# "Validation:" instead, so it is deliberately NOT in this list.
_OP_TRANSIENT_MARKERS = (
    "failed to request.dounencrypted",
    "failed to auth.lookupauth",
    "network:",
    "connection refused",
    "connection reset",
    "timeout",
    "timed out",
    "temporarily unavailable",
    "service unavailable",
)

# How long ONE PULL may keep retrying transient failures. The whole-source wall clock
# is 120s (DEFAULT_FETCH_TIMEOUT_SECONDS), so this leaves room for the first attempt
# and the final reporting. Observed incidents failed all eight refs inside ONE SECOND
# — a burst, not a slow trickle — so a short window catches the real pattern.
_OP_PULL_RETRY_BUDGET_SECONDS = 45.0
_OP_READ_RETRY_BACKOFF_SECONDS = 2.0


# Vault/item names are user text ("GeoFence" contains "eof", "session-timeout"): drop the
# echoed reference and op's double-quoted names before matching markers or error rules.
_OP_QUOTED_NAMES = re.compile(r''''op://(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"''')
_OP_EOF = re.compile(r"\beof\b")


def _is_transient_op_error(message: str) -> bool:
    """True when an ``op read`` failure is a transport blip worth retrying.

    A genuine credential rejection ("failed to parseToken", "Validation:") is NOT
    transient: retrying it just burns the startup budget before failing the same way.
    """
    lowered = _OP_QUOTED_NAMES.sub("", message).lower()
    return bool(_OP_EOF.search(lowered)) or any(marker in lowered for marker in _OP_TRANSIENT_MARKERS)


def _classify_op_error(message: str) -> ErrorKind:
    kind = classify_cli_error(_OP_QUOTED_NAMES.sub("", message), _OP_ERROR_RULES)
    # The transport burst also says "Authentication:", which must not ask for a new token.
    if kind is not ErrorKind.TIMEOUT and _is_transient_op_error(message):
        return ErrorKind.NETWORK
    return kind


def _validate_references(references: Optional[dict[str, str]]) -> tuple[dict[str, str], list[str]]:
    """``(valid_refs, warnings)``: keep valid env names bound to stripped ``op://`` strings."""
    valid: dict[str, str] = {}
    warnings: list[str] = []
    for name, ref in (references or {}).items():
        if not is_valid_env_name(name):
            warnings.append(f"Skipping {name!r}: not a valid env-var name")
        elif not isinstance(ref, str):
            warnings.append(f"Skipping {name!r}: reference is not a string")
        elif not ref.strip().startswith("op://"):
            warnings.append(f"Skipping {name!r}: {ref!r} is not an op:// secret reference")
        else:
            valid[name] = ref.strip()
    return valid, warnings


def _auth_fingerprint(token_env: str) -> str:
    """SHA-256 prefix over everything `op` would authenticate with (token, account,
    Connect host/token, ``OP_SESSION_*``), so a new identity never sees old cached values."""
    source_env = get_source_environment()
    parts: list[str] = [f"{label}={source_env.get(var, '')}" for label, var in (
        ("token", token_env), ("account", "OP_ACCOUNT"),
        ("connect_host", "OP_CONNECT_HOST"), ("connect_token", "OP_CONNECT_TOKEN"))]
    parts += [f"{key}={source_env[key]}" for key in sorted(source_env) if key.startswith("OP_SESSION_")]
    return _fingerprint("\n".join(parts))


def _refs_fingerprint(references: dict[str, str]) -> str:
    return _fingerprint("\n".join(f"{name}={references[name]}" for name in sorted(references)))


def find_op(binary_path: str = "") -> Optional[Path]:
    """Resolve a usable ``op`` binary, or None. A pinned ``binary_path`` is used
    verbatim — pinned-but-missing returns None rather than falling back to PATH."""
    found = binary_path or shutil.which("op")
    if not found or (binary_path and not os.access(binary_path, os.X_OK)):
        return None
    return Path(found)


def _scrub(text: str) -> str:
    """Full ECMA-48 ANSI strip (so a control sequence can't hide text after a redaction marker) + trim."""
    from utils.text import strip_ansi

    return strip_ansi(text).replace("\x1b", "").strip()


def _op_child_env(token_value: str) -> dict[str, str]:
    # Shared base keeps proxy / CA-bundle vars so op works behind a corporate proxy.
    source_env = get_source_environment()
    extra = {k: v for k, v in source_env.items() if k.startswith("OP_SESSION_")}
    if token_value:
        extra["OP_SERVICE_ACCOUNT_TOKEN"] = token_value
    return build_minimal_provider_env(source_env, allow_env=_OP_ENV_ALLOWLIST, extra_env=extra)


def _run_op_read_once(op: Path, reference: str, *, account: str = "", token_value: str = "",
                      timeout: float = _OP_RUN_TIMEOUT) -> str:
    """One `op read` attempt; raises ``RuntimeError`` on any failure, including
    an exit-0 empty value (applying it would clobber a good credential with ``""``)."""
    cmd: list[str] = [str(op), "read"]
    if account:
        cmd += ["--account", account]
    cmd += ["--", reference]  # `--` so a reference can never parse as an op flag

    proc = run_cli(cmd, env=_op_child_env(token_value), timeout=timeout, label="op",
                   timeout_message=f"op read timed out after {timeout:g}s for {reference!r}", stdin=None)

    if proc.returncode != 0:
        err = _scrub(proc.stderr or "")[:200]
        if err:
            raise RuntimeError(f"op read failed for {reference!r}: {err}")
        raise RuntimeError(f"op read exited {proc.returncode} for {reference!r}")

    # Strip only op's trailing newline so intentional edge spaces survive.
    value = (proc.stdout or "").rstrip("\r\n")
    if not value.strip():
        raise RuntimeError(f"op read returned an empty value for {reference!r}")
    return value


def _run_op_read(op: Path, reference: str, *, account: str = "", token_value: str = "",
                 timeout: float = _OP_RUN_TIMEOUT) -> str:
    """Resolve one ``op://`` reference; raises ``RuntimeError`` on any failure, including
    an exit-0 empty value (applying it would clobber a good credential with ``""``)."""
    return _run_op_read_once(op, reference, account=account, token_value=token_value, timeout=timeout)


def _is_transient_pull_failure(warnings: list[str]) -> bool:
    """True when a pull failed for a TRANSPORT reason (retryable), not a bad credential.

    A rejected credential ("failed to parseToken", "Validation:") is permanent: the
    retry would fail identically, so it must not consume the retry budget.
    """
    return any(_is_transient_op_error(w) for w in warnings)


def fetch_onepassword_secrets(
    *, references: dict[str, str], account: str = "", token_env: str = _DEFAULT_TOKEN_ENV,
    binary: Optional[Path] = None, binary_path: str = "", use_cache: bool = True,
    cache_ttl_seconds: float = 300, home_path: Optional[Path] = None,
) -> tuple[dict[str, str], list[str]]:
    """Resolve ``references`` (name → ``op://…``) to ``(secrets, warnings)``.

    Raises ``RuntimeError`` only when no ``op`` binary is available; per-ref
    failures become warnings. Only a complete, error-free pull is cached, so a
    transient auth failure isn't frozen in for the whole TTL window.
    """
    valid, warnings = _validate_references(references)
    if not valid:
        return {}, warnings

    token_value = get_source_environment().get(token_env, "").strip()
    cache_key: _CacheKey = (_auth_fingerprint(token_env), account or "",
                            str(home_path) if home_path is not None else "", _refs_fingerprint(valid))

    if use_cache:
        cached = _STORE.lookup(cache_key, cache_ttl_seconds, home_path)
        if cached is not None:
            return dict(cached.secrets), warnings

    op = binary or find_op(binary_path)
    if op is None:
        raise RuntimeError("op CLI not found.  Install the 1Password CLI "
                           "(https://developer.1password.com/docs/cli/get-started/) or set "
                           "secrets.onepassword.binary_path to its absolute location.")

    # Pull-level retry. 1Password's service occasionally fails a burst of requests
    # while the credential is perfectly valid ("Network: (failed to request.DoUnencrypted)").
    # Observed incidents failed all eight refs inside ONE SECOND, so the failure is
    # CORRELATED: retrying the whole pull is both cheaper and more effective than
    # retrying each ref, and a single burst costs one pull, not eight.
    #
    # A pull that resolves NOTHING is reported as a failure by this source, so the
    # caller does not treat an outage as an empty success — but reporting is not
    # repair, and a restart is still needed unless the pull self-heals. This retry is
    # what makes it self-heal.
    #
    # The retry phase is bounded so it cannot eat the source's own 120s wall clock
    # (DEFAULT_FETCH_TIMEOUT_SECONDS), which would turn a retry into a TIMEOUT verdict.
    # Reads in a retry attempt are capped at the remaining budget, so hanging `op read`
    # calls cannot stretch that attempt past the deadline.
    deadline = time.monotonic() + _OP_PULL_RETRY_BUDGET_SECONDS
    attempt = 0
    while True:
        attempt += 1
        secrets: dict[str, str] = {}
        read_errors = 0
        attempt_warnings: list[str] = []
        retry_aborted = False
        names = sorted(valid)
        for index, name in enumerate(names):
            read_timeout = _OP_RUN_TIMEOUT
            if attempt > 1:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    # The retry deadline expired mid-pull. Report the remaining refs
                    # as unresolved rather than starting an `op read` past the budget.
                    for skipped_name in names[index:]:
                        attempt_warnings.append(
                            f"1Password retry budget exhausted before resolving {valid[skipped_name]!r}"
                        )
                    retry_aborted = True
                    break
                read_timeout = min(_OP_RUN_TIMEOUT, remaining)
            try:
                secrets[name] = _run_op_read(
                    op, valid[name], account=account, token_value=token_value, timeout=read_timeout
                )
            except RuntimeError as exc:
                attempt_warnings.append(str(exc))
                read_errors += 1

        if not read_errors and not retry_aborted:
            break
        if retry_aborted:
            warnings.extend(attempt_warnings)
            logger.warning(
                "1Password retry stopped at the %.0fs budget after %d attempt(s); continuing without secrets",
                _OP_PULL_RETRY_BUDGET_SECONDS, attempt,
            )
            break
        # Retry only a TRANSPORT failure. A rejected credential is permanent, and a
        # partial success is still usable, so neither consumes the retry budget.
        transport_failure = _is_transient_pull_failure(attempt_warnings)
        if not transport_failure or read_errors < len(valid):
            warnings.extend(attempt_warnings)
            break
        remaining = deadline - time.monotonic()
        # Do not start a retry the backoff sleep alone would consume: it would abort
        # before its first read and report only "budget exhausted" warnings, losing
        # the real transport error this attempt just produced.
        if remaining <= _OP_READ_RETRY_BACKOFF_SECONDS:
            warnings.extend(attempt_warnings)
            logger.warning(
                "1Password pull failed transiently and the %.0fs retry budget is exhausted "
                "(%d attempt(s)); continuing without secrets", _OP_PULL_RETRY_BUDGET_SECONDS, attempt,
            )
            break
        logger.warning(
            "1Password pull failed transiently (attempt %d): %s — retrying in %.1fs",
            attempt, _scrub(attempt_warnings[0])[:160], min(_OP_READ_RETRY_BACKOFF_SECONDS, remaining),
        )
        time.sleep(min(_OP_READ_RETRY_BACKOFF_SECONDS, max(remaining, 0.0)))

    if use_cache and not read_errors and secrets:
        _STORE.store(cache_key, CachedFetch(secrets=dict(secrets), fetched_at=time.time()),
                     cache_ttl_seconds, home_path)

    return secrets, warnings


def _missing_binary_error(binary_path: str) -> str:
    if binary_path:
        return f"secrets.onepassword.binary_path ({binary_path!r}) is not an executable op binary."
    return ("secrets.onepassword.enabled is true but the op CLI was not found on PATH.  Install it "
            "(https://developer.1password.com/docs/cli/get-started/) or set secrets.onepassword.binary_path.")


def skip_reason(name: str, *, token_env: str, override_existing: bool, preserve: frozenset) -> str:
    """Why ``name`` is never applied, decided before any ``op`` call; ``""`` when it would be.
    The one guard ``sync --apply`` and the ``sync`` dry-run share, so both fetch the same refs."""
    if name == token_env:
        return "token var"
    if is_launch_only_env_key(name):
        return "launch-only"
    if os.environ.get(name) and not overrides_existing(name, override_existing, preserve):
        return "already set"
    return ""


def apply_onepassword_secrets(
    *, enabled: bool, env: Optional[dict[str, str]] = None, account: str = "",
    service_account_token_env: str = _DEFAULT_TOKEN_ENV, binary_path: str = "",
    override_existing: bool = True, cache_ttl_seconds: float = 300, home_path: Optional[Path] = None,
    preserve: frozenset = frozenset(),
) -> FetchResult:
    """Resolve configured ``op://`` references and set them on ``os.environ``
    (``hermes secrets onepassword sync --apply``). Never raises. Refs already
    satisfied by the env (``override_existing`` false, or the name in ``preserve``,
    ``secrets.preserve_existing``) and the token var
    are skipped *before* fetching, so ``op`` never runs for a discarded value."""
    result = FetchResult()
    if not enabled:
        return result

    valid, warnings = _validate_references(env)
    result.warnings.extend(warnings)

    def _guarded(name: str) -> bool:
        return bool(skip_reason(name, token_env=service_account_token_env,
                                override_existing=override_existing, preserve=preserve))

    result.skipped.extend(n for n in valid if _guarded(n))
    refs_to_fetch = {n: ref for n, ref in valid.items() if not _guarded(n)}
    if not refs_to_fetch:
        return result

    binary = find_op(binary_path)
    result.binary_path = binary
    if binary is None:
        result.error = _missing_binary_error(binary_path)
        return result

    try:
        secrets, fetch_warnings = fetch_onepassword_secrets(
            references=refs_to_fetch, account=account, token_env=service_account_token_env,
            binary=binary, cache_ttl_seconds=cache_ttl_seconds, home_path=home_path)
    except RuntimeError as exc:
        result.error = str(exc)
        return result

    result.secrets = secrets
    result.warnings.extend(fetch_warnings)
    for name, value in secrets.items():
        if _guarded(name):  # defensive re-check: keys should already be ⊆ refs_to_fetch
            if name not in result.skipped:
                result.skipped.append(name)
            continue
        os.environ[name] = value
        result.applied.append(name)
    return result


class OnePasswordSource(SecretSource):
    """1Password as a registered **mapped** source (explicit per-var bindings, so
    its claims outrank bulk sources on contested vars)."""

    name = "onepassword"
    label = "1Password"
    shape = "mapped"
    scheme = "op"
    token_env_key = "service_account_token_env"
    default_token_env = _DEFAULT_TOKEN_ENV
    # override_existing defaults True: an explicit VAR→op:// binding is the
    # strongest user intent; a stale .env line must not silently defeat it.
    override_existing_default = True
    _AUTH_HINT = ("Run `hermes secrets onepassword token` to paste a fresh service-account token "
                  "({token_env}), or `op signin` for an interactive session.")
    remediation_hints = {ErrorKind.AUTH_FAILED: _AUTH_HINT, ErrorKind.AUTH_EXPIRED: _AUTH_HINT,
                         ErrorKind.BINARY_MISSING: _MISSING_BINARY_HINT}

    def config_schema(self) -> dict:
        return {
            "enabled": {"description": "Master switch", "default": False},
            "env": {"description": "Map of ENV_VAR -> op://vault/item/field reference", "default": {}},
            "account": {"description": "op --account shorthand (empty = default account)", "default": ""},
            "service_account_token_env": {"description": "Env var holding the service-account token "
                                                         "(unset = desktop/interactive session)",
                                          "default": _DEFAULT_TOKEN_ENV},
            "binary_path": {"description": "Pin the op binary (empty = resolve via PATH)", "default": ""},
            "cache_ttl_seconds": {"description": "Disk+memory cache TTL; 0 disables", "default": 300},
            "override_existing": {"description": "Resolved values overwrite .env/shell values", "default": True},
        }

    def fetch(self, cfg: dict, home_path: Path) -> FetchResult:
        cfg = cfg if isinstance(cfg, dict) else {}
        result = FetchResult()

        env_map = cfg.get("env")
        valid, warnings = _validate_references(env_map if isinstance(env_map, dict) else None)
        result.warnings.extend(warnings)
        if not valid:
            if not warnings:
                result.fail("secrets.onepassword.enabled is true but the env: map is "
                            "empty.  Add ENV_VAR: op://vault/item/field entries.", ErrorKind.NOT_CONFIGURED)
            return result

        binary_path = str(cfg.get("binary_path") or "")
        binary = find_op(binary_path)
        result.binary_path = binary
        if binary is None:
            return result.fail(_missing_binary_error(binary_path), ErrorKind.BINARY_MISSING)

        try:
            secrets, fetch_warnings = fetch_onepassword_secrets(
                references=valid, account=str(cfg.get("account") or ""), token_env=self.token_env(cfg),
                binary=binary, cache_ttl_seconds=coerce_float(cfg.get("cache_ttl_seconds", 300), 300.0),
                home_path=home_path)
        except RuntimeError as exc:
            return result.fail(str(exc), _classify_op_error(str(exc)))

        result.secrets = secrets
        result.warnings.extend(fetch_warnings)
        # A pull that resolved nothing is a failure, not an empty success: a per-ref `op read`
        # error is only a warning, so a total outage reported ok=True with zero secrets.
        # A partial failure stays ok=True: the resolved refs are usable.
        if fetch_warnings and not secrets:
            return result.fail(fetch_warnings[0], _classify_op_error(fetch_warnings[0]))
        return result


def clear_caches(home_path: Optional[Path] = None) -> None:
    """Drop in-process AND disk caches (after a token rotation, so the next
    startup resolves fresh instead of serving values cached under the old token)."""
    _STORE.clear(home_path)


_reset_cache_for_tests = clear_caches
