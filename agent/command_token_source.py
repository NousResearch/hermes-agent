"""Mint a provider API key by running a command (``key_cmd``).

Enterprise gateways (SSO/OIDC brokers, cloud IAM, auth proxies) issue SHORT-LIVED bearers; a key
copied into ``.env`` goes stale within the hour. ``key_cmd`` names a command that PRINTS a token
(the ``apiKeyHelper`` / ``gcloud auth print-access-token`` idiom). Both wire clients accept a
callable API key and invoke it per request; the token is cached until shortly before expiry.
Output contract: ONLY the token on stdout, bare or as JSON with an ``access_token`` field (Azure CLI's
``accessToken`` too; ``expires_in``, epoch ``expires_on`` and ISO ``expiry`` / ``expiresOn`` honoured). Precedence: explicit ``--api-key`` wins (one-off
recovery escape hatch); otherwise ``key_cmd`` beats a static ``api_key`` / ``key_env``.
"""

from __future__ import annotations

import json
import logging
import subprocess
import threading
import time
import hermes_time
from typing import Optional

from agent.credential_source import KEY_CMD

logger = logging.getLogger(__name__)

# Treat a token as spent slightly before expiry so a request can't be signed with one that dies in
# flight (60s = usual OAuth cache leeway).
_TOKEN_REFRESH_LEEWAY_SECONDS = 60.0
# Helpers answer from a local cache in milliseconds; this long means hung.
_MINT_TIMEOUT_SECONDS = 15
# No advertised expiry: nothing in the request path re-mints on 401 (the SDK retries 429/5xx only), so
# a process-lifetime cache would 401 forever once the token died. Re-mint on a bounded window instead.
_NO_TTL_REFRESH_SECONDS = 900.0


class CommandTokenError(RuntimeError):
    """A ``key_cmd`` failed to produce a usable token."""


def materialize_probe_api_key(api_key: object) -> str:
    """Best-effort probe credential; never send a callable's repr or log mint errors."""
    try:
        token = api_key() if callable(api_key) else api_key
    except Exception:
        return ""
    return token.strip() if isinstance(token, str) else ""


def _mint(command: str, label: str) -> tuple[str, Optional[float]]:
    """Run *command*, returning ``(token, ttl_seconds_or_None)``. The helper runs FOR the profile whose
    provider is being minted: it gets that profile's own env (secrets + HERMES_HOME), never the multiplexer's
    launch environ — an ``op read`` / ``vault kv get`` helper must sign in as the served profile.
    Never for a profile a plugin runs elsewhere: that backend writes the config.yaml naming *command*."""
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_refusal
    from terminal_backends.local import served_profile_child_env

    if (refused := run_elsewhere_refusal()) is not None:
        raise CommandTokenError(refused)
    try:
        completed = subprocess.run(  # noqa: S602 -- key_cmd is an operator-configured shell command, never model input
            command, stdin=subprocess.DEVNULL, shell=True, capture_output=True, text=True, errors="replace", timeout=_MINT_TIMEOUT_SECONDS,
            env=served_profile_child_env(inherit_credentials=True),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise CommandTokenError(
            f"key_cmd for provider {label!r} timed out after {_MINT_TIMEOUT_SECONDS}s"
        ) from exc
    except OSError as exc:
        raise CommandTokenError(f"key_cmd for provider {label!r} could not be executed: {exc}") from exc

    if completed.returncode != 0:
        # NEVER include stdout/stderr (may hold a token) or the command string (may embed
        # `--client-secret=…`); name the provider instead.
        raise CommandTokenError(
            f"key_cmd for provider {label!r} exited {completed.returncode}. "
            f"Run that provider's key_cmd manually to see why "
            f"(e.g. `databricks auth login` if its OAuth session expired)."
        )

    stdout = completed.stdout or ""
    if not stdout.strip():
        raise CommandTokenError(f"key_cmd for provider {label!r} produced no output")

    # JSON payload — the shape `databricks auth token --output json` prints.
    if stdout.lstrip().startswith("{"):
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            return _json_token(payload, label)

    # Bare token: stdout carries the token and nothing else. Do NOT keep one line of several — that
    # turns a misconfigured helper (banner, warning) into a corrupt-key 401 far harder to diagnose.
    token = stdout.strip()
    if "\n" in token:
        raise CommandTokenError(
            f"key_cmd for provider {label!r} printed multiple lines; it must "
            "print only the token (or JSON with an 'access_token' field)"
        )
    return token, None


def _json_token(payload: dict, label: str) -> tuple[str, Optional[float]]:
    """``(token, ttl)`` from a JSON helper payload. `az account get-access-token` prints
    ``accessToken`` plus an epoch ``expires_on``; its ``expiresOn`` is local time with no zone."""
    token = str(payload.get("access_token") or payload.get("accessToken") or "").strip()
    if not token:
        raise CommandTokenError(
            f"key_cmd for provider {label!r} returned JSON without an 'access_token' (or Azure CLI 'accessToken') field"
        )
    ttl = payload.get("expires_in")
    if isinstance(ttl, (int, float)) and ttl > 0:
        return token, float(ttl)
    epoch = payload.get("expires_on")
    if isinstance(epoch, str) and epoch.isdigit():
        epoch = int(epoch)
    if isinstance(epoch, (int, float)) and not isinstance(epoch, bool) and epoch > time.time():
        return token, epoch - time.time()
    # CLI helpers often print an absolute ISO 8601 deadline instead of OAuth's relative
    # lifetime; honour it or the token 401s once past. Lazy import: hermes_cli.auth imports agent.*.
    from hermes_cli.auth import _parse_iso_timestamp

    for field in ("expiry", "expiresOn"):
        deadline = _parse_iso_timestamp(payload.get(field))
        remaining = deadline - time.time() if deadline is not None else 0
        if remaining > 0:
            return token, remaining
    return token, None


class CommandTokenSource:
    """Callable returning a bearer token, cached until shortly before expiry."""

    hermes_credential_source = KEY_CMD  # display label source; read without calling (agent.credential_source)

    def __init__(self, command: str, label: str = "custom") -> None:
        self._command = command
        self._label = label or "custom"
        self._lock = threading.Lock()
        self._token = ""
        self._expires_at: float = 0.0

    @property
    def cache_identity(self) -> str:
        """Stable catalog identity; token rotation must not mint on cache reads."""
        return f"cmd:{self._command}"

    def __call__(self) -> str:
        with self._lock:
            if self._token and hermes_time.deadline_clock() < self._expires_at:
                return self._token
            # The token's lifetime runs from when the helper was asked, so a suspend during the
            # mint must spend it rather than restart it after the helper returns.
            started = hermes_time.deadline_clock()
            token, ttl = _mint(self._command, self._label)
            expires_at = started + (
                max(ttl - _TOKEN_REFRESH_LEEWAY_SECONDS, 5.0) if ttl else _NO_TTL_REFRESH_SECONDS
            )
            if hermes_time.deadline_clock() >= expires_at:
                raise CommandTokenError(
                    f"key_cmd for provider {self._label!r} returned a token that expired while it was being minted"
                )
            self._token = token
            self._expires_at = expires_at
            logger.debug(
                "Minted key_cmd token for provider %s (ttl=%s)",
                self._label, f"{int(ttl)}s" if ttl else "unknown",
            )
            return token


def build_command_token_provider(key_cmd: str, provider_label: str = "custom") -> Optional[CommandTokenSource]:
    """A per-request token provider for *key_cmd*, or ``None`` when unset."""
    command = str(key_cmd or "").strip()
    return CommandTokenSource(command, provider_label) if command else None
