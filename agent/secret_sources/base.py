"""Secret-source contract: the ABC every secret backend implements.

A *secret source* resolves credentials from an external secret manager into
env-var-shaped values at process startup, AFTER ``~/.hermes/.env`` has loaded
and BEFORE the rest of Hermes reads ``os.environ``. The contract is deliberately
narrow: read-only; startup-time and synchronous (one ``fetch()`` per process per
HERMES_HOME, under a registry-enforced wall-clock timeout, no background
refreshers); never raises, never prompts (errors go in ``FetchResult.error``
with an :class:`ErrorKind`; interactive auth belongs in the CLI ``setup`` flow);
sources fetch, the orchestrator (``registry.apply_all``) applies.

``SECRET_SOURCE_API_VERSION`` gates plugin compatibility: additive optional
hooks with defaults do NOT bump it; required-signature changes do.
"""

from __future__ import annotations

import os
import re
import subprocess
from abc import ABC, abstractmethod
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, MutableMapping, Optional, Sequence, Tuple

SECRET_SOURCE_API_VERSION = 1

# Generous: a first run may include a one-time CLI auto-install (bws download).
DEFAULT_FETCH_TIMEOUT_SECONDS = 120.0
DEFAULT_CLI_TIMEOUT_SECONDS = 30.0

_SOURCE_ENVIRONMENT: ContextVar[Optional[MutableMapping[str, str]]]
_SOURCE_ENVIRONMENT = ContextVar("hermes_secret_source_environment", default=None)


def set_source_environment(environ: MutableMapping[str, str]) -> Token:
    """Install a per-fetch environment view without changing ``os.environ``."""
    return _SOURCE_ENVIRONMENT.set(environ)


def reset_source_environment(token: Token) -> None:
    _SOURCE_ENVIRONMENT.reset(token)


def get_source_environment() -> MutableMapping[str, str]:
    """Return the active per-fetch environment, or the process environment."""
    environ = _SOURCE_ENVIRONMENT.get()
    return environ if environ is not None else os.environ


def source_child_env() -> dict[str, str]:
    """Environment for a helper child that legitimately needs the caller's env:
    full process env (minus the terminal blocklist) in single-profile startup;
    ONLY the per-fetch view under multiplex, so no sibling profile's secrets leak."""
    source_env = get_source_environment()
    if source_env is os.environ:
        from terminal_backends.local import build_subprocess_env

        return build_subprocess_env(scrub_secrets=False, inherit_profile_home=False)
    return dict(source_env)


class ErrorKind(str, Enum):
    """Failure taxonomy for :class:`FetchResult.error`; lets the orchestrator apply
    kind-dependent policy once (stale-cache fallback on NETWORK/TIMEOUT/RATE_LIMITED, never AUTH_FAILED)."""

    NOT_CONFIGURED = "not_configured"    # enabled but missing token/project/map
    BINARY_MISSING = "binary_missing"    # helper CLI not found / not installed
    AUTH_FAILED = "auth_failed"          # bad credentials
    AUTH_EXPIRED = "auth_expired"        # credentials were valid, aren't now
    REF_INVALID = "ref_invalid"          # a secret reference failed validation
    NETWORK = "network"                  # transport-level failure
    EMPTY_VALUE = "empty_value"          # backend returned nothing for a ref
    TIMEOUT = "timeout"                  # fetch exceeded its wall-clock budget
    RATE_LIMITED = "rate_limited"        # server throttled the request (429)
    INTERNAL = "internal"                # anything else (bug, unexpected shape)


# Ordered (kind, substrings) rules for mapping CLI failure text onto ErrorKind;
# first rule whose substring appears (case-insensitive) wins.
ErrorRules = Sequence[tuple[ErrorKind, Sequence[str]]]


def classify_cli_error(message: str, rules: ErrorRules) -> ErrorKind:
    """Best-effort mapping of helper-CLI failure text onto the taxonomy."""
    lowered = message.lower()
    for kind, tokens in rules:
        if any(tok in lowered for tok in tokens):
            return kind
    return ErrorKind.INTERNAL


def coerce_float(value: Any, default: float) -> float:
    """``float(value)`` with ``default`` for malformed config values."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class FetchResult:
    """Outcome of one source's fetch. ``secrets`` is what the source *would*
    contribute; ``applied``/``skipped`` serve the legacy fetch-and-apply entry
    points and stay empty in ``fetch()``."""

    secrets: dict[str, str] = field(default_factory=dict)
    applied: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None
    error_kind: Optional[ErrorKind] = None
    # Helper binary used (CLI-driven sources); surfaced by status commands.
    binary_path: Optional[Path] = None

    @property
    def ok(self) -> bool:
        """Whether the fetch finished without an error."""
        return self.error is None

    def fail(self, error: str, kind: ErrorKind) -> FetchResult:
        """Record an error and return this result."""
        self.error, self.error_kind = error, kind
        return self


_GENERIC_REMEDIATION = {
    ErrorKind.NOT_CONFIGURED: "Run `hermes secrets {name} setup` to finish configuration.",
    ErrorKind.BINARY_MISSING: "Run `hermes secrets {name} setup` to install the helper CLI.",
    ErrorKind.AUTH_FAILED: "Credentials rejected — run `hermes secrets {name} setup` to re-authenticate.",
    ErrorKind.AUTH_EXPIRED: "Credentials expired — run `hermes secrets {name} setup` to re-authenticate.",
    ErrorKind.NETWORK: "Network problem reaching the secrets backend — check connectivity and retry.",
    ErrorKind.TIMEOUT: "Backend was slow — raise secrets.{name}.timeout_seconds if this recurs.",
    ErrorKind.RATE_LIMITED: "Backend rate-limited the fetch — stagger restarts of profiles sharing one account.",
}


class SecretSource(ABC):
    """One external secret backend. Subclasses set attributes + ``fetch``.

    ``name``: config-section key under ``secrets:`` (``[a-z0-9_]+``) and the
    provenance label. ``shape``: ``"mapped"`` (user binds env-var names to refs)
    or ``"bulk"`` (backend injects whole projects); mapped beats bulk because an
    explicit binding is stronger intent. ``scheme``: URI scheme this source owns
    for refs, unique across sources. ``token_env_key`` / ``default_token_env``:
    config key naming the bootstrap-auth env var and its default; drives
    :meth:`protected_env_vars` so a vault holding its own access token can't
    clobber the credential used to reach it. ``remediation_hints``: per-kind
    overrides of the generic remediation text (``{name}`` / ``{token_env}``).
    """

    api_version: int = SECRET_SOURCE_API_VERSION
    name: str = ""
    label: str = ""
    shape: str = "mapped"  # "mapped" | "bulk"
    scheme: Optional[str] = None
    token_env_key: Optional[str] = None
    default_token_env: str = ""
    override_existing_default: bool = False
    remediation_hints: dict[ErrorKind, str] = {}

    @abstractmethod
    def fetch(self, cfg: dict, home_path: Path) -> FetchResult:
        """Resolve this source's secrets. MUST NOT raise or prompt; ``cfg`` is the
        raw ``secrets.<name>`` section and may be malformed."""

    def is_enabled(self, cfg: dict) -> bool:
        """Whether the source's config section turns it on."""
        return bool(isinstance(cfg, dict) and cfg.get("enabled"))

    def override_existing(self, cfg: dict) -> bool:
        """May this source overwrite vars .env / the shell already set? Never extends
        to vars claimed by another source (a config error the orchestrator warns about)."""
        return bool(isinstance(cfg, dict)
                    and cfg.get("override_existing", self.override_existing_default))

    def token_env(self, cfg: dict) -> str:
        """Name of the env var holding this source's bootstrap credential."""
        if isinstance(cfg, dict) and self.token_env_key:
            return str(cfg.get(self.token_env_key) or self.default_token_env)
        return self.default_token_env

    def protected_env_vars(self, cfg: dict) -> frozenset[str]:
        """Env vars the orchestrator must never let ANY source overwrite."""
        return frozenset({self.token_env(cfg)}) if self.token_env_key else frozenset()

    def fetch_timeout_seconds(self, cfg: dict) -> float:
        """Wall-clock budget the orchestrator enforces around fetch()."""
        val = coerce_float((cfg or {}).get("timeout_seconds", DEFAULT_FETCH_TIMEOUT_SECONDS),
                           DEFAULT_FETCH_TIMEOUT_SECONDS)
        return val if val > 0 else DEFAULT_FETCH_TIMEOUT_SECONDS

    def config_schema(self) -> dict:
        """Informational ``{key: {"description": str, "default": Any}}`` for setup UIs."""
        return {}

    def remediation(self, kind: Optional[ErrorKind], cfg: dict) -> str:
        """One-line actionable next step for a failed fetch (pure); "" suppresses the hint."""
        if kind is None:
            return ""
        template = self.remediation_hints.get(kind) or _GENERIC_REMEDIATION.get(kind, "")
        return template.format(name=self.name, token_env=self.token_env(cfg))


# --- Shared helpers — use these instead of hand-rolling per backend ---------

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

# Deliberately NOT utils.text.strip_ansi: the optional terminator here
# also strips *unterminated* OSC sequences (a CLI killed mid-write), which
# strip_ansi leaves untouched.
_ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?)")


def is_valid_env_name(name: str) -> bool:
    """True when ``name`` is a legal environment-variable name."""
    return bool(name) and bool(_ENV_NAME_RE.fullmatch(name))


def scrub_ansi(text: str) -> str:
    """Strip ANSI escape sequences (whole CSI/OSC sequences, not just ESC)."""
    return _ANSI_RE.sub("", text or "")


def run_cli(argv: Sequence[str], *, env: dict[str, str], timeout: float, label: str,
            timeout_message: str, stdin: Any = subprocess.DEVNULL) -> subprocess.CompletedProcess:
    """``subprocess.run`` an argv list (never a shell), capturing utf-8 text; timeout
    and spawn failure become ``RuntimeError``. Callers own returncode interpretation."""
    try:
        return subprocess.run(
            list(argv), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, stdin=stdin,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(timeout_message) from exc
    except OSError as exc:
        raise RuntimeError(f"failed to invoke {label}: {exc}") from exc


# What a vault helper CLI needs from the parent: process location, locale, and
# the standard proxy/TLS settings. Never a broad *_TOKEN/*_API_KEY pattern; each
# caller adds its own auth names explicitly so the contract stays reviewable.
# DBUS_SESSION_BUS_ADDRESS rides along for the Go CLIs (op, bws); the builder
# below defaults it so they never autolaunch an orphan session bus.
_PROVIDER_ENV_BASE = (
    "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "SystemRoot", "APPDATA", "LOCALAPPDATA",
    "TMPDIR", "TMP", "TEMP", "LANG", "LC_ALL", "LC_CTYPE",
    "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_RUNTIME_DIR",
    "HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY", "NO_PROXY",
    "https_proxy", "http_proxy", "all_proxy", "no_proxy",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    "DBUS_SESSION_BUS_ADDRESS",
)

# A Go vault CLI (op, bws) links godbus, whose session-bus autolaunch forks a
# dbus-launch nobody reaps: one orphan dbus-daemon per CLI call in headless
# runs, each pinning an inotify instance until the uid limit starves the whole
# process family. An address that never exists turns the autolaunch off; a real
# parent address (a desktop session) is passed through unchanged.
DEAD_DBUS_SESSION_BUS_ADDRESS = "unix:path=/nonexistent"


def apply_dbus_session_bus_default(env: MutableMapping[str, str]) -> None:
    """Default the child's session-bus address so a Go CLI never autolaunches one."""
    if not (env.get("DBUS_SESSION_BUS_ADDRESS") or "").strip():
        env["DBUS_SESSION_BUS_ADDRESS"] = DEAD_DBUS_SESSION_BUS_ADDRESS


def build_minimal_provider_env(source_env: Optional[Mapping[str, str]] = None, *,
                               allow_env: Sequence[str] = (),
                               extra_env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Allowlisted env for a vault helper CLI child (never the full post-dotenv
    ``os.environ``, which holds every provider credential). ``source_env``
    defaults to the active per-fetch view so multiplex fetches stay profile-local.
    A missing/empty ``DBUS_SESSION_BUS_ADDRESS`` becomes a dead address so Go
    CLIs (op, bws) never autolaunch an orphan session bus."""
    source = source_env if source_env is not None else get_source_environment()
    env = {k: source[k] for k in (*_PROVIDER_ENV_BASE, *allow_env) if k in source}
    if extra_env:
        env.update(extra_env)
    apply_dbus_session_bus_default(env)
    env["NO_COLOR"] = "1"
    return env


def run_secret_cli(argv: Sequence[str], *, allow_env: Sequence[str] = (), extra_env: Optional[dict[str, str]] = None,
                   timeout: float = DEFAULT_CLI_TIMEOUT_SECONDS) -> subprocess.CompletedProcess:
    """Run a secret-manager helper CLI with a minimal, allowlisted env (never the
    full post-dotenv ``os.environ``): PATH/HOME/locale basics plus ``allow_env``
    and ``extra_env``. ``NO_COLOR=1`` + ANSI-scrubbed stderr; stdin is /dev/null so
    a prompting helper fails fast. Pass user refs AFTER a ``--`` terminator."""
    env = build_minimal_provider_env(os.environ, allow_env=allow_env, extra_env=extra_env)
    if "PATH" in env:  # a plugin's manager CLI may be an npm launcher too (``bw.cmd``)
        from pm.user_facing import user_cli_path
        env["PATH"] = user_cli_path(env["PATH"])

    name = Path(str(argv[0])).name
    proc = run_cli(argv, env=env, timeout=timeout, label=name,
                   timeout_message=f"{name} timed out after {timeout:.0f}s")
    proc.stdout = proc.stdout or ""
    proc.stderr = scrub_ansi(proc.stderr or "")
    return proc
