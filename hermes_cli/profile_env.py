"""Facts about a profile's environment that the env loader and the secret scope both need.

It imports neither ``hermes_cli.env_loader`` nor ``agent.secret_scope``: both import it. It lives
under ``hermes_cli`` because importing anything under ``agent`` runs ``agent/__init__``, which
preloads jiter, and the env loader imports without the ``agent`` package.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import hermes_constants
from hermes_cli import dotenv_parser as _dotenv_parser
from hermes_cli import profiles_run_elsewhere
from home_retirement import per_home


# Genuinely-global env vars: process/deployment settings, NOT profile secrets.
# They keep reading os.environ even in multiplex mode (routing them through the
# fail-closed path would wrongly crash). Keep this tight — when in doubt a
# value is a profile secret. Membership is exact name OR prefix.
_GLOBAL_ENV_EXACT = frozenset({
    # Hermes runtime / deployment
    "HERMES_HOME", "HERMES_PROFILE", "HERMES_GATEWAY_LOCK_DIR",
    "HERMES_MAX_ITERATIONS", "HERMES_API_TIMEOUT",
    "HERMES_REDACT_SECRETS", "HERMES_NOUS_TIMEOUT_SECONDS",
    "_HERMES_GATEWAY",
    # Managed-scope bootstrap: launch-only (see hermes_constants.LAUNCH_ONLY_ENV_KEYS) —
    # every process must resolve the SAME directory or a routed child silently loses
    # administrator policy, so it is never residue and never profile-scoped (#135200).
    "HERMES_MANAGED_DIR",
    # OS / interpreter
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "TZ", "PWD", "SHELL", "TMPDIR",
    "VIRTUAL_ENV", "PYTHONPATH", "SSL_CERT_FILE",
    # Kanban paths (per-board, not per-profile-secret)
    "HERMES_KANBAN_DB", "HERMES_KANBAN_WORKSPACES_ROOT", "HERMES_KANBAN_BOARD",
    # API-server LISTENER settings — deployment config (compose/systemd env),
    # which the scoped runner reload must keep seeing or containers silently
    # lose the api_server platform. API_SERVER_KEY is a credential: NOT here.
    # See #64674, #69379.
    "API_SERVER_ENABLED", "API_SERVER_HOST", "API_SERVER_PORT",
    "API_SERVER_CORS_ORIGINS",
    # Relay-connector ROUTING stamps injected by managed deploys. Every reader
    # (gateway.config, relay_url()/registration/self-provision) must resolve
    # the SAME value or the adapter registers while the platform is absent
    # from config. GATEWAY_RELAY_SECRET/_ID/_DELIVERY_KEY and IDP_* are auth
    # material and deliberately stay profile-scoped.
    "GATEWAY_RELAY_URL", "GATEWAY_RELAY_ENDPOINT",
    "GATEWAY_RELAY_ALLOW_DIRECT_PLATFORMS",
    "GATEWAY_RELAY_PLATFORMS", "GATEWAY_RELAY_BOT_IDS",
    "GATEWAY_RELAY_ROUTE_KEYS", "GATEWAY_RELAY_INSTANCE_ID",
    "GATEWAY_RELAY_WAKE_URL", "GATEWAY_RELAY_DISPLAY_NAME",
})
_GLOBAL_ENV_PREFIXES = (
    "HERMES_KANBAN_",
    "HERMES_TELEGRAM_",   # tuning knobs (batch delays, fallback toggles) — NOT the token
    "TERMINAL_",          # terminal/sandbox backend settings
)
# A credential-shaped name under these two prefixes is a profile's secret, not a tuning knob, whoever
# coined it (``TELEGRAM_BOT_TOKEN=${HERMES_TELEGRAM_TOKEN}``). ``TERMINAL_`` is left out: its ``*_KEY``
# names are settings (``TERMINAL_SSH_KEY`` is a path) that ``terminal_backends.terminal_scope`` scopes.
_KNOB_PREFIXES = ("HERMES_KANBAN_", "HERMES_TELEGRAM_")
_CREDENTIAL_SUFFIXES = ("_TOKEN", "_KEY", "_SECRET", "_PASSWORD")


def _is_credential_under_knob_prefix(name: str) -> bool:
    return name.startswith(_KNOB_PREFIXES) and name.endswith(_CREDENTIAL_SUFFIXES)


def is_global_env(name: str) -> bool:
    """True for genuinely process-global (non-profile-secret) env vars."""
    # is_launch_only_env_key case-folds: Windows env names (#135200).
    return (name in _GLOBAL_ENV_EXACT
            or (name.startswith(_GLOBAL_ENV_PREFIXES) and not _is_credential_under_knob_prefix(name))
            or hermes_constants.is_launch_only_env_key(name))


def is_process_home(hermes_home: Path) -> bool:
    """Is *hermes_home* the profile this process serves as its own? Same launch-home identity as
    ``serves_routed_profile()``: a host that mirrors a served profile into ``HERMES_HOME`` would
    otherwise seed the launch profile's bridged allow-all grant into that profile's scope.
    Both sides compare through ``hermes_home_key`` (the resolved-key cache the registry overlays
    and MCP trust already key on), not a raw ``Path.resolve()`` per call: this runs on the gateway
    event loop for every admitted turn, and Windows watchdog dumps caught that resolve stalling it
    (#145022). That key is the directory this process first opened the name as, for its whole life:
    nothing resets it at runtime, and a home whose name now leads elsewhere is refused for plugin code
    until a restart (``plugin_isolation.home_moved_refusal``)."""
    try:
        own = hermes_constants.get_routing_process_hermes_home()
        return hermes_constants.hermes_home_key(hermes_home) == hermes_constants.hermes_home_key(own)
    except OSError:
        return False


# Per-path memo of parsed ``.env`` files. ``build_profile_secret_scope()`` runs on every gateway
# turn, cron fire, MCP/browser adoption and housekeeping drain, and each call used to re-read and
# re-parse the whole file.
#
# FRESHNESS: every call still OPENS and READS the file (a few hundred bytes) and keys on its exact
# bytes; only the decode + parse is skipped. A stat identity is not enough: a kernel that stamps
# mtime/ctime from the coarse (jiffy) clock leaves (mtime, size, inode, ctime) unchanged across an
# in-place same-size rewrite inside one tick, and ``/reload`` then served the old value (CI run
# 39146191939). The open keeps close-to-open revalidation on NFS, and a vanished/unreadable file
# fails the open and is never cached (a transient EACCES must not become "this profile has no
# secrets"). ``invalidate_env_file_cache()`` is the explicit knob; ``hermes_cli.config.
# invalidate_env_cache()`` calls it for Hermes's own .env writers.
# Decoding and tokenizing belong to ``hermes_cli.dotenv_parser``; this module keeps only the cache.

_ENV_FILE_CACHE_LOCK = threading.Lock()
_ENV_FILE_CACHE: OrderedDict[str, tuple[bytes, dict[str, str]]] = per_home(OrderedDict(), _ENV_FILE_CACHE_LOCK)
_ENV_FILE_CACHE_MAX = 64  # one entry per profile home in practice
# Bumped by every invalidation: a scope prepared before a Hermes ``.env`` write is stale after it.
_ENV_FILE_GENERATION = 0


def global_env_snapshot(home: Optional[Path] = None) -> dict[str, str]:
    """Process-global environment variables safe for a routed/satellite profile's ``${VAR}`` lookup."""
    snap = {k: v for k, v in os.environ.items() if is_global_env(k)}
    if home is not None:
        snap["HERMES_HOME"] = str(home)
    return snap


def env_file_generation() -> int:
    """How many times a ``.env`` writer invalidated the memo (``invalidate_env_file_cache``)."""
    return _ENV_FILE_GENERATION


def invalidate_env_file_cache(env_path: Optional[Path] = None) -> None:
    """Drop one path from the ``load_env_file()`` memo, or all of them."""
    global _ENV_FILE_GENERATION
    with _ENV_FILE_CACHE_LOCK:
        _ENV_FILE_GENERATION += 1
        if env_path is None:
            _ENV_FILE_CACHE.clear()
        else:
            _ENV_FILE_CACHE.pop(str(env_path), None)


def _parse_env_text(text: str) -> dict[str, str]:
    """Tokenize already-read ``.env`` text with the loader's own tokenizer. See :func:`load_env_file`."""
    return {name: value for name, value in _dotenv_parser.parse_dotenv_text(text) if value is not None}


def load_env_file(env_path: Path, *, for_overwrite_check: bool = False) -> dict[str, str]:
    """THE ``.env`` tokenizer: every reader (profile scope, ``hermes_cli.config.load_env``, the dashboard
    scrub, skill secret capture, managed .env, setup prompts) parses through here so no two boundaries
    disagree on which keys/values a file defines. Dict only — never touches ``os.environ``. The text is
    tokenized by ``dotenv_parser.parse_dotenv_text``, the parser ``load_hermes_dotenv`` publishes through:
    ``export`` prefix, ``#`` comments and quoted or multi-line values read the same in both. ``${VAR}``
    templates stay literal here; ``build_profile_secret_scope`` resolves them. A BOM is stripped so it
    doesn't prefix the first key. Invalid UTF-8 decodes as latin-1, exactly like
    ``env_loader._load_dotenv_with_fallback`` installs it into ``os.environ``. Absent/unreadable → ``{}``.

    A file in the home of a profile a plugin runs elsewhere (``hermes_cli.profiles_run_elsewhere``) also
    reads as ``{}`` and is not opened: that backend writes the file, so no reader on this host takes a
    value from it. Hermes's own ``.env`` writers do not read through here and still write it.
    *for_overwrite_check* is for a writer that asks what a file holds before it replaces the file: it
    reads a marked home's file too, because "not read here" must not pass for "holds nothing".

    Memoised per path on the file's exact bytes (see the cache comment above). Always
    returns a fresh dict, so a caller may change what it gets back.
    """
    key = str(env_path)
    from hermes_cli.secret_snapshot import _ENV_FILE_BATCH
    batch = _ENV_FILE_BATCH.get()
    if batch is not None:
        bkey = (key, for_overwrite_check)
        hit = batch.get(bkey)
        if hit is not None:
            return dict(hit)
    if not for_overwrite_check and profiles_run_elsewhere.home_runs_elsewhere(Path(env_path).parent):
        if batch is not None:
            batch[(key, for_overwrite_check)] = {}
        return {}
    try:
        with open(env_path, "rb") as handle:
            raw = handle.read()
    except OSError:
        with _ENV_FILE_CACHE_LOCK:
            _ENV_FILE_CACHE.pop(key, None)
        if batch is not None:
            batch[(key, for_overwrite_check)] = {}
        return {}

    with _ENV_FILE_CACHE_LOCK:
        cached = _ENV_FILE_CACHE.get(key)
        if cached is not None and cached[0] == raw:
            _ENV_FILE_CACHE.move_to_end(key)
            if batch is not None:
                batch[(key, for_overwrite_check)] = cached[1]
            return dict(cached[1])
    secrets = _parse_env_text(_dotenv_parser.decode_dotenv_bytes(raw))
    with _ENV_FILE_CACHE_LOCK:
        _ENV_FILE_CACHE[key] = (raw, dict(secrets))
        _ENV_FILE_CACHE.move_to_end(key)
        while len(_ENV_FILE_CACHE) > _ENV_FILE_CACHE_MAX:
            _ENV_FILE_CACHE.popitem(last=False)
    if batch is not None:
        batch[(key, for_overwrite_check)] = dict(secrets)
    return secrets
