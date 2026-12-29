"""Classic-CLI config loading: prefill messages, reasoning/service-tier parsing, terminal env mirroring, ``load_config()`` plus the CLI's own defaults, and the logging/display bootstrap.

Split out of ``cli.py``; ``cli`` re-exports every public name and moved bodies late-bind
cli-level names through ``from cli import ...`` at call time so facade monkeypatch seams hold.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

# Log-record parity with the origin module.
logger = logging.getLogger("cli")


def _cli():
    """Late import of the ``cli`` facade: mutable CLI module state (and its test seams) lives there."""
    import cli

    return cli


def _load_prefill_messages(file_path: str, base_dir: Path | None = None) -> list[dict[str, Any]]:
    """Load prefill messages (JSON array) from *file_path*; missing/empty -> [].

    Relative paths resolve against *base_dir*, defaulting to the CLI's hermes home.
    """
    if not file_path:
        return []
    path = Path(file_path).expanduser()
    if not path.is_absolute():
        path = (base_dir or _cli()._hermes_home) / path
    if not path.exists():
        logger.warning("Prefill messages file not found: %s", path)
        return []
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, list):
            logger.warning("Prefill messages file must contain a JSON array: %s", path)
            return []
        return data
    except Exception as e:
        logger.warning("Failed to load prefill messages from %s: %s", path, e)
        return []


def _resolve_prefill_messages_file(config: dict[str, Any]) -> str:
    """Prefill file path: env, then top-level ``prefill_messages_file``, then legacy ``agent.*``."""
    from agent.session_client_env import session_env
    agent_cfg = config.get("agent", {})
    return (
        session_env("HERMES_PREFILL_MESSAGES_FILE").strip()
        or str(config.get("prefill_messages_file", "") or "").strip()
        or (str(agent_cfg.get("prefill_messages_file", "") or "").strip() if isinstance(agent_cfg, dict) else "")
    )


def _parse_reasoning_config(effort) -> dict | None:
    """Parse a reasoning effort level (string or YAML bool; ``false``/``off`` = disabled)."""
    from hermes_constants import parse_reasoning_effort
    result = parse_reasoning_effort(effort)
    if effort and str(effort).strip() and result is None:
        logger.warning("Unknown reasoning_effort '%s', using default (medium)", effort)
    return result


def _parse_service_tier_config(raw: str) -> str | None:
    """Parse a persisted fast-mode preference: None, "priority", "ultrafast", "auto", or "cold"."""
    from agent.fast_mode import NORMAL_TIER_WORDS, parse_service_tier

    tier = parse_service_tier(raw)
    if tier is None and str(raw or "").strip().lower() not in NORMAL_TIER_WORDS:
        logger.warning("Unknown service_tier '%s', ignoring", raw)
    return tier


# Per-task auxiliary endpoint tuples (config key -> env var).
_AUXILIARY_TASK_ENV = {
    "vision": {
        "provider": "AUXILIARY_VISION_PROVIDER",
        "model": "AUXILIARY_VISION_MODEL",
        "base_url": "AUXILIARY_VISION_BASE_URL",
        "api_key": "AUXILIARY_VISION_API_KEY",
    },
    "approval": {
        "provider": "AUXILIARY_APPROVAL_PROVIDER",
        "model": "AUXILIARY_APPROVAL_MODEL",
        "base_url": "AUXILIARY_APPROVAL_BASE_URL",
        "api_key": "AUXILIARY_APPROVAL_API_KEY",
    },
}


#: Where the classic CLI answers differently from DEFAULT_CONFIG. Each value applies only while
#: the user and managed layers leave the key unset.
_CLI_DEFAULTS: tuple[tuple[tuple[str, str], Any], ...] = (
    (("model", "provider"), "auto"),
    (("display", "streaming"), True),  # the CLI streams replies token by token
    (("display", "cli_refresh_interval"), 0),  # no idle redraws fighting terminal auto-scroll
    (("openrouter", "min_coding_score"), None),
    (("terminal", "lifetime_seconds"), 300),
)

#: terminal.* keys the classic CLI exports as defaults even when unset in config/env.
_TERMINAL_DEFAULTS_BRIDGED = (
    "cwd", "home_mode", "lifetime_seconds", "docker_image", "docker_forward_env", "modal_image",
    "daytona_image", "docker_volumes", "docker_mount_cwd_to_workspace", "docker_shared_container_key",
)

_UNSET = object()


def _settle_cli_launch_cwd(terminal: dict[str, Any], resolved) -> None:
    """Apply the classic CLI launch-dir rule to ``terminal['cwd']`` and ``TERMINAL_CWD``.

    Local backends always run in ``os.getcwd()`` (beating stale .env/config). Non-local
    backends keep an explicit ``terminal.cwd`` from config, but drop an inherited
    ``TERMINAL_CWD`` from the parent environment when docker mounts the host cwd or when
    the inherited value names an existing host directory — otherwise a nested ``hermes chat``
    launched from another Hermes session's terminal inherits the parent's project folder
    and ``_launch_cwd()`` passes it to ``session.create`` (#175103). Non-host sandbox paths
    (e.g. ``/project`` or ``~/work`` for ssh/unmounted containers) stay untouched.
    """
    from hermes_cli.terminal_env import TERMINAL_CWD_PLACEHOLDERS
    from utils import is_truthy_value

    backend = (resolved.backend or "local").strip().lower()
    if backend == "local":
        terminal["cwd"] = os.environ["TERMINAL_CWD"] = os.getcwd()
        return
    if resolved.sources.get("TERMINAL_CWD") == "env":
        inherited = resolved.values.get("TERMINAL_CWD", "")
        mounts_host_cwd = backend == "docker" and is_truthy_value(
            resolved.values.get("TERMINAL_DOCKER_MOUNT_CWD_TO_WORKSPACE"), default=False,
        )
        if mounts_host_cwd or (inherited and os.path.isdir(inherited)):
            os.environ.pop("TERMINAL_CWD", None)
    if str(terminal.get("cwd", "")).strip() in TERMINAL_CWD_PLACEHOLDERS:
        terminal.pop("cwd", None)


def _mirror_config_to_env(config, user, file_has_terminal_config):
    """Project config values into the env vars the tool modules read. *config* is the merged view,
    *user* the user + managed layer (presence-sensitive reads)."""
    from hermes_cli.terminal_env import (
        apply_legacy_sudo_password,
        apply_terminal_env,
    )

    terminal = config["terminal"]
    user_terminal = user.get("terminal") if isinstance(user.get("terminal"), dict) else {}
    bridged_defaults = {k: terminal[k] for k in _TERMINAL_DEFAULTS_BRIDGED if k in terminal}
    bridged_defaults["backend"] = "local"

    # Inside a gateway process, never touch TERMINAL_CWD (gateway's config bridge owns it).
    _is_gateway = "gateway.run" in sys.modules
    if _is_gateway:
        raw_for_bridge = {k: v for k, v in user_terminal.items() if k != "cwd"}
        bridged_defaults.pop("cwd", None)
    else:
        raw_for_bridge = user_terminal

    resolved = apply_terminal_env(
        target=os.environ,
        raw_terminal=raw_for_bridge,
        default_terminal=bridged_defaults,
        should_override=file_has_terminal_config,
    )
    apply_legacy_sudo_password(user_terminal, os.environ)

    resolved_backend = resolved.backend or "local"
    terminal["env_type"] = terminal["backend"] = resolved_backend

    # Classic CLI launch-dir rule: local runs in os.getcwd() (beating stale .env) and non-local
    # drops an inherited host TERMINAL_CWD unless THIS process imported gateway.run (whose
    # _HERMES_GATEWAY marker is inherited by child shells, so `hermes chat` launched from a
    # gateway terminal must still use its own launch directory).
    if not _is_gateway:
        _settle_cli_launch_cwd(terminal, resolved)

    browser_config = config.get("browser", {})
    if "inactivity_timeout" in browser_config:
        os.environ["BROWSER_INACTIVITY_TIMEOUT"] = str(browser_config["inactivity_timeout"])

    # Only non-empty / non-"auto" auxiliary values are bridged so auto-detection still works.
    auxiliary_config = config.get("auxiliary", {})
    for task_key, env_map in _AUXILIARY_TASK_ENV.items():
        task_cfg = auxiliary_config.get(task_key, {})
        if not isinstance(task_cfg, dict):
            continue
        for field, env_var in env_map.items():
            val = str(task_cfg.get(field, "")).strip()
            if val and not (field == "provider" and val == "auto"):
                os.environ[env_var] = val

    from hermes_cli.config import cfg_get
    redact = cfg_get(user, "security", "redact_secrets")
    if redact is not None:
        os.environ["HERMES_REDACT_SECRETS"] = str(redact).lower()
    # Session-search index knob (hermes_state reads the env carrier).
    slow_ms = cfg_get(user, "sessions", "search_slow_ms", default=_UNSET)
    if slow_ms is not _UNSET:
        os.environ["HERMES_SEARCH_SLOW_MS"] = str(slow_ms)


def _apply_cli_defaults(config: dict[str, Any], user: dict[str, Any]) -> None:
    """The model section as a mapping (HermesCLI reads ``model.default``), then :data:`_CLI_DEFAULTS`."""
    from hermes_cli.config import cfg_get
    model = config.get("model")
    model = {"default": model} if isinstance(model, str) else model if isinstance(model, dict) else {}
    config["model"] = {"default": "", "base_url": "", **model}
    for (section, key), value in _CLI_DEFAULTS:
        if isinstance(config.get(section), dict) and cfg_get(user, section, key, default=_UNSET) is _UNSET:
            config[section][key] = value


def load_cli_config() -> dict[str, Any]:
    """``load_config()`` (defaults, ~/.hermes/config.yaml, managed scope; ``--ignore-user-config``
    skips the file) with the CLI's own defaults, mirrored into env vars.

    For launch only: settles ``TERMINAL_CWD`` for the launch directory (resets local backends to
    ``os.getcwd()`` and drops an inherited host ``TERMINAL_CWD`` on non-local backends when config
    did not set ``terminal.cwd``). Code that runs during a chat reads ``hermes_cli.config.load_config()``,
    which has no side effects.
    """
    from collections.abc import Mapping
    from hermes_cli.config_store import ConfigLayer, ConfigStore

    store = ConfigStore.active()
    config = store.read(ConfigLayer.MERGED)
    user = store.read(ConfigLayer.EFFECTIVE)
    _apply_cli_defaults(config, user)
    # Only a terminal section in a user/managed file this run reads may overwrite TERMINAL_*
    # values already set (TERMINAL_CWD follows its own rule in _mirror_config_to_env).
    _mirror_config_to_env(config, user, isinstance(user.get("terminal"), Mapping))
    return config


def _init_logging_and_display_from_config() -> None:
    """Best-effort startup side effects: logging, config warnings, skin, display knobs."""
    from importlib import import_module as _im

    def _display(key, default):
        return _cli().CLI_CONFIG.get("display", {}).get(key, default)

    for step in (
        lambda: _im("hermes_logging").setup_logging(mode="cli"),
        lambda: _im("hermes_cli.config").print_config_warnings(),
        lambda: _im("hermes_cli.skin_engine").init_skin_from_config(_cli().CLI_CONFIG),
        lambda: _im("agent.display").set_tool_preview_max_len(int(_display("tool_preview_length", 0) or 0)),
        lambda: _im("agent.display").set_friendly_tool_labels(bool(_display("friendly_tool_labels", True))),
    ):
        try:
            step()
        except Exception:
            pass
