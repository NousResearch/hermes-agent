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


# terminal.<key> -> TERMINAL_<KEY> env var. Container-resource keys apply to docker,
# modal, daytona, vercel_sandbox and container plugin backends (ignored for local/ssh).
_TERMINAL_ENV_MAPPINGS = {
    key: f"TERMINAL_{key.upper()}"
    for key in (
        "degraded_mode", "cwd", "timeout", "home_mode", "lifetime_seconds", "docker_image",
        "docker_forward_env", "modal_image", "daytona_image", "vercel_runtime", "vercel_image",
        "ssh_host", "ssh_user", "ssh_port", "ssh_key", "container_cpu", "container_memory",
        "container_disk", "container_persistent", "docker_volumes", "docker_env", "docker_extra_args",
        "docker_shm_size", "docker_mount_cwd_to_workspace", "docker_network", "docker_run_as_host_user",
        "docker_snap_compat",
        "docker_persist_across_processes", "docker_shared_container_key", "docker_orphan_reaper",
        "sandbox_dir", "persistent_shell",
    )
}


_TERMINAL_ENV_MAPPINGS = {"env_type": "TERMINAL_ENV", **_TERMINAL_ENV_MAPPINGS, "sudo_password": "SUDO_PASSWORD"}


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


_CWD_PLACEHOLDERS = (".", "auto", "cwd")


#: Where the classic CLI answers differently from DEFAULT_CONFIG. Each value applies only while
#: the user and managed layers leave the key unset; everything else comes from load_config().
_CLI_DEFAULTS: tuple[tuple[tuple[str, str], Any], ...] = (
    (("model", "provider"), "auto"),
    (("display", "streaming"), True),  # the CLI streams replies token by token
    (("display", "cli_refresh_interval"), 0),  # no idle redraws fighting terminal auto-scroll
    (("openrouter", "min_coding_score"), None),
    (("terminal", "lifetime_seconds"), 300),
)

#: terminal.* keys exported to TERMINAL_* even when no config layer sets them (cwd keeps its own rules).
_TERMINAL_DEFAULTS_BRIDGED = (
    "cwd", "home_mode", "lifetime_seconds", "docker_image", "docker_forward_env", "modal_image",
    "daytona_image", "docker_volumes", "docker_mount_cwd_to_workspace", "docker_shared_container_key",
)

_UNSET = object()


def _mirror_config_to_env(config, user, file_has_terminal_config):
    """Project config values into the env vars the tool modules read (terminal/browser/auxiliary/
    security/sessions). *user* is the user + managed layer: a key no layer sets is exported only
    when it is one the CLI always exported. A TERMINAL_* value already in the env wins unless the
    file has a terminal section, except TERMINAL_CWD, which is written outside a gateway. The
    browser, auxiliary, redaction and session-search values are written whenever configured."""
    from cli import _AUXILIARY_TASK_ENV, _CWD_PLACEHOLDERS, _TERMINAL_ENV_MAPPINGS
    terminal = config["terminal"]
    user_terminal = user.get("terminal") if isinstance(user.get("terminal"), dict) else {}
    terminal_config = {k: terminal[k] for k in (*_TERMINAL_DEFAULTS_BRIDGED, *user_terminal) if k in terminal}

    # "backend" (documented) and legacy "env_type" are both accepted; "backend" wins.
    terminal["env_type"] = terminal["backend"] = terminal_config["env_type"] = user_terminal.get(
        "backend", user_terminal.get("env_type", "local"))

    # Local backend: cwd is always os.getcwd(). Non-local: a placeholder is popped so
    # terminal_tool uses its per-backend default; an explicit path is kept.
    if terminal_config["env_type"] == "local":
        terminal["cwd"] = terminal_config["cwd"] = os.getcwd()
    elif terminal_config.get("cwd") in _CWD_PLACEHOLDERS:
        terminal_config.pop("cwd", None)
        terminal.pop("cwd", None)

    # TERMINAL_CWD is force-exported (beats stale .env) except inside a gateway process,
    # whose config bridge already set it. Ask whether THIS process imported gateway.run:
    # its _HERMES_GATEWAY env marker is inherited by every shell the gateway's terminal
    # tool spawns, so a `hermes chat` launched there would keep the gateway's directory.
    _is_gateway = "gateway.run" in sys.modules
    for config_key, env_var in _TERMINAL_ENV_MAPPINGS.items():
        if config_key not in terminal_config:
            continue
        val = terminal_config[config_key]
        if env_var == "TERMINAL_CWD":
            if not _is_gateway:
                os.environ[env_var] = str(val)
        elif file_has_terminal_config or env_var not in os.environ:
            os.environ[env_var] = json.dumps(val) if isinstance(val, (list, dict)) else str(val)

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
    """
    from hermes_cli.config import load_config, read_raw_config_readonly
    from hermes_cli.config_backend import user_config_ignored
    from hermes_cli.config_effective import load_user_config_effective

    config = load_config()
    user = load_user_config_effective()
    _apply_cli_defaults(config, user)
    # Only a terminal section in a file this run reads may overwrite TERMINAL_* values already set
    # (TERMINAL_CWD follows its own rule in _mirror_config_to_env).
    _mirror_config_to_env(config, user, not user_config_ignored() and "terminal" in read_raw_config_readonly())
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
