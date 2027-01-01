"""Unified typed mapping and precedence bridge for ``terminal.*`` -> ``TERMINAL_*`` env vars.

Single source of truth shared by CLI, TUI, gateway, dashboard, ``terminal_tool``,
``hermes config set``, and multiplex ``terminal_scope``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Mapping, MutableMapping, Optional

from hermes_constants import display_hermes_home
from utils.env import TRUTHY_STRINGS

logger = logging.getLogger(__name__)


class DaytonaConfigError(ValueError):
    """An actionable configuration problem, safe to show without a traceback."""


@dataclass(frozen=True)
class DaytonaSettings:
    """Creation and upload options shared by the terminal, setup and diagnostics."""

    create_mode: str = "image"
    snapshot: str = ""
    language: str = ""
    name_prefix: str = "hermes"
    name_scope: str = "task"
    labels: dict[str, str] = field(default_factory=dict)
    auto_stop_interval: int = 0
    auto_archive_interval: int = 0
    auto_delete_interval: int = 0
    ephemeral: bool = False
    env_vars: dict[str, str] = field(default_factory=dict, repr=False)
    network_block_all: bool = False
    network_allow_list: str = ""
    volume_mounts: list[dict[str, str]] = field(default_factory=list)
    gpu: int = 0
    sync_cwd: bool = False
    sync_cwd_source: str = ""

    @property
    def delete_on_stop(self) -> bool:
        return self.ephemeral or (self.create_mode == "image" and self.gpu > 0)

    @classmethod
    def from_env(cls, read: Callable[[str, str], str]) -> DaytonaSettings:
        """Decode the scoped bridge. Never include user-supplied values in errors."""
        return cls(**{
            key.removeprefix("daytona_"): _daytona_value(
                key, read(TERMINAL_CONFIG_ENV_MAP[key], terminal_env_value(default)), default)
            for key, default in DAYTONA_DEFAULTS.items()
        })

    def __post_init__(self) -> None:
        if self.create_mode not in ("image", "snapshot"):
            raise DaytonaConfigError("terminal.daytona_create_mode must be image or snapshot")
        if self.create_mode == "snapshot" and not self.snapshot.strip():
            raise DaytonaConfigError("Snapshot mode requires terminal.daytona_snapshot")
        if self.name_scope not in ("task", "profile", "global", "legacy"):
            raise DaytonaConfigError("terminal.daytona_name_scope must be task, profile, global or legacy")
        if not self.name_prefix.strip():
            raise DaytonaConfigError("terminal.daytona_name_prefix cannot be empty")
        if self.language and self.language not in DAYTONA_LANGUAGES:
            raise DaytonaConfigError(f"terminal.daytona_language must be one of {', '.join(DAYTONA_LANGUAGES)}")
        if self.sync_cwd and not self.sync_cwd_source.strip():
            raise DaytonaConfigError("terminal.daytona_sync_cwd requires terminal.daytona_sync_cwd_source")
        for key, mapping in (("labels", self.labels), ("env_vars", self.env_vars)):
            if not all(isinstance(v, str) for v in mapping.values()):
                raise DaytonaConfigError(f"terminal.daytona_{key} must map names to strings")
        for mount in self.volume_mounts:
            _validate_daytona_mount(mount, self.sync_cwd)


DAYTONA_LANGUAGES = ("python", "typescript", "javascript")


def _daytona_value(key: str, raw: str, default: Any) -> Any:
    if isinstance(default, str):
        return raw.strip().lower() if key == "daytona_language" else raw.strip()
    if isinstance(default, bool):
        value = raw.strip().lower()
        if value not in TRUTHY_STRINGS and value not in ("false", "0", "no", "off"):
            raise DaytonaConfigError(f"terminal.{key} must be true or false")
        return value in TRUTHY_STRINGS
    if isinstance(default, int):
        try:
            number = int(raw)
        except ValueError:
            raise DaytonaConfigError(f"terminal.{key} must be an integer") from None
        if number < 0 and key != "daytona_auto_delete_interval":
            raise DaytonaConfigError(f"terminal.{key} cannot be negative")
        return number
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        raise DaytonaConfigError(f"Invalid JSON for terminal.{key} in config.yaml") from None
    if not isinstance(parsed, type(default)):
        raise DaytonaConfigError(f"terminal.{key} must be a {'list' if isinstance(default, list) else 'mapping'}")
    return parsed


def _validate_daytona_mount(mount: dict[str, str], sync_cwd: bool) -> None:
    if (not isinstance(mount, dict) or mount.keys() - {"volume_id", "mount_path", "subpath"}
            or not all(isinstance(v, str) for v in mount.values())
            or not mount.get("volume_id", "").strip()):
        raise DaytonaConfigError("terminal.daytona_volume_mounts entries need volume_id, mount_path and optional subpath")
    validate_daytona_mount_path(mount.get("mount_path", ""), sync_cwd)


def validate_daytona_mount_path(path: str, sync_cwd: bool) -> None:
    """Check both configured mounts and volumes already attached to a persistent sandbox."""
    if not path.startswith("/") or ".." in path.split("/"):
        raise DaytonaConfigError("terminal.daytona_volume_mounts requires absolute sandbox paths without '..'")
    parts = [part for part in path.split("/") if part and part != "."]
    if sync_cwd and (not parts or parts[0] == "workspace"):
        raise DaytonaConfigError("Daytona volume overlaps /workspace. Move the mount or disable terminal.daytona_sync_cwd")


DAYTONA_DEFAULTS = {f"daytona_{key}": value for key, value in asdict(DaytonaSettings()).items()}

# ``terminal.<key>`` -> env var read by tools.terminal_tool. Every key maps to ``TERMINAL_<KEY>``
# except ``backend`` (historically ``TERMINAL_ENV``). Non-secret settings only: ``SUDO_PASSWORD``
# belongs in ``.env`` / secret scope (legacy ``terminal.sudo_password`` has an explicit fallback).
TERMINAL_CONFIG_ENV_MAP: dict[str, str] = {
    "backend": "TERMINAL_ENV",
    **{
        key: f"TERMINAL_{key.upper()}"
        for key in (
            "modal_mode", "degraded_mode", "cwd", "temp_dir", "timeout", "lifetime_seconds",
            "docker_image", "docker_forward_env", "modal_image",
            "daytona_image", *DAYTONA_DEFAULTS,
            "vercel_runtime", "vercel_image", "ssh_host", "ssh_user", "ssh_port", "ssh_key",
            "ssh_sync_files", "ssh_passthrough_env",
            "container_cpu", "container_memory", "container_disk", "container_persistent",
            "docker_volumes", "docker_env", "docker_mount_cwd_to_workspace", "docker_network",
            "docker_extra_args", "docker_shm_size", "docker_run_as_host_user", "docker_snap_compat",
            "docker_persist_across_processes", "docker_shared_container_key",
            "docker_orphan_reaper", "sandbox_dir", "persistent_shell", "home_mode",
        )
    },
}

TERMINAL_CWD_PLACEHOLDERS: frozenset[str] = frozenset({".", "auto", "cwd"})
TerminalEnvSource = Literal["config", "env", "default"]
_WARNED_LEGACY_TERMINAL_KEYS: set[str] = set()


@dataclass(frozen=True)
class ResolvedTerminalEnv:
    """Typed output of :func:`resolve_terminal_env` with per-key provenance."""

    values: dict[str, str]
    sources: dict[str, TerminalEnvSource]
    backend: str
    docker_image_pinned: bool


def configured_terminal_env(defaults: Optional[Mapping[str, Any]] = None) -> ResolvedTerminalEnv:
    """Resolve a CLI diagnostic view with the same precedence as the runtime, without exporting it."""
    from hermes_cli.config_effective import load_user_config_effective  # health: allow PLC0415 -- imports config, which imports this bridge

    return resolve_terminal_env(raw_terminal=load_user_config_effective(backup=False).get("terminal"),
                                default_terminal=defaults, base_env=os.environ)


def _warn_legacy_terminal_key_once(key: str, message: str) -> None:
    if key in _WARNED_LEGACY_TERMINAL_KEYS:
        return
    _WARNED_LEGACY_TERMINAL_KEYS.add(key)
    logger.warning(message)


def terminal_env_value(value: Any) -> str:
    """Encode a terminal config value for its ``TERMINAL_*`` env carrier."""
    return json.dumps(value) if isinstance(value, (list, dict)) else str(value)


def terminal_config_value_is_bridgeable(key: str, value: Any) -> bool:
    """Return whether a terminal config value owns its mirrored env var (skips ``None`` and cwd placeholders)."""
    if value is None:
        return False
    return not (key == "cwd" and str(value).strip() in TERMINAL_CWD_PLACEHOLDERS)


def normalize_terminal_mapping(
    mapping: Optional[Mapping[str, Any]], *, warn_legacy: bool = False,
) -> dict[str, Any]:
    """Copy known non-secret terminal keys, mapping explicit legacy ``env_type`` -> ``backend``."""
    if not isinstance(mapping, Mapping):
        return {}
    normalized = {k: v for k, v in mapping.items() if k in TERMINAL_CONFIG_ENV_MAP}
    if "env_type" in mapping:
        if warn_legacy:
            _warn_legacy_terminal_key_once(
                "env_type",
                "config.yaml: `terminal.env_type` is deprecated; rename it to `terminal.backend`.",
            )
        if "backend" not in normalized and mapping["env_type"] is not None:
            normalized["backend"] = mapping["env_type"]
    return normalized


def terminal_config_owned_env_vars(terminal_config: Any) -> set[str]:
    """Return env vars explicitly owned by a raw ``terminal`` config section."""
    normalized = normalize_terminal_mapping(terminal_config)
    return {
        env_var
        for key, env_var in TERMINAL_CONFIG_ENV_MAP.items()
        if key in normalized and terminal_config_value_is_bridgeable(key, normalized[key])
    }


def terminal_config_env_var_for_key(key: str) -> Optional[str]:
    """Return the env var mirrored by a ``terminal.*`` config key."""
    return TERMINAL_CONFIG_ENV_MAP.get(key[len("terminal."):]) if key.startswith("terminal.") else None


def is_ssh_remote_tilde_cwd(backend: str, cwd: str) -> bool:
    """Whether the remote SSH shell must expand *cwd* itself: ``~`` expanded on the Hermes host
    would name the host/container home instead of the SSH user's."""
    return (backend or "").strip().lower() == "ssh" and (cwd == "~" or cwd.startswith("~/"))


def format_terminal_env_value(cfg_key: str, value: Any, backend: str) -> str:
    """Keep remote SSH and Daytona working directories relative to the remote home."""
    if (cfg_key == "cwd" and isinstance(value, str) and backend != "daytona"
            and not is_ssh_remote_tilde_cwd(backend, value.strip())):
        value = os.path.expanduser(value)
    return terminal_env_value(value)


def _pick_terminal_key(
    cfg_key: str,
    env_var: str,
    raw: Mapping[str, Any],
    defaults: Mapping[str, Any],
    env_in: Mapping[str, str],
    should_override: bool,
) -> Optional[tuple[Any, TerminalEnvSource]]:
    """Pick the winning ``(value, source)`` for one key using strict presence precedence."""
    raw_ok = cfg_key in raw and terminal_config_value_is_bridgeable(cfg_key, raw[cfg_key])
    if should_override and raw_ok:
        return raw[cfg_key], "config"
    if env_var in env_in:
        return env_in[env_var], "env"
    if raw_ok:
        return raw[cfg_key], "default"
    if cfg_key in defaults and terminal_config_value_is_bridgeable(cfg_key, defaults[cfg_key]):
        return defaults[cfg_key], "default"
    return None


def resolve_terminal_env(
    *,
    raw_terminal: Optional[Mapping[str, Any]] = None,
    default_terminal: Optional[Mapping[str, Any]] = None,
    base_env: Optional[Mapping[str, str]] = None,
    should_override: bool = True,
    warn_legacy: bool = False,
) -> ResolvedTerminalEnv:
    """Pure resolution of ``terminal.*`` -> ``TERMINAL_*`` with strict provenance layers.

    Precedence per key (presence-based, never truthiness):
    1. Explicit bridgeable key in *raw_terminal* (when *should_override* is True) -> ``"config"``
    2. Key already present in *base_env* -> ``"env"`` (preserved untouched)
    3. Bridgeable fallback in *default_terminal* (or *raw_terminal* when *should_override* is False) -> ``"default"``
    """
    env_in = base_env or {}
    raw = normalize_terminal_mapping(raw_terminal, warn_legacy=warn_legacy)
    defaults = normalize_terminal_mapping(default_terminal, warn_legacy=False)

    backend_pick = _pick_terminal_key("backend", "TERMINAL_ENV", raw, defaults, env_in, should_override)
    backend = "" if backend_pick is None else str(backend_pick[0])

    values: dict[str, str] = {}
    sources: dict[str, TerminalEnvSource] = {}
    for cfg_key, env_var in TERMINAL_CONFIG_ENV_MAP.items():
        picked = backend_pick if cfg_key == "backend" else _pick_terminal_key(
            cfg_key, env_var, raw, defaults, env_in, should_override,
        )
        if picked is None:
            continue
        val, source = picked
        values[env_var] = str(val) if source == "env" else format_terminal_env_value(cfg_key, val, backend)
        sources[env_var] = source

    if sources.get("TERMINAL_DOCKER_IMAGE") == "config":
        docker_image_pinned = True
    elif "TERMINAL_DOCKER_IMAGE_PINNED" in env_in:
        docker_image_pinned = env_in["TERMINAL_DOCKER_IMAGE_PINNED"] == "1"
    else:
        docker_image_pinned = "TERMINAL_DOCKER_IMAGE" in env_in

    return ResolvedTerminalEnv(
        values=values,
        sources=sources,
        backend=backend,
        docker_image_pinned=docker_image_pinned,
    )


def apply_legacy_sudo_password(
    raw_terminal: Optional[Mapping[str, Any]], target: MutableMapping[str, str],
) -> None:
    """Deprecated classic-CLI fallback for ``terminal.sudo_password`` in ``config.yaml``.

    ``.env`` / process ``SUDO_PASSWORD`` always wins. When unset, an explicit ``terminal.sudo_password``
    (including ``""`` to suppress interactive sudo prompts) is still honored for classic CLI configs
    without expanding plaintext secrets to gateway/TUI/dashboard surfaces.
    """
    if not isinstance(raw_terminal, Mapping) or "sudo_password" not in raw_terminal:
        return
    val = raw_terminal["sudo_password"]
    if val is None:
        return
    val_str = str(val)
    if val_str:
        _warn_legacy_terminal_key_once(
            "sudo_password",
            f"config.yaml: `terminal.sudo_password` is deprecated; move `SUDO_PASSWORD` to "
            f"`{display_hermes_home()}/.env` (or remove it to use the interactive sudo prompt).",
        )
    if "SUDO_PASSWORD" not in target:
        target["SUDO_PASSWORD"] = val_str


# A claim exists only in a single-session CLI process, for a folder on this host (local backend): the folder
# its session chose (``-w``, ``/worktree new``, ``/resume``, ``--in``). ``terminal.cwd`` is the launch default:
# every bridge and .env load runs as it always has, then this writer puts the claimed folder back.
_SESSION_CWD_CLAIM: Optional[str] = None


def local_backend_active() -> bool:
    return (os.environ.get("TERMINAL_ENV") or "local") == "local"


def claim_session_cwd(path: str) -> None:
    """Publish *path* as ``TERMINAL_CWD``; claim it while the backend is local and no gateway runner lives here.
    Any other backend keeps main's plain write, so the next bridge restores its configured folder."""
    global _SESSION_CWD_CLAIM
    import sys
    os.environ["TERMINAL_CWD"] = path
    if (local_backend_active()
            and getattr(sys.modules.get("gateway.run"), "_gateway_runner_ref", lambda: None)() is None):
        _SESSION_CWD_CLAIM = path


def reapply_session_cwd_claim(target: MutableMapping[str, str], *, staged_process_env: bool = False) -> None:
    """Put the claimed folder back into *target* while its backend is local; a backend switch drops the claim.
    Only this process's own environment: ``os.environ``, or (*staged_process_env*) a copy about to be published
    into it (``reload_env``). Any other mapping, e.g. another profile's child env, is left as main leaves it."""
    global _SESSION_CWD_CLAIM
    if _SESSION_CWD_CLAIM is None or (target is not os.environ and not staged_process_env):
        return
    if (target.get("TERMINAL_ENV") or "local") != "local":
        _SESSION_CWD_CLAIM = None  # the new backend takes its own configured folder
    elif target.get("TERMINAL_CWD") != _SESSION_CWD_CLAIM:
        target["TERMINAL_CWD"] = _SESSION_CWD_CLAIM


def apply_terminal_env(
    *,
    target: MutableMapping[str, str],
    raw_terminal: Optional[Mapping[str, Any]] = None,
    default_terminal: Optional[Mapping[str, Any]] = None,
    should_override: bool = True,
) -> ResolvedTerminalEnv:
    """Resolve and write ``TERMINAL_*`` + ``TERMINAL_DOCKER_IMAGE_PINNED`` into *target*, then the session's
    claimed folder (:func:`claim_session_cwd`)."""
    resolved = resolve_terminal_env(
        raw_terminal=raw_terminal,
        default_terminal=default_terminal,
        base_env=target,
        should_override=should_override,
        warn_legacy=True,
    )
    target["TERMINAL_DOCKER_IMAGE_PINNED"] = "1" if resolved.docker_image_pinned else "0"
    for env_var, value in resolved.values.items():
        if resolved.sources.get(env_var) != "env":
            target[env_var] = value
    reapply_session_cwd_claim(target)
    return resolved
