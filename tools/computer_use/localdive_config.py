"""Opt-in localdive computer-use settings.

Defaults keep the backend off. ``computer_use.backend: localdive`` is the v1.1
selection switch; ``computer_use.localdive.enabled`` must also be true before
the driver starts. No machine-specific paths belong here: the command is a
PATH name, and the Ollama URL defaults to loopback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.parse import urlparse

DEFAULT_COMMAND = "localdive"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_EYES_MODEL = "mertkayacs/deixis-0.8b:q4_k_m"
DEFAULT_MIN_FREE_MIB = 1024
MODES = frozenset({"main_model", "delegate"})


@dataclass(frozen=True)
class VramGuardSettings:
    enabled: bool = True
    min_free_mib: int = DEFAULT_MIN_FREE_MIB
    busy_endpoint: str = ""
    busy_json_path: str = ""
    busy_check: str = "nonempty"
    timeout_s: float = 2.0


@dataclass(frozen=True)
class LocalDiveSettings:
    enabled: bool = False
    mode: str = "main_model"
    confirm_actions: bool = True
    unload_after_use: bool = True
    command: str = DEFAULT_COMMAND
    ollama_base_url: str = DEFAULT_OLLAMA_URL
    eyes_model: str = DEFAULT_EYES_MODEL
    brain_model: str = ""
    decider_model: str = ""
    vram_guard: VramGuardSettings = field(default_factory=VramGuardSettings)

    @property
    def delegate(self) -> bool:
        return self.mode == "delegate"

    def models_to_unload(self) -> tuple[str, ...]:
        names = [self.eyes_model]
        if self.delegate:
            names.extend(name for name in (self.brain_model, self.decider_model) if name)
        # Preserve order, drop blanks and duplicates.
        seen: set[str] = set()
        ordered: list[str] = []
        for name in names:
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
        return tuple(ordered)


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "on", "1"}:
            return True
        if lowered in {"false", "no", "off", "0"}:
            return False
    return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _loopback_or_configured(url: str) -> str:
    text = (url or "").strip() or DEFAULT_OLLAMA_URL
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return DEFAULT_OLLAMA_URL
    return text.rstrip("/")


def _section(config: Mapping[str, Any] | None) -> dict[str, Any]:
    computer = (config or {}).get("computer_use") if isinstance(config, Mapping) else None
    raw = computer.get("localdive") if isinstance(computer, Mapping) else None
    return dict(raw) if isinstance(raw, Mapping) else {}


def load_localdive_settings(config: Mapping[str, Any] | None = None) -> LocalDiveSettings:
    """Read ``computer_use.localdive`` from *config* or the active profile."""
    if config is None:
        from hermes_cli.config import load_config_readonly
        config = load_config_readonly() or {}
    raw = _section(config)
    guard_raw = raw.get("vram_guard") if isinstance(raw.get("vram_guard"), Mapping) else {}
    mode = str(raw.get("mode") or "main_model").strip().lower()
    if mode not in MODES:
        mode = "main_model"
    command = str(raw.get("command") or DEFAULT_COMMAND).strip() or DEFAULT_COMMAND
    # A bare executable name, or an absolute path the operator configured. Never a baked-in home directory.
    return LocalDiveSettings(
        enabled=_as_bool(raw.get("enabled"), False),
        mode=mode,
        confirm_actions=_as_bool(raw.get("confirm_actions"), True),
        unload_after_use=_as_bool(raw.get("unload_after_use"), True),
        command=command,
        ollama_base_url=_loopback_or_configured(str(raw.get("ollama_base_url") or DEFAULT_OLLAMA_URL)),
        eyes_model=str(raw.get("eyes_model") or DEFAULT_EYES_MODEL).strip() or DEFAULT_EYES_MODEL,
        brain_model=str(raw.get("brain_model") or "").strip(),
        decider_model=str(raw.get("decider_model") or "").strip(),
        vram_guard=VramGuardSettings(
            enabled=_as_bool(guard_raw.get("enabled"), True),
            min_free_mib=max(0, _as_int(guard_raw.get("min_free_mib"), DEFAULT_MIN_FREE_MIB)),
            busy_endpoint=str(guard_raw.get("busy_endpoint") or "").strip(),
            busy_json_path=str(guard_raw.get("busy_json_path") or "").strip(),
            busy_check=str(guard_raw.get("busy_check") or "nonempty").strip() or "nonempty",
            timeout_s=max(0.1, _as_float(guard_raw.get("timeout_s"), 2.0)),
        ),
    )


def localdive_selected(config: Mapping[str, Any] | None = None) -> bool:
    if config is None:
        from plugins.computer_use import configured_backend_name
        return configured_backend_name() == "localdive"
    computer = config.get("computer_use") if isinstance(config, Mapping) else None
    backend = computer.get("backend") if isinstance(computer, Mapping) else None
    return isinstance(backend, str) and backend.strip() == "localdive"
