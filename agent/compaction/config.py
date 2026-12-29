"""``CompactionConfig``: the compaction flags an agent reads, as one frozen, validated value.

Today the agent carries these as loose attributes that compaction reads with ``getattr(agent, name,
default)``, each site repeating its own default. ``CompactionConfig`` owns those defaults and the bounds
``agent_init._parse_compression_config`` enforces, so a reader that holds one reads a declared field that
ty checks, and an out-of-range value is refused where the value is built rather than at the read that
trips over it.

The value is frozen: a live config edit builds a new one with :meth:`CompactionConfig.replace`, so a
reader never sees half of an update.

Importing this module loads only the standard library.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Literal, Optional

__all__ = ["CODEX_APP_SERVER_AUTO_MODES", "MAX_COMPRESSION_ATTEMPTS_CAP", "CompactionConfig"]

# ``compression.max_attempts`` is clamped to 1..10 at parse time (``agent_init._parse_compression_config``).
MAX_COMPRESSION_ATTEMPTS_CAP = 10
CODEX_APP_SERVER_AUTO_MODES: frozenset[str] = frozenset({"native", "hermes", "off"})

NativeMode = bool | Literal["auto"]


def _require(ok: bool, field: str, value: Any, rule: str) -> None:
    if not ok:
        raise ValueError(f"CompactionConfig.{field}={value!r}: {rule}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _optional_positive_int(value: Any) -> bool:
    return value is None or (_is_int(value) and value > 0)


def _positive_seconds(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and value > 0)


@dataclass(frozen=True, slots=True)
class CompactionConfig:
    """Compaction flags and intervals, with the defaults the config parser and agent init install."""

    compression_enabled: bool = True
    compression_in_place: bool = True
    compression_checkpoint_required: bool = False
    max_compression_attempts: int = 3
    # 0 disables idle compaction.
    compression_idle_compact_after_seconds: int = 0
    codex_responses_native_compaction: NativeMode = "auto"
    codex_responses_compact_threshold: Optional[int] = None
    codex_app_server_auto_compaction: str = "native"
    # None: the lock module's own refresh cadence.
    compression_lock_refresh_interval: Optional[float] = None
    compression_activity_heartbeat_interval: float = 60.0
    aux_compression_context_length_config: Optional[int] = None
    config_context_length: Optional[int] = None
    persist_disabled: bool = False
    memory_enabled: bool = False
    user_profile_enabled: bool = False
    delegate_depth: int = 0

    def __post_init__(self) -> None:
        flags = {"compression_enabled": self.compression_enabled, "compression_in_place": self.compression_in_place,
                 "compression_checkpoint_required": self.compression_checkpoint_required,
                 "persist_disabled": self.persist_disabled, "memory_enabled": self.memory_enabled,
                 "user_profile_enabled": self.user_profile_enabled}
        for name, value in flags.items():
            _require(isinstance(value, bool), name, value, "must be a bool")
        attempts = self.max_compression_attempts
        _require(_is_int(attempts) and 1 <= attempts <= MAX_COMPRESSION_ATTEMPTS_CAP,
                 "max_compression_attempts", attempts, f"must be an int in 1..{MAX_COMPRESSION_ATTEMPTS_CAP}")
        idle = self.compression_idle_compact_after_seconds
        _require(_is_int(idle) and idle >= 0, "compression_idle_compact_after_seconds", idle, "must be an int >= 0")
        native = self.codex_responses_native_compaction
        _require(isinstance(native, bool) or native == "auto", "codex_responses_native_compaction", native,
                 "must be a bool or 'auto'")
        windows = {"codex_responses_compact_threshold": self.codex_responses_compact_threshold,
                   "aux_compression_context_length_config": self.aux_compression_context_length_config,
                   "config_context_length": self.config_context_length}
        for name, value in windows.items():
            _require(_optional_positive_int(value), name, value, "must be None or a positive int")
        auto = self.codex_app_server_auto_compaction
        _require(auto in CODEX_APP_SERVER_AUTO_MODES, "codex_app_server_auto_compaction", auto,
                 f"must be one of {sorted(CODEX_APP_SERVER_AUTO_MODES)}")
        refresh = self.compression_lock_refresh_interval
        _require(refresh is None or _positive_seconds(refresh), "compression_lock_refresh_interval", refresh,
                 "must be None or a finite number of seconds > 0")
        heartbeat = self.compression_activity_heartbeat_interval
        _require(_positive_seconds(heartbeat), "compression_activity_heartbeat_interval", heartbeat,
                 "must be a finite number of seconds > 0")
        depth = self.delegate_depth
        _require(_is_int(depth) and depth >= 0, "delegate_depth", depth, "must be an int >= 0")

    @property
    def idle_compaction_enabled(self) -> bool:
        return self.compression_idle_compact_after_seconds > 0

    @property
    def is_delegate(self) -> bool:
        return self.delegate_depth > 0

    def admits_attempt(self, attempts_so_far: int) -> bool:
        """Whether one more compaction attempt fits the turn's budget after ``attempts_so_far``."""
        return self.compression_enabled and max(0, attempts_so_far) < self.max_compression_attempts

    def replace(self, **changes: Any) -> CompactionConfig:
        """A new value with ``changes`` applied and validated (the live-reload path)."""
        return dataclasses.replace(self, **changes)


@dataclass(frozen=True)
class ModelCompression:
    """Exact defaults for the configured model, independent of substring-matched model_thresholds."""

    model: str
    provider: str
    threshold: float | None
    target_ratio: float | None

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ModelCompression | None:
        model = config.get("model")
        if not isinstance(model, dict) or not isinstance(model.get("compression"), dict):
            return None
        settings = model["compression"]
        default = model.get("default") or model.get("model")
        provider = model.get("provider")
        if isinstance(default, dict):
            provider = default.get("provider") or provider
            default = default.get("model") or default.get("default")
        if not isinstance(default, str) or not default.strip():
            return None

        def ratio(key: str) -> float | None:
            value = settings.get(key)
            return float(value) if _is_int(value) or isinstance(value, float) else None

        return cls(default.strip(), str(provider or "").strip().lower(), ratio("threshold"), ratio("target_ratio"))

    def matches(self, model: str, provider: str) -> bool:
        return self.model == model and self.provider in ("", "auto", (provider or "").strip().lower())
