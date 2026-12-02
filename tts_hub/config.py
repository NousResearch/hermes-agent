"""Shared tts-hub settings, persisted as one JSON every profile can read.

Home resolution: ``TTS_HUB_HOME`` env (tests/override) > ``HERMES_HOME`` env > ``~/.hermes``,
then ``/tts-hub``. All profiles share ONE home: profile identity travels in the command's
``--profile`` argument, never in per-profile directories.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict

from tts_hub.modes import SpeakMode, parse_mode

CONFIG_FILENAME = "config.json"
VERSION = 1

DEFAULT_PROFILE_ENGINE = "edge"
DEFAULT_EDGE_VOICE = "ja-JP-NanamiNeural"

GLOBAL_DEFAULTS: dict[str, Any] = {
    "mode": "MANUAL",
    "engine_order": ["edge", "aivis"],
    "edge": {
        "voice": DEFAULT_EDGE_VOICE,
        "timeout_seconds": 8,
    },
    "aivis": {
        "base_url": "http://127.0.0.1:10101",
        "engine_path": "",
        "cpu_num_threads": 4,
        "start_timeout_seconds": 240,
        "idle_stop_seconds": 300,
        "default_speaker": "",
    },
    "playback": {
        "volume_db": -6.0,
        "ffplay_path": "",
    },
    "cache": {
        "enabled": True,
        "max_bytes": 200 * 1024 * 1024,
        "ttl_days": 7,
    },
}

PROFILE_DEFAULTS: dict[str, Any] = {
    "mode": "MANUAL",
    "engine": DEFAULT_PROFILE_ENGINE,
    "voice": DEFAULT_EDGE_VOICE,
    "aivis_speaker": "",
    "aivis_style": "",
    "speed": 1.0,
    "pitch": 0.0,
    "volume": 1.0,
    "always_local": False,
}


@dataclasses.dataclass(frozen=True)
class GlobalConfig:
    mode: str
    engine_order: tuple
    edge: dict[str, Any]
    aivis: dict[str, Any]
    playback: dict[str, Any]
    cache: dict[str, Any]

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GlobalConfig:
        merged = copy.deepcopy(GLOBAL_DEFAULTS)
        merged.update(raw or {})
        return cls(
            mode=str(merged["mode"]).upper(),
            engine_order=tuple(merged["engine_order"]),
            edge=dict(merged["edge"]),
            aivis=dict(merged["aivis"]),
            playback=dict(merged["playback"]),
            cache=dict(merged["cache"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "engine_order": list(self.engine_order),
            "edge": dict(self.edge),
            "aivis": dict(self.aivis),
            "playback": dict(self.playback),
            "cache": dict(self.cache),
        }


@dataclasses.dataclass(frozen=True)
class ProfileConfig:
    name: str
    mode: str
    engine: str
    voice: str
    aivis_speaker: str
    aivis_style: str
    speed: float
    pitch: float
    volume: float
    always_local: bool

    @classmethod
    def from_dict(cls, name: str, raw: dict[str, Any]) -> ProfileConfig:
        merged = copy.deepcopy(PROFILE_DEFAULTS)
        merged.update(raw or {})
        return cls(
            name=name,
            mode=str(merged["mode"]).upper(),
            engine=str(merged["engine"]),
            voice=str(merged["voice"]),
            aivis_speaker=str(merged["aivis_speaker"]),
            aivis_style=str(merged["aivis_style"]),
            speed=float(merged["speed"]),
            pitch=float(merged["pitch"]),
            volume=float(merged["volume"]),
            always_local=bool(merged["always_local"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "engine": self.engine,
            "voice": self.voice,
            "aivis_speaker": self.aivis_speaker,
            "aivis_style": self.aivis_style,
            "speed": self.speed,
            "pitch": self.pitch,
            "volume": self.volume,
            "always_local": self.always_local,
        }


@dataclasses.dataclass(frozen=True)
class HubConfig:
    global_: GlobalConfig
    profiles: dict[str, ProfileConfig]

    @property
    def speak_mode(self) -> SpeakMode:
        return parse_mode(self.global_.mode)


def home() -> Path:
    """The one shared tts-hub data dir (config.json, cache/, errors.log, playback state)."""
    override = os.environ.get("TTS_HUB_HOME", "").strip()
    if override:
        base = Path(override)
    else:
        hermes_home = os.environ.get("HERMES_HOME", "").strip()
        base = (
            Path(hermes_home)
            if hermes_home
            else Path.home()
            / ".hermes"  # health: allow HX001 -- standalone hub (no hermes_constants): env-first, platform default as last resort; shared dir is by design
        )
    return base / "tts-hub"


def load_config() -> HubConfig:
    path = home() / CONFIG_FILENAME
    raw: dict[str, Any] = {}
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
    profiles = {
        name: ProfileConfig.from_dict(name, val)
        for name, val in (raw.get("profiles") or {}).items()
    }
    return HubConfig(
        global_=GlobalConfig.from_dict(raw.get("global")), profiles=profiles
    )


def profile_config(cfg: HubConfig, name: str) -> ProfileConfig:
    """Explicit assignment when registered; sensible shared defaults when not."""
    registered = cfg.profiles.get(name)
    if registered is not None:
        return registered
    return ProfileConfig.from_dict(name, None)


def save_profile(cfg: HubConfig, name: str, **updates: Any) -> HubConfig:
    """Merge updates into one profile and persist atomically; returns the new config."""
    current = profile_config(cfg, name)
    merged = current.to_dict()
    merged.update(updates)
    updated = ProfileConfig.from_dict(name, merged)
    path = home() / CONFIG_FILENAME
    raw: dict[str, Any] = {}
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
    profiles = raw.get("profiles") or {}
    profiles[name] = updated.to_dict()
    raw["version"] = VERSION
    raw["profiles"] = profiles
    raw.setdefault("global", cfg.global_.to_dict())
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(raw, fh, ensure_ascii=False, indent=2)
    os.replace(tmp_name, path)
    return load_config()
