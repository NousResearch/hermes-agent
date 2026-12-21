"""Opt-in ``hermes_home`` fixture wrapping the per-test isolated ``HERMES_HOME``.

Provides real YAML/env writers so tests drive ``load_config`` / ``load_config_readonly`` and
``hermes_time`` through real files instead of monkeypatching config loaders or module paths.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from tests.fakes.fake_llm_provider import FakeLLMServer


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


class HermesHome(os.PathLike[str]):
    """Scoped handle to the current test's isolated ``HERMES_HOME`` directory."""

    def __init__(self, path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.path = path
        self._monkeypatch = monkeypatch
        self._timezone_touched = False

    @property
    def config_path(self) -> Path:
        return self.path / "config.yaml"

    @property
    def env_path(self) -> Path:
        return self.path / ".env"

    def __fspath__(self) -> str:
        return str(self.path)

    def __str__(self) -> str:
        return str(self.path)

    def __truediv__(self, part: str | Path) -> Path:
        return self.path / part

    def write_config(self, data: dict[str, Any], *, merge: bool = True) -> Path:
        """Write ``config.yaml`` (deep-merging existing keys by default)."""
        import hermes_yaml as yaml  # deferred: the root conftest imports this module in every test process

        current: dict[str, Any] = {}
        if merge and self.config_path.exists():
            loaded = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                current = loaded
        payload = _deep_merge(current, data) if merge else dict(data)
        self.config_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return self.config_path

    def write_env(self, values: dict[str, str], *, export: bool = False) -> Path:
        """Write key=value lines into ``.env`` (optionally mirroring into ``os.environ``)."""
        existing: dict[str, str] = {}
        if self.env_path.exists():
            for raw_line in self.env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    existing[k.strip()] = v.strip()
        existing.update(values)
        self.env_path.write_text(
            "".join(f"{k}={v}\n" for k, v in existing.items()),
            encoding="utf-8",
        )
        if export:
            for k, v in values.items():
                self._monkeypatch.setenv(k, v)
        return self.env_path

    def set_timezone(self, iana_tz: str, *, via_env: bool = False) -> None:
        """Configure the active timezone via config.yaml or ``HERMES_TIMEZONE`` and reset cache."""
        import hermes_time

        self._timezone_touched = True
        if via_env:
            self._monkeypatch.setenv("HERMES_TIMEZONE", iana_tz)
        else:
            self._monkeypatch.delenv("HERMES_TIMEZONE", raising=False)
            self.write_config({"timezone": iana_tz})
        hermes_time.reset_cache()

    def point_to_llm(
        self,
        server: FakeLLMServer,
        *,
        api_key: str = "sk-fake-test",
        transient_retries: int = 0,
        extra_config: dict[str, Any] | None = None,
    ) -> Path:
        """Route model and auxiliary requests to ``server`` with fast fail-closed retries."""
        from hermes_cli.observability.shared_metrics_consent import OFFER_VERSION
        from tests.fakes.fake_llm_provider import MODEL_ID

        cfg: dict[str, Any] = {
            "model": {
                "provider": "custom",
                "base_url": server.base_url,
                "default": MODEL_ID,
                "context_length": 128_000,
            },
            "agent": {"api_max_retries": 1},
            "auxiliary": {"transient_retries": transient_retries},
            "telemetry": {
                "shared_metrics": {
                    "enabled": False,
                    "send": False,
                    "offer_version": OFFER_VERSION,
                },
            },
        }
        if extra_config:
            cfg = _deep_merge(cfg, extra_config)
        self.write_config(cfg, merge=True)
        self.write_env({"OPENAI_API_KEY": api_key}, export=True)
        return self.config_path


@pytest.fixture
def hermes_home(monkeypatch: pytest.MonkeyPatch) -> HermesHome:
    """Isolated ``HERMES_HOME`` helper backed by ``_hermetic_environment``."""
    home = HermesHome(Path(os.environ["HERMES_HOME"]), monkeypatch)
    yield home
    if home._timezone_touched:
        import hermes_time

        hermes_time.reset_cache()
