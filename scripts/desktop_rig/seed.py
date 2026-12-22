"""Fake homes for a run: each app leg sees the machines pre-saved, every home uses the fake model."""

from __future__ import annotations

import json
from pathlib import Path

from pm.environments import install_key, installs_root


def model_config(provider_port: int) -> str:
    """config.yaml for a rig home: the loopback fake model, no title calls, no telemetry."""
    return f"""model:
  provider: custom
  base_url: http://127.0.0.1:{provider_port}/v1
  api_key: fake
  default: fake-model
  context_length: 131072
agent:
  api_max_retries: 1
auxiliary:
  title_generation:
    enabled: false
nous:
  guest: false
telemetry:
  shared_metrics:
    enabled: false
    send: false
    offer_version: 2
"""


def home_dirs(root: Path) -> dict[str, Path]:
    """The per-process isolation dirs: HOME, HERMES_HOME, XDG config/state/runtime, gateway locks."""
    dirs = {"home": root / "home", "hermes_home": root / "home" / ".hermes", "xdg_config": root / "xdg",
            "xdg_state": root / "state", "xdg_runtime": root / "run", "locks": root / "locks"}
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    dirs["xdg_runtime"].chmod(0o700)
    return dirs


def isolated_env(dirs: dict[str, Path], runtime_dir: Path) -> dict[str, str]:
    return {
        "HOME": str(dirs["home"]), "HERMES_HOME": str(dirs["hermes_home"]),
        "XDG_CONFIG_HOME": str(dirs["xdg_config"]), "XDG_STATE_HOME": str(dirs["xdg_state"]),
        "XDG_RUNTIME_DIR": str(dirs["xdg_runtime"]), "HERMES_GATEWAY_LOCK_DIR": str(dirs["locks"]),
        # PM's tool store stays the real one: a fake home must not re-download node/uv/python.
        "HERMES_RUNTIME_DIR": str(runtime_dir), "LANG": "C.UTF-8", "PATH": "/usr/bin:/bin",
    }


def seed_home(dirs: dict[str, Path], provider_port: int) -> None:
    (dirs["hermes_home"] / "config.yaml").write_text(model_config(provider_port), encoding="utf-8")


def seed_app_user_data(user_data: Path, machines: list[dict], size: tuple[int, int]) -> None:
    """Electron userData with every machine saved as a token connection; local stays primary."""
    user_data.mkdir(parents=True, exist_ok=True)
    width, height = size
    (user_data / "window-state.json").write_text(json.dumps(
        {"x": 0, "y": 0, "width": width, "height": height, "isMaximized": False, "boundsCapturedFullScreen": False}))
    connections = [{"id": m["id"], "kind": "remote", "label": m["label"], "url": f"http://127.0.0.1:{m['port']}",
                    "authMode": "token", "token": {"encoding": "plain", "value": m["token"]}} for m in machines]
    registry = {"version": 2, "primary": "local", "launchMode": "primary", "lastUsed": "local",
                "connections": connections}
    path = user_data / "connections.json"
    path.write_text(json.dumps(registry, indent=1), encoding="utf-8")
    path.chmod(0o600)


def link_install_record(hermes_home: Path, tree: Path) -> None:
    """Point the fake home at *tree*'s own PM install record.

    Desktop's "Desktop app" row runs ``<tree>/.hermes/bin/hermes --version`` with the app's
    HERMES_HOME, and the launcher looks up ``<HERMES_HOME>/installs/<key>`` for the committed
    env; a fake home has none, so the launcher exits ("no dependency environment is committed")
    and the row reads "Version unavailable". The record is the tree's own (the rig activated it),
    never another checkout's.
    """
    key = install_key(tree)
    record = installs_root() / key
    if record.is_dir():
        (hermes_home / "installs").mkdir(parents=True, exist_ok=True)
        (hermes_home / "installs" / key).symlink_to(record, target_is_directory=True)
