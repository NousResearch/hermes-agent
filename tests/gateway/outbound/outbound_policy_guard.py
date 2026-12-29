"""A real ``pre_outbound_send_policy`` plugin for tests, loaded through plugin discovery.

``install_guard`` writes it under ``<HERMES_HOME>/plugins/`` and enables it; the returned handle
sets what the callback does and reads back what it was asked.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

_SOURCE = '''
import asyncio, json, pathlib, time

HERE = pathlib.Path(__file__).parent


def policy(**payload):
    with (HERE / "asked.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, sort_keys=True) + "\\n")  # json: the payload must be plain data
    mode = (HERE / "mode").read_text(encoding="utf-8").strip()
    if mode == "raise":
        raise RuntimeError("policy backend down")
    if mode == "cancel" or mode == "cancel-chat:" + payload["chat_id"]:
        raise asyncio.CancelledError()
    if mode == "block-without-message":
        return {"action": "block"}
    if mode.startswith("sleep:"):
        time.sleep(float(mode.split(":", 1)[1]))
        return None
    if mode.startswith("block-chat:"):
        if payload["chat_id"] != mode.split(":", 1)[1]:
            return None
        mode = "block"
    if mode == "block":
        return {"action": "block", "message": "not an approved destination"}
    return None


def register(ctx):
    ctx.register_hook("pre_outbound_send_policy", policy)
'''


class Guard:
    def __init__(self, plugin_dir: Path) -> None:
        self._dir = plugin_dir

    def mode(self, mode: str) -> None:
        """``allow``, ``block``, ``block-chat:<chat_id>``, ``block-without-message``, ``raise``, ``cancel``,
        ``cancel-chat:<chat_id>`` or ``sleep:<seconds>``."""
        (self._dir / "mode").write_text(mode, encoding="utf-8")

    @property
    def asked(self) -> list[dict]:
        log = self._dir / "asked.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def install_guard(mode: str = "allow") -> Guard:
    home = Path(os.environ["HERMES_HOME"])
    plugin_dir = home / "plugins" / "send_guard"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        "name: send_guard\nversion: 0.1.0\ndescription: test send policy\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(_SOURCE, encoding="utf-8")
    with (home / "config.yaml").open("a", encoding="utf-8") as fh:  # the per-test home starts without one
        fh.write("plugins:\n  enabled:\n    - send_guard\n")
    guard = Guard(plugin_dir)
    guard.mode(mode)
    return guard
