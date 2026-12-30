"""Fakes shared by the memagent tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any


class FakeLlm:
    """Stands in for ``PluginLlm``: returns a fixed reply and records every call."""

    def __init__(self, reply: str = "{}") -> None:
        self.reply = reply
        self.error: Exception | None = None
        self.calls: list[dict[str, Any]] = []

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> SimpleNamespace:
        self.calls.append({"messages": messages, **kwargs})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.reply)


class FakeCtx:
    """The slice of ``PluginContext`` the runtime uses."""

    def __init__(
        self, settings: dict[str, Any] | None = None, llm: FakeLlm | None = None,
        redact: Any = None,
    ) -> None:
        self.settings = dict(settings or {})
        self.llm = llm or FakeLlm()
        self._redact = redact
        self.aux_tasks: dict[str, dict[str, Any]] = {}
        self.hooks: dict[str, Any] = {}
        self.commands: dict[str, Any] = {}
        self.unload: list[Any] = []

    def get_config(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def redact_text(self, text: str, **_kwargs: Any) -> str:
        return self._redact(text) if self._redact is not None else text

    def register_auxiliary_task(self, key: str, **kwargs: Any) -> None:
        self.aux_tasks[key] = kwargs

    def register_hook(self, name: str, callback: Any, **_kwargs: Any) -> None:
        self.hooks[name] = callback

    def register_command(self, name: str, handler: Any, **_kwargs: Any) -> None:
        self.commands[name] = handler

    def on_unload(self, callback: Any) -> None:
        self.unload.append(callback)


def make_project(root: Path) -> Path:
    """A directory that looks like a workspace root."""
    (root / ".git").mkdir(parents=True, exist_ok=True)
    return root


def curation_reply(**overrides: Any) -> str:
    payload = {
        "goal": "Ship the parser",
        "add": [{
            "subproblem": "Parser drops trailing commas",
            "action": "Updated the tokenizer",
            "outcome": "All parser tests pass",
            "status": "resolved",
            "refs": ["parser/tok.py:42"],
        }],
        "project": [{
            "kind": "convention",
            "text": "Run scripts/run_tests.sh, never bare pytest.",
        }],
        "global": [],
        "fold": [],
        "flush": [],
        "drop": [],
    }
    payload.update(overrides)
    return json.dumps(payload)
