"""``/memagent`` — the control surface for the memory sub-agent.

The command only reads or edits local files, so it is registered with
``busy_policy="dispatch"`` and stays responsive while a long turn is running.
"""

from __future__ import annotations

from typing import Any, Callable

USAGE = """\
/memagent                     wake the memory sub-agent for this project
/memagent off                 stop injecting and curating memory here
/memagent status              activation, sub-agent model, counts and paths
/memagent show [query]        preview the packet the next turn would receive
/memagent distill             promote reinforced project entries into the shared book
/memagent forget <id>         delete one project-book entry
/memagent forget global <id>  delete one shared-book entry
/memagent path                print the project key and store locations

Configuration (config.yaml):
  auxiliary:
    memagent:
      provider: custom        # or openrouter / anthropic / ollama / ...
      model: qwen2.5-3b-instruct
      base_url: http://127.0.0.1:11434/v1
      api_key: ollama
      timeout: 120
"""


class Commands:
    """Parses ``/memagent <verb> ...`` and calls the runtime."""

    def __init__(self, runtime: Any) -> None:
        self._runtime = runtime
        self._table: dict[str, Callable[..., str]] = {
            "on": self._on,
            "enable": self._on,
            "off": self._off,
            "disable": self._off,
            "status": self._status,
            "show": self._show,
            "preview": self._show,
            "distill": self._distill,
            "forget": self._forget,
            "path": self._path,
            "paths": self._path,
            "help": self._help,
        }

    def __call__(self, raw_args: str = "", *, session_id: str = "", **_context: Any) -> str:
        return self.handle(raw_args or "", session_id=session_id or "session")

    def handle(self, raw_args: str, *, session_id: str) -> str:
        args = raw_args.split()
        if not args:
            return self._runtime.activate(True)
        verb = args[0].lower()
        handler = self._table.get(verb)
        if handler is None:
            return f"unknown memagent command: {verb}\n\n{USAGE}"
        return handler(args[1:], session_id)

    # ------------------------------------------------------------------
    # Verbs
    # ------------------------------------------------------------------

    def _on(self, _args: list[str], _session_id: str) -> str:
        return self._runtime.activate(True)

    def _off(self, _args: list[str], _session_id: str) -> str:
        return self._runtime.activate(False)

    def _status(self, _args: list[str], session_id: str) -> str:
        return self._runtime.status(session_id)

    def _show(self, args: list[str], session_id: str) -> str:
        return self._runtime.preview(session_id, " ".join(args))

    def _distill(self, _args: list[str], _session_id: str) -> str:
        return self._runtime.distill()

    def _path(self, _args: list[str], _session_id: str) -> str:
        return self._runtime.paths()

    def _help(self, _args: list[str], _session_id: str) -> str:
        return USAGE

    def _forget(self, args: list[str], _session_id: str) -> str:
        if not args:
            return "usage: /memagent forget [global] <entry-id>"
        shared = args[0].lower() == "global"
        entry_id = args[1] if shared and len(args) > 1 else args[0]
        if not entry_id:
            return "usage: /memagent forget [global] <entry-id>"
        return self._runtime.forget(entry_id, shared=shared)
