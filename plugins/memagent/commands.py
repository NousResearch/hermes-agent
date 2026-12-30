"""``/memagent`` — the control surface for the memory sub-agent.

The command only reads or edits local files, so it is registered with
``busy_policy="dispatch"`` and stays responsive while a long turn is running.
"""

from __future__ import annotations

from typing import Any, Callable

USAGE = """\
/memagent                     wake the memory sub-agent for this project
/memagent off                 stop injecting and curating memory here
/memagent status              activation, sub-agent model, counts and store path
/memagent show [query]        the numbered packet the next turn would receive
/memagent list [global]       every entry, numbered from 1
/memagent forget <number>     delete entry #number from this project's book
/memagent forget global <number>  delete entry #number from the shared book
/memagent distill             promote reinforced project entries into the shared book now
/memagent path                project key and store locations
/memagent help                this text

Deleting an entry is two steps:
  /memagent list            ->  3 project entries (delete one with /memagent forget <number>):
                                   1.  [fact] hits=2 conf=0.70  run_tests uses .venv-test
                                   2.  [convention] hits=0 conf=0.60  commit messages are english
  /memagent forget 1        ->  forgot 1 project entry

`/memagent show` prints the same numbers, so an entry you only see there can be deleted
directly. A full id, a unique id prefix, or a unique text fragment also work as the target.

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
            "list": self._list,
            "ls": self._list,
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

    def _list(self, args: list[str], _session_id: str) -> str:
        shared = bool(args) and args[0].lower() == "global"
        return self._runtime.list_entries(shared=shared)

    def _forget(self, args: list[str], _session_id: str) -> str:
        shared = bool(args) and args[0].lower() == "global"
        target = " ".join(args[1:] if shared else args)
        if not target:
            flag = " global" if shared else ""
            return (f"usage: /memagent forget{flag} <number>\n"
                    f"  /memagent list{flag} prints the numbered entries first")
        return self._runtime.forget(target, shared=shared)
