"""``python3 -m scripts.ci.docker_preview <subcommand>``: the steps of the preview workflow.

Every subcommand reads its inputs from environment variables (and ``$GITHUB_EVENT_PATH``),
writes ``$GITHUB_OUTPUT``/``$GITHUB_STEP_SUMMARY`` where it has outputs, and on refusal prints
one ``::error`` line and exits 1.

``admit``, ``ack``, ``notify`` and ``finish`` run the admission and PR-comment steps: each gets
the process environment and a GitHub transport bound to ``https://api.github.com`` and
``GH_TOKEN``, and the process exits with exactly the int that step returns (``admit``'s exit
code is the admission marker other runs read, so it is never rewritten here; an exception ends
the process non-zero). Any answer that is not an int exits 1, so a missing ``return`` can never
read as success. The modules are imported when the subcommand runs.
"""
from __future__ import annotations

import importlib
import os
import sys
import time
from collections.abc import Callable, Mapping

from scripts.ci.docker_preview import gate, github, membership, oci, plan, pr, publish, report, stamp

API = "https://api.github.com"

Handler = Callable[[Mapping[str, str]], int]


def _api(env: Mapping[str, str]) -> github.Fetch:
    return github.http_fetch(API, env.get("GH_TOKEN"))


def _step(module: str):
    return importlib.import_module(f"scripts.ci.docker_preview.{module}")


def _admit(env: Mapping[str, str]) -> int:
    return _step("admission").main(env, _api(env), time.monotonic)


def _ack(env: Mapping[str, str]) -> int:
    return _step("comments").main_ack(env, _api(env))


def _notify(env: Mapping[str, str]) -> int:
    return _step("comments").main_notify(env, _api(env))


def _finish(env: Mapping[str, str]) -> int:
    return _step("comments").main_finish(env, _api(env))


COMMANDS: dict[str, Handler] = {
    "gate": gate.main,
    "membership": membership.main,
    "resolve-pr": pr.main,
    "plan": plan.main,
    "prepare-context": stamp.main,
    "validate": oci.main,
    "publish": publish.main,
    "report": report.main,
    "verdict": report.verdict,
    "admit": _admit,
    "ack": _ack,
    "notify": _notify,
    "finish": _finish,
}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in COMMANDS:
        print(f"usage: python3 -m scripts.ci.docker_preview {{{','.join(sorted(COMMANDS))}}}", file=sys.stderr)
        return 2
    result = COMMANDS[args[0]](os.environ)
    return result if type(result) is int else 1


if __name__ == "__main__":
    sys.exit(main())
