"""``python3 -m scripts.ci.docker_preview <subcommand>``: the steps of the preview workflow.

Every subcommand reads its inputs from environment variables (and ``$GITHUB_EVENT_PATH``),
writes ``$GITHUB_OUTPUT``/``$GITHUB_STEP_SUMMARY`` where it has outputs, and on refusal prints
one ``::error`` line and exits 1.
"""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping

from scripts.ci.docker_preview import gate, membership, oci, plan, pr, publish, stamp

Handler = Callable[[Mapping[str, str]], int]

COMMANDS: dict[str, Handler] = {
    "gate": gate.main,
    "membership": membership.main,
    "resolve-pr": pr.main,
    "plan": plan.main,
    "prepare-context": stamp.main,
    "validate": oci.main,
    "publish": publish.main,
    "admit": lambda env: 0,
    "ack": lambda env: 0,
    "notify": lambda env: 0,
    "finish": lambda env: 0,
}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in COMMANDS:
        print(f"usage: python3 -m scripts.ci.docker_preview {{{','.join(sorted(COMMANDS))}}}", file=sys.stderr)
        return 2
    return COMMANDS[args[0]](os.environ)


if __name__ == "__main__":
    sys.exit(main())
