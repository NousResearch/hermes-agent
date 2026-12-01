#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Regenerate apps/shared/src/slash-exec-verdicts.json: for every registry command and alias, whether
the shared gateway's slash.exec runs the bare command for a local session (``command_verdict``).

The client tests (ui-tui, apps/desktop) read it as the owner's truth: a command a client offers and
forwards to slash.exec must be one the owner runs. It is the same value ``commands.catalog`` serves as
``slash_exec``. ``tests/hermes_cli/test_slash_exec_verdicts.py`` fails until the committed copy matches;
``--check`` writes nothing and exits 1 on drift.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "apps" / "shared" / "src" / "slash-exec-verdicts.json"


def verdicts() -> dict[str, bool]:
    sys.path.insert(0, str(ROOT))
    from gateway.session_commands import command_verdict
    from hermes_cli.commands import COMMAND_REGISTRY

    return {f"/{key}": command_verdict(cmd.name) != "refused"
            for cmd in COMMAND_REGISTRY for key in (cmd.name, *cmd.aliases)}


def render() -> str:
    return json.dumps(verdicts(), indent=2, sort_keys=True) + "\n"


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        committed = OUT.read_text(encoding="utf-8-sig") if OUT.exists() else ""
        if committed == render():
            return 0
        print(f"{OUT.relative_to(ROOT)} is stale — run scripts/dump_slash_exec_verdicts.py", file=sys.stderr)
        return 1
    if argv:
        print(f"usage: {Path(__file__).name} [--check]", file=sys.stderr)
        return 2
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
