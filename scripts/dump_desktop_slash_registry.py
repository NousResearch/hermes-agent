#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Regenerate apps/desktop/src/lib/desktop-slash-registry.json from COMMAND_REGISTRY,
and restart-phrases.json beside it from ``gateway/restart_phrases.py``.

Run after changing any ``desktop=`` value or alias in ``hermes_cli/commands.py``, or a phrase;
``tests/hermes_cli/test_desktop_slash_registry.py`` fails until the committed
copies match. ``--check`` writes nothing and exits 1 when a committed JSON
differs from what its source renders (the same verdict the pytest gives,
usable from any shell or CI step without pytest).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "apps" / "desktop" / "src" / "lib" / "desktop-slash-registry.json"
PHRASES_OUT = OUT.with_name("restart-phrases.json")


def render() -> str:
    sys.path.insert(0, str(ROOT))
    from hermes_cli.commands import desktop_surface_registry

    return json.dumps(desktop_surface_registry(), indent=2, sort_keys=True) + "\n"


def render_phrases() -> str:
    sys.path.insert(0, str(ROOT))
    from gateway.restart_phrases import RESTART_PHRASES

    return json.dumps(RESTART_PHRASES, indent=2) + "\n"


def check(out: Path = OUT, rendered: str | None = None) -> int:
    """0 when ``out`` matches its source byte-for-byte, else 1 with a hint on stderr."""
    committed = out.read_text(encoding="utf-8-sig") if out.exists() else ""
    if committed == (render() if rendered is None else rendered):
        return 0
    rel = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"{rel} is stale — run scripts/dump_desktop_slash_registry.py", file=sys.stderr)
    return 1


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        return check() | check(PHRASES_OUT, render_phrases())
    if argv:
        print(f"usage: {Path(__file__).name} [--check]", file=sys.stderr)
        return 2
    for out, text in ((OUT, render()), (PHRASES_OUT, render_phrases())):
        out.write_text(text, encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
