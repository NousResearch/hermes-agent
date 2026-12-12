"""Module entrypoint for ``python3 -m scripts.ci.flake_watchdog``."""

from __future__ import annotations

from scripts.ci.flake_watchdog.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
