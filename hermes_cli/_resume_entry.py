"""Resume target for OSC 7577 when the running process is an interpreter.

The normal launcher is a shell wrapper that ``exec``s ``python -I -c``. Rex ties
a resume record to that process executable, so a report whose program is the
wrapper is rejected (``program_differs``). The report names this file instead::

    <sys.executable> -I <this file> -p <profile> --tui --resume <session>

It inserts the checkout itself, so the resumed command needs no ``PYTHONPATH``
from the old shell. Closure repair stays on the normal launcher; this path
runs only after a report from a process that already started.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
os.environ.pop("PYTHONHOME", None)
os.environ.pop("PYTHONPATH", None)
sys.path.insert(0, str(_ROOT))
sys._hermes_pin_default_home = True  # type: ignore[attr-defined]

import hermes_bootstrap

from hermes_cli.main import main


if __name__ == "__main__":
    raise SystemExit(main())
