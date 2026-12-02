"""Standalone launcher for the Hermes command provider: any interpreter works.

Hermes ``tts.providers.<name>.command`` cannot rely on the CWD or ``python -m`` package
resolution, so this file bootstraps ``sys.path`` from its own location and calls the CLI.
"""

import sys
from pathlib import Path

_PACKAGE_PARENT = Path(__file__).resolve().parent.parent
if str(_PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(_PACKAGE_PARENT))

from tts_hub.cli import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
