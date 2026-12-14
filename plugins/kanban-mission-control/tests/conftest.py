"""Make ``import plugin_api`` resolve to this plugin's dashboard module."""

import sys
from pathlib import Path

_DASHBOARD = Path(__file__).resolve().parents[1] / "dashboard"
if str(_DASHBOARD) not in sys.path:
    sys.path.insert(0, str(_DASHBOARD))
