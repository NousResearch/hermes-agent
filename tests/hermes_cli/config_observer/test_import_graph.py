"""Importing the observer capability pulls in none of the mutable config graph.

``hermes_cli.config`` reads config at import time (backend bootstrap, env publication); the secret
scope, the dotenv loader and the remote backend plugin all have I/O or lifecycle edges. A fresh
interpreter importing every observer module must load none of them.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FORBIDDEN = ("hermes_cli.config", "hermes_cli.config_effective", "agent.secret_scope", "agent.runtime_scope",
             "hermes_cli.env_loader", "hermes_cli.profiles_run_elsewhere", "plugins.config_backends.remote",
             "hermes_cli.config_backups", "hermes_logging")


def test_observer_modules_import_no_mutable_config_graph():
    code = ("import json, sys\n"
            "import hermes_cli.config_observer, hermes_cli.config_observer.file, hermes_cli.config_observer.published\n"
            "print(json.dumps(sorted(sys.modules)))\n")
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120, check=False,
                            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"})
    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout.splitlines()[-1]))
    assert sorted(name for name in FORBIDDEN if name in loaded) == []
