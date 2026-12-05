"""Register the optional Hermes ChatKit server."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

from hermes_state import get_hermes_home


def register(ctx):
    ctx.register_cli_command("chatkit", "Serve the ChatKit API for a Hermes Webapp", _add_arguments, _run_chatkit)


def _add_arguments(parser):
    parser.add_argument("--upstream", metavar="URL", required=True, help="Hermes Webapp base URL")
    parser.add_argument("--port", type=int, default=8765, help="ChatKit port (default 8765)")


def _run_chatkit(args):
    app = Path(__file__).resolve().parent
    uv = shutil.which("uv")
    if not uv:
        print("Install uv to launch the optional ChatKit environment.", file=sys.stderr)
        return 1
    if not 1 <= args.port <= 65535:
        print("Choose a valid ChatKit port.", file=sys.stderr)
        return 1
    try:
        # The Hermes CLI may have added packages from a different interpreter.
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        home = get_hermes_home()
        env["HERMES_HOME"] = str(home)
        venv = home / "cache" / "chatkit" / ".venv"
        env["UV_PROJECT_ENVIRONMENT"] = str(venv)
        setup = subprocess.run([uv, "--no-config", "sync", "--locked", "--no-dev"], cwd=app, env=env,
                               timeout=300)
        if setup.returncode:
            return setup.returncode
        python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        entry = ["launch.py", "--port", str(args.port), "--upstream", args.upstream]
        return subprocess.run([str(python), *entry], cwd=app, env=env).returncode  # health: allow HX006 -- foreground server runs until stopped
    except subprocess.TimeoutExpired:
        print("Timed out while preparing the ChatKit environment.", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
