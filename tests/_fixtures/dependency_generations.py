"""Lease-managed dependency generations on disk, and real processes that boot on (and lease) them.

A generation here is the layout PM publishes (``installs/<key>/environments/<id>/venv`` plus the
``.lease-managed`` marker), selected through the install's ``facts.json`` exactly as PM commits it.
Its site-packages holds one ``.pth`` that adds this interpreter's own site-packages, so a reader that
``activate_dependencies`` switched onto it can still import the app (uvicorn, fastapi, ...).
"""

from __future__ import annotations

import json
import os
import queue
import site
import subprocess
import sys
import threading
from pathlib import Path

from pm.environments import install_state_dir, runtime_facts_path, site_packages

REPO_ROOT = Path(__file__).resolve().parents[2]

# Prepended to every reader: boot on the selected generation the way hermes_bootstrap does, then
# report on fd 1 (tui_gateway.server rebinds sys.stdout to stderr when it is imported).
READER_PRELUDE = '''
import os, sys
from pathlib import Path
from pm.environments import activate_dependencies
activate_dependencies(Path(sys.argv[1]))
def say(line):
    os.write(1, (line + "\\n").encode())
'''


def make_generations(repo: Path, *names: str) -> Path:
    """Create lease-managed generations ``names`` for *repo*; returns its ``environments`` dir."""
    environments = install_state_dir(repo) / "environments"
    real = [path for path in (*site.getsitepackages(), site.getusersitepackages()) if os.path.isdir(path)]
    for name in names:
        venv = environments / name / "venv"
        venv.mkdir(parents=True)
        version = sys.version_info
        (venv / "pyvenv.cfg").write_text(f"version = {version.major}.{version.minor}.{version.micro}\n",
                                         encoding="utf-8")
        packages = site_packages(venv)
        packages.mkdir(parents=True)
        (packages / "_test_interpreter.pth").write_text(
            "".join(f"import site; site.addsitedir({path!r})\n" for path in real), encoding="utf-8")
        (venv.parent / ".lease-managed").touch()
    return environments


def select(repo: Path, name: str) -> None:
    """Commit generation *name* as the install's selection (what a finished sync writes)."""
    environment = install_state_dir(repo) / "environments" / name / "venv"
    runtime_facts_path(repo).write_text(
        json.dumps({"packages": {"venv": {"environment": str(environment)}}}), encoding="utf-8")


def spawn_reader(repo: Path, body: str, *, home: Path, args: tuple[str, ...] = ()) -> subprocess.Popen:
    """A real process that boots on *repo*'s selected generation, then runs *body* (``sys.argv[2:]`` = *args*)."""
    env = {**os.environ, "HOME": str(home)}
    child = subprocess.Popen([sys.executable, "-c", READER_PRELUDE + body, str(repo), *args], cwd=REPO_ROOT, env=env,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    lines: queue.Queue = queue.Queue()

    def pump() -> None:
        for line in child.stdout:
            lines.put(line.strip())
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    child.lines = lines
    return child


def read_line(child: subprocess.Popen, timeout: float = 60.0) -> str:
    """The reader's next report; on EOF or timeout, its stderr so a crash shows why."""
    try:
        line = child.lines.get(timeout=timeout)
    except queue.Empty:
        child.kill()
        line = None
    if line is None:
        child.wait(timeout=30)
        raise AssertionError(f"reader exited {child.returncode} without reporting: {child.stderr.read()[-4000:]}")
    return line


def stop_reader(child: subprocess.Popen) -> None:
    if child.poll() is None:
        child.kill()
    child.wait(timeout=30)
