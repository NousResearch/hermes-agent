"""Container boot reclaims every superseded dependency generation nothing leases (#137116).

stage2 collects before any service starts, so no process the container ran can still use an old
generation. The collector's usual one-day grace kept every generation built in the last day, so a
volume that a day of plugin installs filled stayed full across restarts. A generation a live process
still leases (a ``docker exec`` racing boot) is kept, as always.

Runs the checked-in stage2 block with only ``s6-setuidgid`` stubbed (it drops to the ``hermes`` user
in the image).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli.runtime_state import collect_generations
from tests._fixtures.dependency_generations import make_generations, read_line, spawn_reader, stop_reader

REPO = Path(__file__).resolve().parents[2]
STAGE2_HOOK = REPO / "docker" / "stage2-hook.sh"

LEASE = '''
from hermes_cli.runtime_state import lease_generation
from pm.environments import install_state_dir
lease_generation(install_state_dir(Path(sys.argv[1])) / "environments" / sys.argv[2] / "venv")
say("leased")
sys.stdin.readline()
'''


def _block() -> str:
    text = STAGE2_HOOK.read_text(encoding="utf-8-sig")
    start = text.index("# --- Refresh the dependency generation for this image ---")
    end = text.index("\n", text.index('Warning: dependency refresh failed; continuing"', start)) + 1
    return text[start:end]


def _boot(root: Path, env: dict) -> str:
    if shutil.which("sh") is None:
        pytest.skip("sh not available")
    bin_dir = root / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "s6-setuidgid"  # drop the user argument; the image's venv python is this one
    stub.write_text(f'#!/bin/sh\nshift\nshift\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    stub.chmod(0o755)
    script = f'set -eu\nPATH="{bin_dir}:$PATH"\nINSTALL_DIR="{REPO}"\n' + _block()
    proc = subprocess.run(["sh", "-c", script], capture_output=True, text=True, encoding="utf-8", timeout=120, cwd=REPO,
                          stdin=subprocess.DEVNULL, env=env, check=False)
    assert proc.returncode == 0, proc.stderr
    assert "Warning: dependency refresh failed" not in proc.stdout, proc.stdout + proc.stderr
    return proc.stdout


def test_boot_collects_day_young_superseded_generations_but_never_a_leased_one(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    environments = make_generations(REPO, "superseded", "leased")
    pinned = spawn_reader(REPO, LEASE, home=tmp_path, args=("leased",))
    try:
        assert read_line(pinned) == "leased"
        # Built minutes ago, like the generation a plugin install replaced this morning.
        assert collect_generations(REPO) == [], "the runtime collector keeps day-young generations"
        out = _boot(tmp_path, {**os.environ, "PYTHONPATH": str(REPO)})
        assert "[stage2] collected 1 unused dependency generations" in out, out
        assert not (environments / "superseded").exists()
        assert (environments / "leased").is_dir()
    finally:
        stop_reader(pinned)
