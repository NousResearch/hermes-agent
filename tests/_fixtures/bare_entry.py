"""A store Python as a PM install starts it: no site-packages, and a committed dependency environment
in a temp ``HERMES_HOME`` as the only way to reach the packages.

A test module assigns the fixtures it uses to its own names.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pm.environments import install_state_dir, runtime_facts_path, site_packages

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def committed_home(tmp_path, monkeypatch):
    """A temp ``HERMES_HOME`` whose install state commits a dependency generation for REPO.

    The generation's site-packages carries a ``.pth`` naming this interpreter's own package
    directories, so activating it (and only activating it) makes the real dependencies importable.
    """
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    venv = install_state_dir(REPO) / "environments" / "gen" / "venv"
    venv.mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text(
        "version = {}.{}.{}\n".format(*sys.version_info[:3]), encoding="utf-8")
    packages = site_packages(venv)
    packages.mkdir(parents=True)
    dirs = [p for p in sys.path if p and Path(p).is_dir() and Path(p).resolve() != REPO]
    (packages / "hermes-test-deps.pth").write_text("\n".join(dirs) + "\n", encoding="utf-8")
    return home, _commit(home, venv)


@pytest.fixture
def uncommittable_home(tmp_path, monkeypatch):
    """A temp ``HERMES_HOME`` whose committed generation is gone, so activation cannot succeed."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    install_state_dir(REPO).mkdir(parents=True)
    return home, _commit(home, install_state_dir(REPO) / "environments" / "missing" / "venv")


def _commit(home, venv):
    runtime_facts_path(REPO).write_text(
        json.dumps({"packages": {"venv": {"environment": str(venv)}}}), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    env["HERMES_HOME"] = str(home)
    return env


def module_argv(module, *args):
    """``-S``: no site-packages; ``-P``: the working directory stays off the import path."""
    return [sys.executable, "-S", "-P", "-m", module, *args]


def sandbox_env(env, tmp_path):
    """*env* with only the repository importable, and the user's folders under *tmp_path*."""
    user, scratch = tmp_path / "user", tmp_path / "scratch"
    user.mkdir(exist_ok=True)
    scratch.mkdir(exist_ok=True)
    return {**env, "PYTHONPATH": str(REPO), "HOME": str(user), "USERPROFILE": str(user),
            "XDG_STATE_HOME": str(user / "state"), **dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(scratch))}


def run_module(module, *args, env, cwd, stdin=""):
    return subprocess.run(module_argv(module, *args), input=stdin, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=env, cwd=cwd, timeout=120, check=False)
