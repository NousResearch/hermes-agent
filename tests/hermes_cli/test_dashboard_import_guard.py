"""The dashboard backend must never import from its working directory.

Desktop spawns that backend as ``python -m hermes_cli.main serve`` with ``cwd`` set
to the user's home (Desktop) or workspace (source backend), and ``python -m`` puts
the *absolute* working directory at ``sys.path[0]`` — ``""`` only appears for
``-c``/interactive runs. A leftover ``~/email_validator.py`` therefore shadowed
pydantic's optional ``email-validator`` dependency and the backend died on its first
``import fastapi`` with ``PackageNotFoundError: No package metadata was found for
email-validator``, reported as "fastapi + uvicorn are missing".

Two behaviours are pinned here:

1. ``hermes_bootstrap.harden_import_path`` drops every ``sys.path`` entry that
   resolves to the working directory — the absolute ``python -m`` form included —
   and still relocates the Hermes root to the front, so a launch *from* the checkout
   keeps importing the checkout.
2. ``main_dep_hints.stray_module_collision_message`` names what really failed when
   the web stack raises something other than a missing fastapi/uvicorn, instead of
   sending the user after a ``hermes pm install`` that cannot change anything.
"""

from __future__ import annotations

import builtins
import importlib.metadata
import json
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

import hermes_bootstrap
from hermes_cli.main_dep_hints import stray_module_collision_message

REPO_ROOT = Path(hermes_bootstrap.__file__).resolve().parent


# ---------------------------------------------------------------------------
# harden_import_path: the working directory leaves sys.path
# ---------------------------------------------------------------------------

def test_harden_import_path_drops_the_absolute_cwd_entry(monkeypatch, tmp_path):
    """``python -m`` puts the absolute cwd on ``sys.path[0]``; it must go."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(sys, "path", [str(workspace), "/keep/me", str(REPO_ROOT)])

    hermes_bootstrap.harden_import_path(str(REPO_ROOT))

    assert str(workspace) not in sys.path
    assert "/keep/me" in sys.path
    assert sys.path[0] == str(REPO_ROOT)


def test_harden_import_path_keeps_the_checkout_root_when_it_is_the_cwd(monkeypatch):
    """A launch from the checkout itself keeps importing the checkout.

    Dropping the cwd must not drop the Hermes root: Desktop's source backend runs
    an interpreter that need not have the checkout installed, and the root relocated
    to ``sys.path[0]`` is then the only way its modules import.
    """
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr(sys, "path", [str(REPO_ROOT), "/usr/lib/python"])

    hermes_bootstrap.harden_import_path(str(REPO_ROOT))

    assert os.path.abspath(sys.path[0]) == str(REPO_ROOT)
    assert [os.path.abspath(p) for p in sys.path].count(str(REPO_ROOT)) == 1


def test_module_launch_does_not_import_the_workspace_stray(tmp_path):
    """Real ``python -m`` launch: a stray in the cwd must not win an import.

    This is the reported repro shape — cwd contains ``email_validator.py`` — run
    through the interpreter rather than the helper, because what is being pinned is
    the launch form's sys.path, not the helper's own argument handling.
    """
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "hermes_launch_probe.py").write_text(textwrap.dedent("""
        import importlib.util, json, sys
        import hermes_bootstrap  # the fix must land before any later import

        found = None
        try:
            spec = importlib.util.find_spec("email_validator")
        except (ImportError, ValueError):
            spec = None
        if spec is not None:
            found = spec.origin
        json.dump({"origin": found, "path": sys.path[:4]}, sys.stdout)
    """), encoding="utf-8")
    (workspace / "email_validator.py").write_text("SHADOW = True\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "hermes_launch_probe"],
        cwd=workspace,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["origin"] is None or str(workspace) not in report["origin"], report
    assert str(workspace) not in [os.path.abspath(p) for p in report["path"] if p], report


def test_module_launch_from_the_checkout_still_imports_hermes(tmp_path):
    """cwd = the checkout: dropping the cwd entry must not break ``import hermes_cli``."""
    side_dir = tmp_path / "probe"
    side_dir.mkdir()
    (side_dir / "hermes_checkout_probe.py").write_text(textwrap.dedent("""
        import json, os, sys
        import hermes_bootstrap
        import hermes_cli.main_dep_hints  # resolved after hardening, from the root
        json.dump({"first": os.path.abspath(sys.path[0])}, sys.stdout)
    """), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, "-m", "hermes_checkout_probe"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(side_dir)},
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert os.path.abspath(json.loads(result.stdout)["first"]) == str(REPO_ROOT)


# ---------------------------------------------------------------------------
# Diagnosing the failure: name the real cause, not the install hint
# ---------------------------------------------------------------------------

def _shadow_module(monkeypatch, tmp_path, name="email_validator"):
    stray = tmp_path / f"{name}.py"
    stray.write_text("SHADOW = True\n", encoding="utf-8")
    module = types.ModuleType(name)
    module.__file__ = str(stray)
    monkeypatch.setitem(sys.modules, name, module)
    return stray


def test_package_not_found_names_the_shadowing_file(monkeypatch, tmp_path):
    """``PackageNotFoundError`` while email_validator is importable = a shadow, not a repair."""
    stray = _shadow_module(monkeypatch, tmp_path)

    report = stray_module_collision_message(
        importlib.metadata.PackageNotFoundError("email-validator"))

    assert report is not None
    assert "PackageNotFoundError" in report
    assert str(stray) in report
    assert "hermes pm install" not in report


def test_missing_fastapi_stays_with_the_generic_guidance():
    """The genuine missing-package case still gets the install/repair wording."""
    error = ModuleNotFoundError("No module named 'fastapi'", name="fastapi")
    assert stray_module_collision_message(error) is None


def test_unrelated_cannot_import_name_is_not_reinterpreted():
    """No evidence of a shadow: say nothing, let the caller's message stand."""
    assert stray_module_collision_message(
        ImportError("cannot import name '_ssl' from 'ssl'")) is None


def test_module_resolving_outside_the_environment_is_named(monkeypatch, tmp_path):
    """A named missing module that lives outside the install is reported with its path."""
    stray = _shadow_module(monkeypatch, tmp_path, name="shadowlib")
    error = ModuleNotFoundError("No module named 'shadowlib'", name="shadowlib")

    report = stray_module_collision_message(error)

    assert report is not None
    assert str(stray) in report


def test_dashboard_deps_check_reports_the_collision(monkeypatch, tmp_path, capsys):
    """The dashboard's own deps check must surface the collision, not the install loop."""
    import hermes_cli.main as cli_main

    stray = _shadow_module(monkeypatch, tmp_path)
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "fastapi":
            raise importlib.metadata.PackageNotFoundError("email-validator")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(SystemExit) as exc:
        cli_main._require_dashboard_web_deps()
    assert exc.value.code == 1

    out = capsys.readouterr().out
    assert "PackageNotFoundError" in out
    assert str(stray) in out
    assert "hermes pm install" not in out
    assert "Smart App Control" not in out
