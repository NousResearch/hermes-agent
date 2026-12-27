"""Regression for #173100: ``import hermes_bootstrap`` from a foreign interpreter must not relaunch.

The bootstrap's module-level launch block answers a stale dependency state by exec'ing into
the store interpreter. That is right for a genuine Hermes launch and fatal for a
library-style import: a pytest run whose ``sys.path`` names a hermes checkout had its
process replaced by an interpreter without pytest — exit 1, zero output (#173100). These
tests drive the real bootstrap import in child processes against a staged self-managed root
whose dependencies are stale: a foreign import survives, a genuine launch still relaunches,
and a genuine launch whose completion fails names the escape hatch instead of dying.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest

REPO = Path(__file__).resolve().parents[1]


def _stage_root(tmp_path: Path) -> Path:
    """A self-managed source checkout ``prepare_launch`` would call a repository to finish."""
    root = tmp_path / "checkout"
    (root / ".git").mkdir(parents=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname = "guard"\nversion = "0"\nrequires-python = ">=3.11"\n', encoding="utf-8")
    (root / "install-stamp.json").write_text('{"updateMechanism": "self"}', encoding="utf-8")
    # The real bootstrap, so it owns this disposable install (the pattern
    # tests/pm/test_source_update_launch.py uses).
    shutil.copy2(REPO / "hermes_bootstrap.py", root / "hermes_bootstrap.py")
    return root


def _child_env(tmp_path: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "HERMES_HOME": str(tmp_path / "home"),
        "HERMES_RUNTIME_DIR": str(tmp_path / "store"),
        # The launch repair under test is the subject; the suite opt-out would skip it.
        "HERMES_DISABLE_LAZY_INSTALLS": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def test_foreign_interpreter_import_does_not_relaunch(tmp_path):
    """(#173100) A process that merely imports hermes core as a library — a plugin test's
    pytest run, a cron worker, a gateway host — runs as-is: the bootstrap never execs into
    the store interpreter, however ``sys.path`` and the stale install look. The interpreter
    is a foreign venv, like the reproducing report's test venv; the staged store facts name
    it, the one shape where an anonymous ``-c`` process counts as Hermes (it already runs
    on the install's store interpreter)."""
    root = _stage_root(tmp_path)
    marker = tmp_path / "marker"
    store = tmp_path / "store" / "other-runtime" / "bin"
    store.mkdir(parents=True)
    # A Nix wrapper resets sys.executable; the e2e's trick (tests/pm/test_source_update_launch.py)
    # gives the staged store a DIFFERENT interpreter than this foreign venv's python: the install
    # owns a store the test process does not run on.
    (store / "python3").symlink_to(Path(sys.executable).parent / "not-this-python")
    (tmp_path / "store" / "facts.json").write_text(
        json.dumps({"packages": {"python": {"entry": "other-runtime"}}}), encoding="utf-8")
    body = textwrap.dedent(f"""
        import sys
        from pathlib import Path

        sys.path.insert(0, {str(root)!r})  # the staged bootstrap is the module under test
        sys.path.insert(1, {str(REPO)!r})

        # A stale install whose relaunch target exists and works, so only the launch guard
        # may stop the relaunch. The exec is trapped, not performed: reaching it means the
        # bootstrap replaced this process — the trap stands in for the silent death that
        # replacement caused (#173100) and reports it deterministically.
        import os

        def _execv_hijack(*_a, **_k):
            Path({str(marker)!r}).write_text("HIJACKED", encoding="utf-8")
            os._exit(97)

        os.execv = _execv_hijack
        from hermes_cli import venv_sync
        # Stale, and the relaunch target resolves through the install's own store facts:
        # on a foreign import the process must keep running; only the launch guard may
        # stop the exec.
        venv_sync.prepare_launch = lambda *_a, **_k: Path({str(store / 'python3')!r})

        Path({str(marker)!r}).write_text("IMPORTED", encoding="utf-8")
        import hermes_bootstrap  # the launch block runs inside this import
        Path({str(marker)!r}).write_text("SURVIVED", encoding="utf-8")
        print("ALIVE")
    """)
    result = subprocess.run(
        [sys.executable, "-c", body],
        cwd=str(tmp_path), env=_child_env(tmp_path),
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ALIVE" in result.stdout, "the bootstrap did not run the imported program to its end"
    assert marker.read_text(encoding="utf-8") == "SURVIVED", (
        "the bootstrap replaced this process instead of running as imported")


def test_genuine_hermes_launch_still_relaunches(tmp_path):
    """The production launch path is untouched: a launch whose identity is Hermes still
    execs into the relaunch target, and the relaunched child boots — for each genuine
    shape: the script (``__main__`` inside the install), the module (``python -m``) and
    the anonymous ``-c`` a Desktop command wrapper uses."""
    root = _stage_root(tmp_path)
    for mode in ("script", "module", "command"):
        marker = tmp_path / f"marker-{mode}"
        entry = root / "launch_probe.py"
        entry.write_text(
            textwrap.dedent(f"""
                import sys
                from pathlib import Path

                sys.path.insert(0, {str(root)!r})  # the staged bootstrap is the module under test
                sys.path.insert(1, {str(REPO)!r})
                from hermes_cli import _launchers, venv_sync

                # Stale, and the relaunch target is this Python: the relaunch re-enters here once.
                venv_sync.prepare_launch = lambda *_a, **_k: Path(sys.executable)
                _launchers.resolve_store_python = lambda *_a, **_k: Path(sys.executable)
                venv_sync.publish_launchers = lambda *_a, **_k: None

                relaunched = getattr(sys, "_hermes_relaunched", False)
                with Path({str(marker)!r}).open("a", encoding="utf-8") as handle:
                    handle.write("RELAUNCHED\\n" if relaunched else "FIRST\\n")
                if not relaunched:
                    # bootstrap's _root is this staged install, so it imports from here first.
                    import hermes_bootstrap  # execs into the relaunch target
            """),
            encoding="utf-8",
        )
        invocation = {
            "script": [str(entry), "chat"],
            "module": ["-m", "launch_probe", "chat"],
            "command": ["-c", "import launch_probe", "chat"],
        }[mode]
        result = subprocess.run(
            [sys.executable, *invocation],
            cwd=str(root), env=_child_env(tmp_path),
            capture_output=True, text=True, timeout=120, check=False,
        )
        assert result.returncode == 0, result.stderr
        assert marker.read_text(encoding="utf-8").split() == ["FIRST", "RELAUNCHED"], (
            f"the genuine {mode} launch did not re-exec into the relaunch target")


def test_in_tree_venv_module_does_not_relaunch(tmp_path):
    """(#173100, PR #173189) ``__main__`` inside the install is Hermes proof — except under
    an in-tree venv: pre-PM installs keep ``<root>/venv/``, and a module of THAT interpreter's
    site-packages (``<root>/venv/bin/python -m fakerunner``) imports hermes as a library
    exactly like a foreign interpreter would. Its ``-m`` run must survive: only the launch
    guard may stop the exec, so no store facts are staged and ``prepare_launch`` itself is
    stubbed to answer stale."""
    root = _stage_root(tmp_path)
    marker = tmp_path / "marker"
    site_packages = root / "venv" / "lib" / "python3.12" / "site-packages"
    site_packages.mkdir(parents=True)
    (site_packages / "fakerunner.py").write_text(
        textwrap.dedent(f"""
            import sys
            from pathlib import Path

            sys.path.insert(0, {str(root)!r})  # the staged bootstrap is the module under test
            sys.path.insert(1, {str(REPO)!r})
            from hermes_cli import venv_sync

            # Stale, and the relaunch target exists and works: on a foreign import the
            # process must keep running; only the launch guard may stop the exec.
            venv_sync.prepare_launch = lambda *_a, **_k: Path(sys.executable)

            import os

            def _execv_hijack(*_a, **_k):
                Path({str(marker)!r}).write_text("HIJACKED", encoding="utf-8")
                os._exit(97)

            os.execv = _execv_hijack
            Path({str(marker)!r}).write_text("IMPORTED", encoding="utf-8")
            import hermes_bootstrap  # __main__ is this module, inside the venv under the root
            Path({str(marker)!r}).write_text("SURVIVED", encoding="utf-8")
            print("ALIVE")
        """),
        encoding="utf-8",
    )
    env = _child_env(tmp_path)
    env["PYTHONPATH"] = str(site_packages)  # where ``-m fakerunner`` resolves, like a real venv's site
    result = subprocess.run(
        [sys.executable, "-m", "fakerunner", "chat"],
        cwd=str(tmp_path), env=env,
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "ALIVE" in result.stdout, "the bootstrap did not run the imported program to its end"
    assert marker.read_text(encoding="utf-8") == "SURVIVED", (
        "the bootstrap replaced this in-tree venv process instead of running as imported")


def test_failed_completion_names_the_skip_env_var(tmp_path):
    """A genuine launch whose completion fails must stay usable AND say the remedy: the
    ``HERMES_DISABLE_LAZY_INSTALLS=1`` escape hatch — not a silent exit."""
    root = _stage_root(tmp_path)
    marker = tmp_path / "marker"
    entry = root / "launch_probe.py"
    entry.write_text(
        textwrap.dedent(f"""
            import sys
            from pathlib import Path

            sys.path.insert(0, {str(root)!r})  # the staged bootstrap is the module under test
            sys.path.insert(1, {str(REPO)!r})
            from hermes_cli import _early_recovery, _launchers, venv_sync

            def _fail(*_a, **_k):
                raise RuntimeError("completion is unavailable on this host")

            venv_sync.prepare_launch = _fail
            _launchers.resolve_store_python = lambda *_a, **_k: Path(sys.executable)
            _early_recovery.recover_if_needed = lambda *_a, **_k: False
            import pm.environments as environments
            environments.activate_dependencies = lambda *_a, **_k: None
            import hermes_bootstrap
            Path({str(marker)!r}).write_text("SURVIVED", encoding="utf-8")
        """),
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, str(entry)],
        cwd=str(tmp_path), env=_child_env(tmp_path),
        capture_output=True, text=True, timeout=120, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert marker.read_text(encoding="utf-8") == "SURVIVED"
    assert "source-update completion failed" in result.stderr
    assert "hermes update" in result.stderr
    assert "HERMES_DISABLE_LAZY_INSTALLS=1" in result.stderr
