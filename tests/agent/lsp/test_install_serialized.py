"""Installs of different packages never overlap.

Every npm/pnpm/yarn recipe writes the same ``<HERMES_HOME>/lsp`` prefix, so two installers
running at once race on package.json / the lockfile / node_modules. ``build_spawn`` runs off
the LSP loop in worker threads, so ``try_install`` must serialize installs process-wide, not
per package, and ``hermes lsp install`` runs in its own process, so host-wide as well.
"""

import os
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from agent.lsp import install


def test_different_packages_install_one_at_a_time(monkeypatch):
    monkeypatch.setattr(install, "_install_results", {})
    active = {"now": 0, "peak": 0}
    guard = threading.Lock()

    def fake_do_install(pkg):
        with guard:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        time.sleep(0.05)
        with guard:
            active["now"] -= 1
        return f"/bin/{pkg}"

    monkeypatch.setattr(install, "_do_install", fake_do_install)
    pkgs = ["pkg-a", "pkg-b", "pkg-c", "pkg-a"]
    results = {}
    threads = [threading.Thread(target=lambda p=p: results.setdefault(p, install.try_install(p)))
               for p in pkgs]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert active["peak"] == 1
    assert results == {"pkg-a": "/bin/pkg-a", "pkg-b": "/bin/pkg-b", "pkg-c": "/bin/pkg-c"}


def test_a_package_is_installed_once(monkeypatch):
    monkeypatch.setattr(install, "_install_results", {})
    calls = []
    monkeypatch.setattr(install, "_do_install", lambda pkg: calls.append(pkg) or f"/bin/{pkg}")
    threads = [threading.Thread(target=install.try_install, args=("pkg-a",)) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert calls == ["pkg-a"]


_CHILD = textwrap.dedent("""
    import os, sys, time
    from pathlib import Path
    from agent.lsp import install

    run = Path(sys.argv[1])

    def fake_npm_install(recipe, bin_name):
        try:
            os.close(os.open(run / "inside", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            (run / f"overlap-{os.getpid()}").touch()
            return None
        time.sleep(0.3)
        os.unlink(run / "inside")
        return "/bin/" + recipe["pkg"]

    install._existing_binary = lambda name, **kw: None
    install._INSTALLERS["npm"] = fake_npm_install
    (run / f"ready-{os.getpid()}").touch()
    while not (run / "go").exists():
        time.sleep(0.01)
    print(install.try_install(sys.argv[2]))
""")


def test_installs_in_two_processes_never_overlap(tmp_path):
    """`hermes lsp install` and a gateway are different processes sharing one prefix."""
    run = tmp_path / "run"
    run.mkdir()
    repo = Path(__file__).resolve().parents[3]
    env = {**os.environ, "HERMES_HOME": str(tmp_path / "home"), "PYTHONPATH": str(repo)}
    children = [subprocess.Popen([sys.executable, "-c", _CHILD, str(run), pkg], cwd=repo, env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for pkg in ("pyright", "yaml-language-server")]  # two npm recipes
    try:
        deadline = time.monotonic() + 60
        while len(list(run.glob("ready-*"))) < 2:
            assert time.monotonic() < deadline, "children never got ready"
            assert all(c.poll() is None for c in children), [c.communicate() for c in children]
            time.sleep(0.02)
        (run / "go").touch()
        outputs = [c.communicate(timeout=60) for c in children]
    finally:
        for c in children:
            c.kill()
    assert [c.returncode for c in children] == [0, 0], outputs
    assert not list(run.glob("overlap-*")), "two processes ran an npm install at once"
    assert sorted(out.strip() for out, _err in outputs) == ["/bin/pyright", "/bin/yaml-language-server"]
    assert (tmp_path / "home" / "lsp" / ".install.lock").exists()


_HOLD_LOCK = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    from pm.filesystem import lock_path

    fd = lock_path(Path(sys.argv[1]), timeout=10)
    assert fd is not None
    print("held", flush=True)
    sys.stdin.read()  # hold until the test closes our stdin
""")


@pytest.fixture
def prefix_lock_held_elsewhere(tmp_path, monkeypatch):
    """Point HERMES_HOME at ``tmp_path`` and hold its install prefix lock from another process."""
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(install, "_install_results", {})
    monkeypatch.setattr(install.shutil, "which", lambda *a, **kw: None)  # nothing on the real PATH
    lock = install.hermes_lsp_bin_dir().parent / ".install.lock"
    repo = Path(__file__).resolve().parents[3]
    holder = subprocess.Popen([sys.executable, "-c", _HOLD_LOCK, str(lock)], cwd=repo,
                              env={**os.environ, "PYTHONPATH": str(repo)},
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        yield
    finally:
        holder.kill()
        holder.wait()


def test_an_installed_binary_resolves_without_waiting_on_the_prefix_lock(prefix_lock_held_elsewhere, monkeypatch):
    """The probe runs before the file lock: an installed server never waits on another installer."""
    binary = install.hermes_lsp_bin_dir() / "pyright-langserver"
    binary.write_text("#!/bin/sh\n", encoding="utf-8")
    binary.chmod(binary.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(install, "_PREFIX_LOCK_TIMEOUT", 30.0)
    monkeypatch.setitem(install._INSTALLERS, "npm", lambda r, b: pytest.fail("installer must not run"))
    started = time.monotonic()
    assert install.try_install("pyright") == str(binary)
    assert time.monotonic() - started < 5.0


def test_a_held_prefix_lock_times_out_to_the_fallback_and_is_retried(prefix_lock_held_elsewhere, monkeypatch):
    """A waiter gives up after the bound (the caller then uses its fallback server) and the miss is
    not cached, so a later call can still install once the other installer is done."""
    monkeypatch.setattr(install, "_PREFIX_LOCK_TIMEOUT", 0.3)
    calls = []
    monkeypatch.setitem(install._INSTALLERS, "npm", lambda r, b: calls.append(r["pkg"]) or "/bin/x")
    started = time.monotonic()
    assert install.try_install("pyright") is None
    assert time.monotonic() - started < 5.0
    assert calls == [] and "pyright" not in install._install_results


def test_non_npm_strategies_never_take_the_prefix_lock(prefix_lock_held_elsewhere, monkeypatch):
    """pip/go do not write the shared Node prefix, so a held lock never delays them."""
    monkeypatch.setattr(install, "_PREFIX_LOCK_TIMEOUT", 30.0)
    monkeypatch.setitem(install._INSTALLERS, "go", lambda r, b: "/bin/gopls")
    started = time.monotonic()
    assert install.try_install("gopls") == "/bin/gopls"
    assert time.monotonic() - started < 5.0
