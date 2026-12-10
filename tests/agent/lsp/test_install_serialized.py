"""Installs of different packages never overlap.

Every npm/pnpm/yarn recipe writes the same ``<HERMES_HOME>/lsp`` prefix, so two installers
running at once race on package.json / the lockfile / node_modules. ``build_spawn`` runs off
the LSP loop in worker threads, so ``try_install`` must serialize installs process-wide, not
per package.
"""

import threading
import time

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
