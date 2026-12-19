"""Workspace change events: one update per real change under the session's current root, nothing else.

Real files, real polling watcher threads, real plugin hook callbacks; config lives in the test's HERMES_HOME.
"Nothing fired" is proven against a sentinel event the same watcher pass must deliver, never a sleep.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from agent import workspace_events
from hermes_constants import get_hermes_home
from tests.waiting import wait_until

_KEYS = {"session_id", "old_cwd", "new_cwd", "root", "path", "change"}  # the payload contract


@pytest.fixture
def events(monkeypatch):
    from hermes_cli import plugins
    from hermes_cli.config import ConfigStore

    # "../*.toml" and the symlinked "linked/" dir both reach outside the root: neither may report.
    (get_hermes_home() / "config.yaml").write_text(
        'hooks_watch:\n  files: ["*.toml", "../*.toml", "linked/*.toml"]\n  debounce_ms: 200\n')
    ConfigStore.active().invalidate()
    seen: list[tuple[str, dict]] = []
    mgr = plugins._delivery_manager()  # discover first: a lazy discovery would replace patched hooks
    for name in ("on_cwd_changed", "on_file_changed"):
        monkeypatch.setitem(mgr._hooks, name,
                            [lambda _n=name, **kw: seen.append((_n, {k: v for k, v in kw.items() if k in _KEYS}))])
    workspace_events.reset_for_tests()
    yield seen
    workspace_events.reset_for_tests()


def _atomic_save(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.swp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _file_event(sid: str, root: Path, rel: str, change: str) -> tuple[str, dict]:
    return ("on_file_changed", {"session_id": sid, "root": str(root.resolve()), "path": rel, "change": change})


def _drain(events: list, root: Path) -> list:
    """Events up to a sentinel change: the watcher emits in order, so anything stray is already in."""
    (root / "zz-sentinel.toml").write_text(str(len(events)))
    wait_until(lambda: any(kw.get("path") == "zz-sentinel.toml" for _, kw in events), timeout=10)
    return [e for e in events if e[1].get("path") != "zz-sentinel.toml"]


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


@pytest.mark.platforms("posix")
def test_one_event_per_real_change_under_the_current_root_only(tmp_path, events):
    repo = tmp_path / "proj"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "-c", "user.email=t@example.com", "-c", "user.name=t", "commit", "--allow-empty", "-m", "init")
    worktree = tmp_path / "proj-feature"
    _git(repo, "worktree", "add", "-b", "feature", str(worktree))
    outside = tmp_path / "outside.toml"
    outside.write_text("a = 1\n")
    (repo / "linked").symlink_to(tmp_path)  # symlinked dir escaping the root
    (repo / "app.toml").write_text("a = 1\n")
    (repo / "notes.md").write_text("x\n")

    workspace_events.observe_session_cwd("s1", str(repo))
    outside.write_text("a = 2\n")  # reachable only through the symlink escape
    (repo / "notes.md").write_text("y\n")  # unwatched name
    _atomic_save(repo / "app.toml", "a = 2\n")  # editor-style save: temp file + rename
    wait_until(lambda: events, timeout=10)
    assert _drain(events, repo) == [_file_event("s1", repo, "app.toml", "modified")]

    events.clear()
    workspace_events.observe_session_cwd("s1", str(worktree))
    workspace_events.observe_session_cwd("s1", str(worktree))  # a repeat is not a transition
    (repo / "app.toml").write_text("a = 3\n")  # the old root is no longer watched
    (worktree / "app.toml").write_text("b = 1\n")
    wait_until(lambda: len(events) >= 2, timeout=10)
    assert _drain(events, worktree) == [
        ("on_cwd_changed", {"session_id": "s1", "old_cwd": str(repo.resolve()), "new_cwd": str(worktree.resolve())}),
        _file_event("s1", worktree, "app.toml", "created"),
    ]

    events.clear()
    workspace_events.close_session("s1")
    workspace_events.observe_session_cwd("other", str(worktree))
    (worktree / "app.toml").write_text("b = 2\n")
    wait_until(lambda: events, timeout=10)
    assert _drain(events, worktree) == [_file_event("other", worktree, "app.toml", "modified")]  # closed s1: silent


@pytest.mark.platforms("posix")
def test_a_hook_rewriting_its_file_does_not_retrigger_but_other_changes_still_report(tmp_path, events, monkeypatch):
    from hermes_cli import plugins

    root = tmp_path / "proj"
    root.mkdir()
    target = root / "gen.toml"
    target.write_text("n = 0\n")
    seen: list[str] = []

    def rewrite(**kw):
        seen.append(kw["path"])
        if kw["path"] != "gen.toml":
            return
        target.write_text(f"n = {len(seen)}\n")  # e.g. a formatter rewriting the saved file
        if len(seen) == 1:
            (root / "later.toml").write_text("x = 1\n")  # another file changing while the hook runs

    monkeypatch.setitem(plugins._delivery_manager()._hooks, "on_file_changed", [rewrite])
    workspace_events.observe_session_cwd("s2", str(root))
    _atomic_save(target, "n = 99\n")
    wait_until(lambda: "later.toml" in seen, timeout=10)
    (root / "zz-sentinel.toml").write_text("1")
    wait_until(lambda: "zz-sentinel.toml" in seen, timeout=10)
    assert seen == ["gen.toml", "later.toml", "zz-sentinel.toml"]
