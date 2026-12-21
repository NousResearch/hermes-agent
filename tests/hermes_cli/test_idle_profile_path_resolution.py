"""#156339: the per-tick profile-home lookups an idle multiplexed gateway repeats (change watcher,
credential reads, store scopes) answer from stats, not ``realpath``. On Windows each realpath costs
a few syscalls per path component, and with many profile homes those calls were the idle CPU."""

from __future__ import annotations

import os
import sys

import pytest

pytestmark = pytest.mark.platforms("posix")  # symlinked homes


def test_warm_profile_home_lookups_resolve_nothing_and_follow_a_repointed_link(tmp_path, monkeypatch):
    from hermes_cli import auth
    from hermes_constants import profile_name_for_home, reset_hermes_home_override, set_hermes_home_override
    from persistence_assembly import profile_scope

    root = (tmp_path / "root").resolve()
    coder = root / "profiles" / "coder"
    coder.mkdir(parents=True)
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))

    def lookups(home):
        token = set_hermes_home_override(str(home))
        try:
            return profile_name_for_home(home), profile_scope(home=home).name, auth._global_auth_file_path()
        finally:
            reset_hermes_home_override(token)

    assert lookups(coder) == ("coder", "coder", root / "auth.json")  # warm
    assert lookups(root)[0] == "default"
    calls, real = [], os.path.realpath

    def counting(path, *args, **kwargs):  # the suite's own home-I/O guard resolves every stat: not ours
        if not sys._getframe(1).f_code.co_filename.endswith("home_io_guard.py"):
            calls.append(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", counting)
    for _ in range(3):
        assert lookups(coder) == ("coder", "coder", root / "auth.json")
        assert lookups(root)[0] == "default"
    assert calls == []

    link = tmp_path / "active"
    link.symlink_to(root, target_is_directory=True)
    assert lookups(link)[0] == "default"
    link.unlink()
    link.symlink_to(coder, target_is_directory=True)
    assert lookups(link)[:2] == ("coder", "coder")


def test_a_scope_follows_a_link_switched_inside_its_target(tmp_path):
    from persistence import ProfileScope

    for name in ("a", "b"):
        (tmp_path / "storage" / name / "coder").mkdir(parents=True)
    current = tmp_path / "storage" / "current"
    current.symlink_to(tmp_path / "storage" / "a", target_is_directory=True)
    home = tmp_path / "home-link"
    home.symlink_to(current / "coder", target_is_directory=True)
    assert ProfileScope(profile_dir=home, name="coder").profile_dir == (tmp_path / "storage" / "a" / "coder").resolve()
    current.unlink()
    current.symlink_to(tmp_path / "storage" / "b", target_is_directory=True)  # the home link itself is untouched
    assert ProfileScope(profile_dir=home, name="coder").profile_dir == (tmp_path / "storage" / "b" / "coder").resolve()
