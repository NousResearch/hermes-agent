"""The path guards look at each agent's credential stores once per answer, through links and as they are now."""

from __future__ import annotations

import os

import pytest

import agent.file_safety as fs
from agent.read_deny_index import resolve_below
from agent.runtime_scope import bind_state
from tests.tools.test_sandbox_scope_conformance import A


def test_resolve_below_follows_links_like_realpath(tmp_path):
    base = tmp_path / "home"
    far = tmp_path / "far"
    (base / "plain" / "sub").mkdir(parents=True)
    (far / "sub").mkdir(parents=True)
    (base / "file").write_text("x", encoding="utf-8")
    (base / "link").symlink_to(far)
    (base / "plain" / "up").symlink_to("../link/sub")
    (base / "dangling").symlink_to(tmp_path / "gone")
    (base / "loop").symlink_to("loop")
    resolved = os.path.realpath(base)
    for relative in ("plain/sub", "plain/missing/x", "missing", "file", "file/x", "link", "link/sub", "link/sub/new",
                     "plain/up", "plain/up/deeper", "dangling", "dangling/x", "loop", "loop/x"):
        assert resolve_below(resolved, relative) == os.path.realpath(os.path.join(resolved, relative)), relative


def test_a_write_verdict_resolves_the_agents_homes_once_and_the_next_one_looks_again(tmp_path, monkeypatch):
    root = tmp_path / "root"
    sibling = root / "profiles" / "other"
    sibling.mkdir(parents=True)
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: root)
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: root)
    monkeypatch.setattr(fs, "_guard_homes", lambda path="": {str(tmp_path / "u1"), str(tmp_path / "u2")})
    looks = []
    stores = fs._credential_store_dirs
    monkeypatch.setattr(fs, "_credential_store_dirs", lambda: looks.append(1) or stores())
    target = tmp_path / "project" / "settings"
    target.parent.mkdir()

    assert fs.get_write_denied_error(str(target)) is None
    assert len(looks) == 1
    (sibling / ".env").symlink_to(target)
    assert fs.get_write_denied_error(str(target))


@pytest.mark.platforms("posix")
def test_links_are_followed_by_name_on_this_host_but_not_for_a_sandbox_path(tmp_path):
    """A hosted agent's path names a file in its sandbox, so a link of this host says nothing about it."""
    (tmp_path / "prod-secrets").write_text("x", encoding="utf-8")
    (tmp_path / ".env").symlink_to("prod-secrets")
    (tmp_path / "report.md").symlink_to(".env")
    path = f"{tmp_path}/./report.md"

    assert "environment file" in (fs.get_read_block_error(path) or "")
    with bind_state(A):
        assert fs.get_read_block_error(path) is None
