"""``_global_auth_file_path`` names the root store only when the active home is another directory.

The answer is where the active home leads now: a link to the root is the root (no fallback store),
the same link re-pointed at a profile reads the root's store, and a home not created yet is not
the root."""

from __future__ import annotations

import pytest

import hermes_cli.auth as auth_mod
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

pytestmark = pytest.mark.platforms("posix")  # symlinked homes


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "root"
    (root / "profiles" / "coder").mkdir(parents=True)
    (root / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


def _global_path_under(home):
    token = set_hermes_home_override(home)
    try:
        return auth_mod._global_auth_file_path()
    finally:
        reset_hermes_home_override(token)


def test_root_itself_has_no_global_fallback(root):
    assert _global_path_under(root) is None


def test_a_link_to_the_root_is_the_root_until_it_is_repointed(root, tmp_path):
    link = tmp_path / "linked-home"
    link.symlink_to(root, target_is_directory=True)
    assert _global_path_under(link) is None
    link.unlink()
    link.symlink_to(root / "profiles" / "coder", target_is_directory=True)
    assert _global_path_under(link) == root / "auth.json"


def test_a_profile_and_a_home_not_created_yet_read_the_root_store(root):
    assert _global_path_under(root / "profiles" / "coder") == root / "auth.json"
    assert _global_path_under(root / "profiles" / "not-yet") == root / "auth.json"
