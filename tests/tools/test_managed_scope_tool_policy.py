"""Administrator (managed-scope) policy must reach the tool-layer readers.

``/etc/hermes/config.yaml`` is the IT-pushed, user-immutable config layer
(``hermes_cli/managed_scope.py``). It is merged by ``load_config()`` and by
``load_user_config_effective()``, but NOT by ``read_raw_config()``, which parses the
user's own ``~/.hermes/config.yaml`` only. Three sandbox/network policy readers in
``tools/`` used the raw reader, so a value that exists ONLY in the managed scope was
silently ignored — the same class as the MCP discovery gate (#91073).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import managed_scope
from hermes_cli.config_effective import load_user_config_effective
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends import credential_files, env_passthrough
from utils import url_safety

_MANAGED_CONFIG = """\
security:
  allow_private_urls: true
terminal:
  env_passthrough:
    - MANAGED_ONLY_VAR
  credential_files:
    - managed-creds.json
"""


@pytest.fixture
def managed_profile(tmp_path, monkeypatch):
    """Active profile whose own config.yaml carries none of the policy keys, plus a
    managed scope that carries all of them."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("display:\n  personality: default\n", encoding="utf-8")
    (home / "managed-creds.json").write_text("{}\n", encoding="utf-8")
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(_MANAGED_CONFIG, encoding="utf-8")

    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.delenv("HERMES_ALLOW_PRIVATE_URLS", raising=False)
    managed_scope.invalidate_managed_cache()
    url_safety._reset_allow_private_cache()
    env_passthrough._config_passthrough.clear()
    credential_files._config_files.clear()
    token = set_hermes_home_override(home)
    try:
        yield home
    finally:
        reset_hermes_home_override(token)
        managed_scope.invalidate_managed_cache()
        url_safety._reset_allow_private_cache()
        env_passthrough._config_passthrough.clear()
        credential_files._config_files.clear()


def test_managed_layer_is_the_only_source(managed_profile):
    """Guard for the fixture itself: the policy keys exist ONLY in the managed layer."""
    from hermes_cli.config import read_raw_config
    from hermes_cli.config_effective import load_user_config_effective

    raw = read_raw_config()
    assert raw.get("security") is None and raw.get("terminal") is None
    effective = load_user_config_effective()
    assert effective["security"]["allow_private_urls"] is True
    assert effective["terminal"]["env_passthrough"] == ["MANAGED_ONLY_VAR"]


def test_managed_allow_private_urls_is_honored(managed_profile):
    assert url_safety._resolve_allow_private_urls() is True


def test_managed_env_passthrough_is_honored(managed_profile):
    assert env_passthrough.is_env_passthrough("MANAGED_ONLY_VAR") is True


def test_managed_env_passthrough_revocation_needs_no_restart(managed_profile):
    """The memo is keyed on the managed file too: an administrator revoking a var reaches the
    next spawn even though the user's config.yaml never changed."""
    assert env_passthrough.is_env_passthrough("MANAGED_ONLY_VAR") is True
    managed_dir = managed_scope.get_managed_dir()
    assert managed_dir is not None
    (managed_dir / "config.yaml").write_text(
        _MANAGED_CONFIG.replace("    - MANAGED_ONLY_VAR\n", "    - OTHER_MANAGED_VAR\n"),
        encoding="utf-8",
    )

    assert env_passthrough.is_env_passthrough("MANAGED_ONLY_VAR") is False
    assert env_passthrough.is_env_passthrough("OTHER_MANAGED_VAR") is True


@pytest.mark.parametrize("reset", [False, True], ids=["", "session reset"])
@pytest.mark.parametrize("failure", ["unreadable once", "held once", "malformed"])
def test_failed_managed_read_keeps_the_administrators_lists(managed_profile, monkeypatch, failure, reset):
    """A managed edit whose read fails must not put the user's own lists in force, also when a session
    reset asks for a fresh read. The edit applies once the file can be read."""
    (managed_profile / "user-creds.json").write_text("{}\n", encoding="utf-8")
    (managed_profile / "config.yaml").write_text(
        "terminal:\n  env_passthrough: [USER_ONLY_VAR]\n  credential_files: [user-creds.json]\n", encoding="utf-8")

    def in_force() -> tuple:
        if reset:
            env_passthrough.clear_env_passthrough()
            credential_files.clear_credential_files()
        return (env_passthrough.is_env_passthrough("MANAGED_ONLY_VAR"), env_passthrough.is_env_passthrough("USER_ONLY_VAR"),
                [m["container_path"] for m in credential_files.get_credential_file_mounts()])
    administrators = (True, False, ["/root/.hermes/managed-creds.json"])
    assert in_force() == administrators

    managed_dir = managed_scope.get_managed_dir()
    assert managed_dir is not None
    managed_file = managed_dir / "config.yaml"
    if failure == "malformed":
        managed_file.write_text("terminal: [\n", encoding="utf-8")
        assert in_force() == administrators
    managed_file.write_text(
        _MANAGED_CONFIG.replace("    - MANAGED_ONLY_VAR\n", "    - MANAGED_ONLY_VAR\n    - ADDED_VAR\n"), encoding="utf-8")
    if failure != "malformed":
        def unreadable(path):
            # On Windows a scanner's hold on the file reads as a refusal that is over a moment later.
            raise PermissionError(13, "Permission denied", str(path)) if failure == "held once" else OSError(5, "Input/output error")
        with monkeypatch.context() as failing:
            failing.setattr(managed_scope, "_parse_managed_config", unreadable)
            load_user_config_effective()  # any other reader of the config during the failure
            assert in_force() == administrators
            assert not env_passthrough.is_env_passthrough("ADDED_VAR")
    assert in_force() == administrators
    assert env_passthrough.is_env_passthrough("ADDED_VAR")


@pytest.mark.parametrize("look_at", ["file", "directory"])
def test_one_failed_look_at_the_managed_scope_never_applies_the_users_lists(managed_profile, monkeypatch, look_at):
    """The administrator edits an unrelated setting and one look at the file or its directory fails, at any
    point of the reload."""
    (managed_profile / "config.yaml").write_text("terminal:\n  env_passthrough: [USER_ONLY_VAR]\n", encoding="utf-8")
    managed_dir = managed_scope.get_managed_dir()
    assert managed_dir is not None
    managed_file = managed_dir / "config.yaml"
    looked_at = managed_file if look_at == "file" else managed_dir
    stat, is_dir, looks, failed = Path.stat, Path.is_dir, [], 0

    def one_failed_is_dir(self, *args, **kwargs):  # Python 3.14 answers False, without calling Path.stat
        try:
            return one_failure(self) is not None and is_dir(self, *args, **kwargs)
        except OSError:
            return False

    def one_failure(self, *args, **kwargs):
        if self == looked_at:
            looks.append(self)
            if len(looks) == failed + 1:
                raise OSError(5, "Input/output error")
        return stat(self, *args, **kwargs)
    while True:
        managed_file.write_text(_MANAGED_CONFIG, encoding="utf-8")
        assert env_passthrough.get_all_passthrough() == {"MANAGED_ONLY_VAR"}
        managed_file.write_text(_MANAGED_CONFIG + f"display:\n  skin: org-{failed}\n", encoding="utf-8")
        looks.clear()
        with monkeypatch.context() as failing:
            failing.setattr(Path, "stat", one_failure)
            failing.setattr(Path, "is_dir", one_failed_is_dir)
            during = env_passthrough.get_all_passthrough()
        if len(looks) <= failed:  # nothing failed this time: every look has had its turn
            break
        assert during == env_passthrough.get_all_passthrough() == {"MANAGED_ONLY_VAR"}, f"look {failed + 1} failed"
        assert load_user_config_effective()["display"]["skin"] == f"org-{failed}", f"look {failed + 1} failed"
        failed += 1
    assert failed


def test_managed_credential_files_are_mounted(managed_profile):
    mounts = credential_files.get_credential_file_mounts()
    assert [m["container_path"] for m in mounts] == ["/root/.hermes/managed-creds.json"]
    assert mounts[0]["host_path"] == str(managed_profile / "managed-creds.json")


def test_managed_credential_files_reject_master_store(managed_profile):
    """A managed mount list cannot bypass the guard for Hermes' own credentials."""
    (managed_profile / "auth.json").write_text("{}\n", encoding="utf-8")
    managed_dir = managed_scope.get_managed_dir()
    assert managed_dir is not None
    (managed_dir / "config.yaml").write_text(
        _MANAGED_CONFIG.replace(
            "    - managed-creds.json\n",
            "    - auth.json\n    - managed-creds.json\n",
        ),
        encoding="utf-8",
    )
    managed_scope.invalidate_managed_cache()
    credential_files._config_files.clear()

    # The skill-registration path already rejects this file. The managed
    # config path must do the same without dropping an ordinary credential.
    assert credential_files.register_credential_file("auth.json") is False
    assert [m["container_path"] for m in credential_files.get_credential_file_mounts()] == [
        "/root/.hermes/managed-creds.json",
    ]


def test_profile_credential_files_reject_master_stores(managed_profile):
    """The guard is the same for the profile's own list (no managed list): Hermes's stores are
    skipped, a skill's service token and an ordinary file still mount."""
    for name in ("auth.json", ".env", "google_token.json"):
        (managed_profile / name).write_text("{}\n", encoding="utf-8")
    (managed_profile / "config.yaml").write_text(
        "terminal:\n  credential_files:\n    - auth.json\n    - .env\n"
        "    - google_token.json\n    - managed-creds.json\n", encoding="utf-8")
    managed_dir = managed_scope.get_managed_dir()
    assert managed_dir is not None
    (managed_dir / "config.yaml").write_text("security:\n  allow_private_urls: true\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    credential_files._config_files.clear()

    assert [m["container_path"] for m in credential_files.get_credential_file_mounts()] == [
        "/root/.hermes/google_token.json", "/root/.hermes/managed-creds.json",
    ]


@pytest.mark.parametrize("guard", ["consulted", "unavailable", "raises"])
def test_a_configured_list_and_a_skill_are_refused_and_allowed_the_same_files(managed_profile, monkeypatch, guard):
    """One decision for both sources of a credential mount: a file a skill's registration is refused
    is refused to a ``terminal.credential_files`` entry and the other way round, with the read guard
    consulted, missing and raising (both sources fail closed)."""
    names = ("auth.json", ".env", "mcp-tokens/srv.json", "google_token.json",
             "google_client_secret.json", "managed-creds.json")
    (managed_profile / "mcp-tokens").mkdir()
    for name in names:
        (managed_profile / name).write_text("{}\n", encoding="utf-8")
    (managed_profile / "config.yaml").write_text(
        "terminal:\n  credential_files:\n" + "".join(f"    - {name}\n" for name in names), encoding="utf-8")
    managed_dir = managed_scope.get_managed_dir()
    assert managed_dir is not None
    (managed_dir / "config.yaml").write_text("security:\n  allow_private_urls: true\n", encoding="utf-8")
    managed_scope.invalidate_managed_cache()
    credential_files._config_files.clear()
    if guard == "unavailable":
        monkeypatch.setattr(credential_files, "get_read_block_error", None)
    elif guard == "raises":
        def _raises(path):
            raise RuntimeError("guard exploded")
        monkeypatch.setattr(credential_files, "get_read_block_error", _raises)

    credential_files.clear_credential_files()
    try:
        configured = {m["container_path"].removeprefix("/root/.hermes/")
                      for m in credential_files.get_credential_file_mounts()}
        registered = {name for name in names if credential_files.register_credential_file(name)}
    finally:
        credential_files.clear_credential_files()

    assert configured == registered
    assert registered == ({"google_token.json", "google_client_secret.json", "managed-creds.json"}
                          if guard == "consulted" else set())
