"""A plugin selection published against a config.yaml the process cannot write.

Config-as-code profiles bind-mount config.yaml read-only. A publication that rewrote it anyway
(only re-sorting plugins.enabled and re-indenting) left its journal behind when the write failed,
and every later boot then failed to "restore" bytes the file already held, wedging each CLI.
The read-only fixture behaves as a single-file bind mount does: the directory stays writable (the
temporary file is created) but replacing the mount point fails with EBUSY, as do writes through it.
"""
import base64
import errno
import hashlib
import json
import os
from pathlib import Path

import pytest

_CONFIG = (b"# managed by config-as-code\n"
           b"model: m\n"
           b"plugins:\n"
           b"    enabled:\n"
           b"        - qqbot\n"
           b"        - feishu\n"
           b"    disabled: []\n")


@pytest.fixture
def readonly_home(tmp_path, monkeypatch):
    from pm import paths

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    (home / "config.yaml").write_bytes(_CONFIG)
    return home, repo


@pytest.fixture
def lock_down(monkeypatch):
    """Make *home*'s config.yaml a read-only mount point for the rest of the test."""
    def apply(home: Path) -> None:
        mounted = (home / "config.yaml").resolve()
        replace, unlink = os.replace, os.unlink

        def refuse(path):
            if Path(path).resolve() == mounted:
                raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), str(path))

        def guarded_replace(src, dst, *args, **kwargs):
            refuse(dst)
            return replace(src, dst, *args, **kwargs)

        def guarded_unlink(path, *args, **kwargs):
            refuse(path)
            return unlink(path, *args, **kwargs)

        monkeypatch.setattr(os, "replace", guarded_replace)
        monkeypatch.setattr(os, "unlink", guarded_unlink)
        with pytest.raises(OSError):
            os.replace(home / "missing", home / "config.yaml")
    return apply


def _journal(repo: Path) -> Path:
    from pm.environments import install_state_dir
    return install_state_dir(repo) / "publication.json"


def test_an_unchanged_selection_writes_nothing_and_leaves_no_journal(readonly_home, lock_down):
    from hermes_cli.runtime_state import finish_publication, recover_publication, runtime_lock
    from pm.publication import PluginSelection

    home, repo = readonly_home
    lock_down(home)
    with runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["feishu", "qqbot"], "disabled": []})
        assert change.proposed != _CONFIG  # the render alone would re-sort and re-indent
        change.publish(repo)
        finish_publication(repo)
        recover_publication(repo)

    assert not _journal(repo).exists()
    assert (home / "config.yaml").read_bytes() == _CONFIG


def test_a_failed_write_to_a_readonly_config_does_not_wedge_recovery(readonly_home, lock_down):
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.publication import PluginSelection

    home, repo = readonly_home
    lock_down(home)
    with runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["feishu", "other", "qqbot"], "disabled": []})
        with pytest.raises(OSError):
            change.publish(repo)
        # The write never landed, so publish drops its own journal: nothing is left to recover.
        assert not _journal(repo).exists()
        recover_publication(repo)  # what the installer's handler and the next boot both run
        recover_publication(repo)

    assert not _journal(repo).exists()
    assert (home / "config.yaml").read_bytes() == _CONFIG


def test_a_journal_left_behind_for_bytes_the_config_already_holds_is_cleared(readonly_home, lock_down):
    """The state a host was left in by a release without the fix: recovery must clear it unaided."""
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.environments import runtime_facts_path
    from pm.filesystem import file_digest

    home, repo = readonly_home
    journal = _journal(repo)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text(json.dumps({
        "config": str(home / "config.yaml"),
        "previous": base64.b64encode(_CONFIG).decode(),
        "facts_before": file_digest(runtime_facts_path(repo)),
        "config_after": hashlib.sha256(b"plugins:\n  enabled: [feishu, qqbot]\n").hexdigest(),
    }))
    lock_down(home)
    with runtime_lock(repo):
        recover_publication(repo)

    assert not journal.exists()
    assert (home / "config.yaml").read_bytes() == _CONFIG


def test_a_real_change_is_still_written(readonly_home):
    from hermes_cli.runtime_state import finish_publication, runtime_lock
    from hermes_yaml import safe_load
    from pm.publication import PluginSelection

    home, repo = readonly_home
    with runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["feishu", "other", "qqbot"], "disabled": []})
        change.publish(repo)
        finish_publication(repo)

    assert not _journal(repo).exists()
    config = safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))
    assert config["plugins"]["enabled"] == ["feishu", "other", "qqbot"]
    assert config["model"] == "m"


def test_a_rollback_still_restores_previous_bytes_after_a_landed_write(readonly_home, monkeypatch):
    """The skip covers only bytes already in place: a write that landed before a failure rolls back."""
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm.publication import PluginSelection

    home, repo = readonly_home
    with runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["feishu", "other", "qqbot"], "disabled": []})
        change.publish(repo)
        assert (home / "config.yaml").read_bytes() != _CONFIG
        recover_publication(repo)  # the build failed before finish_publication committed

    assert not _journal(repo).exists()
    assert (home / "config.yaml").read_bytes() == _CONFIG
