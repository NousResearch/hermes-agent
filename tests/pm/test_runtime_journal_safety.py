"""Recovery refuses corrupted metadata and never overwrites unrelated config."""
import errno
import json
import os
from pathlib import Path

import pytest

from pm.environments import install_state_dir
from hermes_cli.runtime_state import recover_publication, runtime_lock


def test_invalid_journal_cannot_write_outside_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    outside = tmp_path / "outside" / "config.yaml"
    outside.parent.mkdir()
    outside.write_text("untouched")
    state = install_state_dir(repo)
    state.mkdir(parents=True)
    journal = state / "publication.json"
    journal.write_text(json.dumps({"config": str(outside), "previous": "eA==", "facts_before": None}))
    with runtime_lock(repo), pytest.raises(RuntimeError, match="outside Hermes state"):
        recover_publication(repo)
    assert outside.read_text() == "untouched"
    assert journal.exists()


def test_recovery_skips_rewriting_untouched_config_and_metadata(tmp_path, monkeypatch):
    """#166016: a publication that failed before modifying an unwritable config.yaml (e.g.
    chattr +i) or plugin metadata must clear publication.json without rewriting the file."""
    import base64
    import hashlib
    from hermes_cli import runtime_state

    home = tmp_path / "home"
    profile = home / "profiles" / "immutable"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    state = install_state_dir(repo)
    state.mkdir(parents=True)
    journal = state / "publication.json"

    config = profile / "config.yaml"
    original = b"plugins:\n  enabled: []\n"
    config.write_bytes(original)
    journal.write_text(json.dumps({
        "config": str(config),
        "previous": base64.b64encode(original).decode(),
        "config_after": hashlib.sha256(b"plugins:\n  enabled: [x]\n").hexdigest(),
        "facts_before": None,
    }))

    def fail_write(path, _data):
        raise PermissionError(1, "Operation not permitted", str(path))

    monkeypatch.setattr(runtime_state, "_atomic_bytes", fail_write)
    with runtime_lock(repo):
        recover_publication(repo)
    assert config.read_bytes() == original
    assert not journal.exists()

    plugins = profile / "plugins"
    target = plugins / "example"
    target.mkdir(parents=True)
    metadata = plugins / ".install-metadata.json"
    old_meta = b"{}\n"
    metadata.write_bytes(old_meta)
    journal.write_text(json.dumps({
        "kind": "plugin",
        "target": str(target),
        "backup": str(plugins / ".previous-unused"),
        "metadata": str(metadata),
        "target_existed": True,
        "facts_before": None,
        "metadata_before": base64.b64encode(old_meta).decode(),
        "metadata_after": base64.b64encode(b'{"example":{}}\n').decode(),
    }))
    with runtime_lock(repo):
        recover_publication(repo)
    assert metadata.read_bytes() == old_meta
    assert not journal.exists()


@pytest.mark.platforms("posix")
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root bypasses file modes")
@pytest.mark.parametrize("why", ["read-only-directory", "read-only-file", "another-account", "mount-point"])
def test_a_link_to_a_file_we_may_not_replace_becomes_the_homes_own_config(tmp_path, monkeypatch, why):
    """Publication replaces such a link instead of writing through it (a Nix store, a container's bind mount).
    Interrupted before that, recovery has nothing to undo: the link stays."""
    from hermes_yaml import safe_load
    from pm import paths, publication

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    original = b"plugins:\n  enabled: [old]\nmodel: m\n"
    linked = tmp_path / "outside" / "config.yaml"
    linked.parent.mkdir()
    linked.write_bytes(original)
    replace = os.replace

    def refuse_the_mount_point(source, target):
        if Path(target) == linked:
            raise OSError(errno.EBUSY, os.strerror(errno.EBUSY), str(target))
        replace(source, target)

    if why == "read-only-directory":
        linked.parent.chmod(0o555)
    elif why == "read-only-file":
        linked.chmod(0o444)
    elif why == "another-account":
        monkeypatch.setattr(os, "geteuid", lambda: linked.stat().st_uid + 1)
    else:
        monkeypatch.setattr(os, "replace", refuse_the_mount_point)
    config = home / "config.yaml"
    config.symlink_to(linked)
    journal = install_state_dir(repo) / "publication.json"
    write = publication.durable_write_bytes

    def stop_after_the_journal(path, data):
        if path != journal:
            raise KeyboardInterrupt
        write(path, data)

    def publish():
        publication.PluginSelection({"home": str(home), "enabled": ["new"], "disabled": []}).publish(repo)

    with runtime_lock(repo):
        with monkeypatch.context() as interrupted, pytest.raises(KeyboardInterrupt):
            interrupted.setattr(publication, "durable_write_bytes", stop_after_the_journal)
            publish()
        assert journal.exists()
        recover_publication(repo)
        assert config.is_symlink()
        assert not journal.exists()

        publish()
        assert not config.is_symlink()
        assert safe_load(config.read_bytes()) == {"plugins": {"enabled": ["new"], "disabled": []}, "model": "m"}
        assert linked.read_bytes() == original
        recover_publication(repo)
    assert config.read_bytes() == linked.read_bytes() == original
