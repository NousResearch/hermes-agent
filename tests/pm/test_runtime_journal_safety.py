"""Recovery refuses corrupted metadata and never overwrites unrelated config."""
import json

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


@pytest.mark.parametrize("operation_name", ["finish_publication", "recover_publication"])
def test_publication_journal_read_failure_is_controlled(tmp_path, monkeypatch, operation_name):
    from hermes_cli import runtime_state

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"

    def fail_read(_path):
        raise PermissionError("journal is unreadable")

    monkeypatch.setattr(runtime_state, "_bytes", fail_read)
    with pytest.raises(RuntimeError, match="cannot recover dependency publication") as error:
        getattr(runtime_state, operation_name)(repo)

    assert isinstance(error.value.__cause__, PermissionError)


def test_missing_journal_is_only_idempotent_for_recovery(tmp_path, monkeypatch):
    from hermes_cli.runtime_state import finish_publication, recover_publication

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"

    recover_publication(repo)
    with pytest.raises(RuntimeError, match="publication journal is missing"):
        finish_publication(repo)


@pytest.mark.parametrize("bad_record", [[], None, "not an object"])
def test_non_object_publication_record_is_controlled_and_preserved(tmp_path, monkeypatch, bad_record):
    from hermes_cli import runtime_state
    from pm.environments import install_state_dir

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    repo = tmp_path / "repo"
    state = install_state_dir(repo)
    state.mkdir(parents=True)
    journal = state / "publication.json"
    contents = json.dumps(bad_record).encode()
    journal.write_bytes(contents)

    with pytest.raises(RuntimeError, match="publication record must be a JSON object"):
        runtime_state.recover_publication(repo)
    with pytest.raises(RuntimeError, match="publication record must be a JSON object"):
        runtime_state.finish_publication(repo)

    assert journal.read_bytes() == contents


def test_finish_rejects_incomplete_record_before_committing_it(tmp_path, monkeypatch):
    from hermes_cli.runtime_state import finish_publication
    from pm.environments import install_state_dir

    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    config = home / "config.yaml"
    state = install_state_dir(repo)
    state.mkdir(parents=True)
    journal = state / "publication.json"
    contents = json.dumps({
        "config": str(config),
        "config_after": "0" * 64,
        "facts_before": None,
    }).encode()
    journal.write_bytes(contents)

    with pytest.raises(RuntimeError, match="previous"):
        finish_publication(repo)

    assert journal.read_bytes() == contents


def test_unbuilt_publication_keeps_primary_error_when_recovery_fails(tmp_path, monkeypatch):
    from pm import install
    from hermes_cli import runtime_state

    repo = tmp_path / "repo"
    primary = RuntimeError("finish failed")
    recovery = RuntimeError("recovery failed")
    monkeypatch.setattr(install.paths, "repo_root", lambda: repo)

    def fail_finish(_project):
        raise primary

    def fail_recovery(_project):
        raise recovery

    monkeypatch.setattr(runtime_state, "finish_publication", fail_finish)
    monkeypatch.setattr(runtime_state, "recover_publication", fail_recovery)

    class Change:
        def publish(self, _project):
            pass

    with pytest.raises(RuntimeError, match="finish failed") as error:
        install._publish_unbuilt(Change(), "test")

    assert error.value is primary
    assert error.value.__cause__ is recovery
    assert any("recovery failed" in note for note in error.value.__notes__)
