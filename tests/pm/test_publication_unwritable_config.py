"""A read-only (bind-mounted) config.yaml must not strand a publication journal."""
import base64
import errno
import hashlib
import json
import os

import pytest

CONFIG = b"plugins:\n  enabled: [feishu]\n  disabled: []\nmodel: m\n"


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from pm import paths

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    (home / "config.yaml").write_bytes(CONFIG)
    return home, repo


def _journal(repo, home, previous, after=b"changed\n", **extra):
    from pm.environments import install_state_dir, runtime_facts_path
    from pm.filesystem import file_digest

    path = install_state_dir(repo) / "publication.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"config": str(home / "config.yaml"),
           "previous": base64.b64encode(previous).decode() if previous is not None else None,
           "facts_before": file_digest(runtime_facts_path(repo)),
           "config_after": hashlib.sha256(after).hexdigest(), **extra}
    path.write_bytes(json.dumps(row).encode())
    return path


def _ebusy(*_a, **_k):
    raise OSError(errno.EBUSY, "Device or resource busy")


def test_recovery_skips_rewrite_when_config_already_equals_previous(prepared, monkeypatch):
    from hermes_cli import runtime_state

    home, repo = prepared
    journal = _journal(repo, home, CONFIG)
    monkeypatch.setattr(os, "replace", _ebusy)
    runtime_state.recover_publication(repo)
    assert not journal.exists()
    assert (home / "config.yaml").read_bytes() == CONFIG


def test_recovery_skips_rewrite_when_config_absent_and_previous_none(prepared, monkeypatch):
    from hermes_cli import runtime_state

    home, repo = prepared
    (home / "config.yaml").unlink()
    journal = _journal(repo, home, None)
    monkeypatch.setattr(os, "replace", _ebusy)
    runtime_state.recover_publication(repo)
    assert not journal.exists()


def test_recovery_still_rolls_back_the_proposed_bytes(prepared):
    from hermes_cli import runtime_state

    home, repo = prepared
    after = b"plugins:\n  enabled: [a]\n"
    (home / "config.yaml").write_bytes(after)
    journal = _journal(repo, home, CONFIG, after)
    runtime_state.recover_publication(repo)
    assert (home / "config.yaml").read_bytes() == CONFIG
    assert not journal.exists()


def test_recovery_still_refuses_unrelated_bytes(prepared):
    from hermes_cli import runtime_state

    home, repo = prepared
    (home / "config.yaml").write_bytes(b"something: else\n")
    journal = _journal(repo, home, CONFIG)
    with pytest.raises(RuntimeError, match="config changed after publication began"):
        runtime_state.recover_publication(repo)
    assert journal.exists()
    assert (home / "config.yaml").read_bytes() == b"something: else\n"


def _journal_path(repo):
    from pm.environments import install_state_dir

    return install_state_dir(repo) / "publication.json"


def test_publish_removes_its_journal_when_config_is_unwritable(prepared, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import publication

    home, repo = prepared
    journal = _journal_path(repo)
    journal_present_at_write = []
    real = publication.durable_write_bytes

    def write(path, data, *a, **k):
        if path.name == "config.yaml":
            journal_present_at_write.append(journal.exists())
            raise OSError(errno.EROFS, "Read-only file system")
        return real(path, data, *a, **k)

    monkeypatch.setattr(publication, "durable_write_bytes", write)
    with runtime_lock(repo):
        change = publication.PluginSelection({"home": str(home), "enabled": ["feishu", "qqbot"], "disabled": []})
        with pytest.raises(OSError) as err:
            change.publish(repo)
    assert err.value.errno == errno.EROFS
    assert journal_present_at_write == [True]  # the failure path ran with a journal to clean up
    assert not journal.exists()
    assert (home / "config.yaml").read_bytes() == CONFIG


def test_publish_keeps_its_journal_when_a_failed_write_left_the_config_changed(prepared, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import publication

    home, repo = prepared
    real = publication.durable_write_bytes

    def write(path, data, *a, **k):
        if path.name == "config.yaml":
            real(path, b"plugins:\n  enabled: [torn]\n", *a, **k)  # a partial/concurrent change
            raise OSError(errno.EIO, "Input/output error")
        return real(path, data, *a, **k)

    monkeypatch.setattr(publication, "durable_write_bytes", write)
    with runtime_lock(repo):
        change = publication.PluginSelection({"home": str(home), "enabled": ["feishu", "qqbot"], "disabled": []})
        with pytest.raises(OSError):
            change.publish(repo)
    assert _journal_path(repo).exists()
    assert (home / "config.yaml").read_bytes() == b"plugins:\n  enabled: [torn]\n"


def _eviction(monkeypatch, repo, edits):
    """A PluginEviction whose rendered edits are *edits* ([(config path, previous, proposed)])."""
    from pm import plugin_eviction, publication

    monkeypatch.setattr(publication, "selection_snapshot", dict)
    eviction = plugin_eviction.PluginEviction.__new__(plugin_eviction.PluginEviction)
    eviction.configs = {}
    eviction.edits = list(edits)
    table = {path.parent: new for path, _p, new in edits}
    eviction._render = lambda home, _previous: table[home]
    return eviction


@pytest.fixture
def two_homes(prepared):
    home, repo = prepared
    other = home / "profiles" / "b"
    other.mkdir(parents=True)
    other_config = other / "config.yaml"
    other_config.write_bytes(b"model: other\n")
    return home / "config.yaml", other_config, repo


def test_eviction_publish_removes_its_journal_when_every_config_is_unwritable(two_homes, monkeypatch):
    from pm import publication

    a, b, repo = two_homes
    eviction = _eviction(monkeypatch, repo, [(a, a.read_bytes(), b"a: new\n"), (b, b.read_bytes(), b"b: new\n")])
    journal = _journal_path(repo)
    present = []
    real = publication.durable_write_bytes

    def write(path, data, *args, **kwargs):
        if path.name == "config.yaml":
            present.append(journal.exists())
            raise OSError(errno.EROFS, "Read-only file system")
        return real(path, data, *args, **kwargs)

    monkeypatch.setattr(publication, "durable_write_bytes", write)
    with pytest.raises(OSError) as err:
        eviction.publish(repo)
    assert err.value.errno == errno.EROFS
    assert present == [True]
    assert not journal.exists()
    assert a.read_bytes() == CONFIG and b.read_bytes() == b"model: other\n"


def test_eviction_partial_write_keeps_the_journal_and_recovery_restores_the_written_config(two_homes, monkeypatch):
    from hermes_cli import runtime_state
    from pm import publication

    a, b, repo = two_homes
    eviction = _eviction(monkeypatch, repo, [(a, a.read_bytes(), b"a: new\n"), (b, b.read_bytes(), b"b: new\n")])
    real = publication.durable_write_bytes

    def write(path, data, *args, **kwargs):
        if path == b:
            raise OSError(errno.EROFS, "Read-only file system")
        return real(path, data, *args, **kwargs)

    monkeypatch.setattr(publication, "durable_write_bytes", write)
    with pytest.raises(OSError):
        eviction.publish(repo)
    journal = _journal_path(repo)
    assert journal.exists()
    assert a.read_bytes() == b"a: new\n" and b.read_bytes() == b"model: other\n"

    runtime_state.recover_publication(repo)
    assert a.read_bytes() == CONFIG  # the written config is restored
    assert b.read_bytes() == b"model: other\n"  # the untouched one is left alone
    assert not journal.exists()


def test_multi_config_recovery_skips_the_unchanged_entry_and_rolls_back_the_other(two_homes, monkeypatch):
    from hermes_cli import runtime_state
    from pm.filesystem import file_digest
    from hermes_cli.runtime_state import runtime_facts_path

    a, b, repo = two_homes
    a_prev, b_prev, b_after = a.read_bytes(), b"model: before\n", b"model: after\n"
    b.write_bytes(b_after)
    journal = _journal_path(repo)
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_bytes(json.dumps({
        "configs": [
            {"config": str(a), "previous": base64.b64encode(a_prev).decode(),
             "config_after": hashlib.sha256(b"a: new\n").hexdigest()},
            {"config": str(b), "previous": base64.b64encode(b_prev).decode(),
             "config_after": hashlib.sha256(b_after).hexdigest()}],
        "facts_before": file_digest(runtime_facts_path(repo))}).encode())

    real_replace, targets = os.replace, []

    def replace(src, dst, *args, **kwargs):
        targets.append(os.fspath(dst))
        if os.fspath(dst) == str(a):
            raise OSError(errno.EBUSY, "Device or resource busy")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", replace)
    runtime_state.recover_publication(repo)
    assert str(a) not in targets  # the unchanged entry was not rewritten
    assert a.read_bytes() == a_prev
    assert b.read_bytes() == b_prev
    assert not journal.exists()


def test_eviction_skips_a_home_whose_render_is_unchanged_and_journals_only_the_other(two_homes, monkeypatch):
    from pm import publication

    a, b, repo = two_homes
    reindented = b"model: m\nplugins:\n    enabled:\n        - feishu\n    disabled: []\n"  # same document as CONFIG
    eviction = _eviction(monkeypatch, repo, [(a, a.read_bytes(), reindented), (b, b.read_bytes(), b"b: new\n")])
    journal = _journal_path(repo)
    written, journaled = [], []
    real = publication.durable_write_bytes

    def write(path, data, *args, **kwargs):
        if path.name == "config.yaml":
            written.append(path)
            row = json.loads(journal.read_bytes())
            journaled.append([entry["config"] for entry in row.get("configs", [row])])
        return real(path, data, *args, **kwargs)

    monkeypatch.setattr(publication, "durable_write_bytes", write)
    eviction.publish(repo)
    assert written == [b]  # the unchanged home is never rewritten (a read-only mount stays untouched)
    assert journaled == [[str(b)]]  # and is not journaled for a rollback it does not need
    assert a.read_bytes() == CONFIG and b.read_bytes() == b"b: new\n"


def test_eviction_still_replaces_a_symlinked_config_whose_render_is_unchanged(prepared, monkeypatch):
    """A profile whose config.yaml links to another home's gets its own document, as on main, even when
    its render is unchanged: skipped, the link would carry the other home's edit to this profile."""
    home, repo = prepared
    a = home / "config.yaml"
    other = home / "profiles" / "b"
    other.mkdir(parents=True)
    link = other / "config.yaml"
    link.symlink_to(a)
    reindented = b"model: m\nplugins:\n    enabled:\n        - feishu\n    disabled: []\n"
    eviction = _eviction(monkeypatch, repo, [(link, a.read_bytes(), reindented), (a, a.read_bytes(), b"a: new\n")])
    eviction.publish(repo)
    assert not link.is_symlink()
    assert link.read_bytes() == reindented
    assert a.read_bytes() == b"a: new\n"
