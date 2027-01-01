"""A plugin selection published while another process writes the same config.yaml.

The other writer is a real second process using the real config writer; the publication guard is the
real one. An edit to a key outside the plugin selection (a dashboard prompt's answer) must not refuse
the publication nor be overwritten by it; an edit to the selection itself still refuses it.
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _write_key_from_another_process(home: Path, key: str, value: str) -> None:
    code = ("import sys, json\n"
            "from hermes_cli.config_backend import write_config_key\n"
            "write_config_key(sys.argv[1], sys.argv[2], json.loads(sys.argv[3]))\n")
    subprocess.run([sys.executable, "-c", code, str(home / "config.yaml"), key, value],
                   cwd=_REPO, env={"HERMES_HOME": str(home), "HOME": str(home.parent), "PATH": "/usr/bin:/bin",
                                   "PYTHONPATH": str(_REPO)}, check=True, timeout=120)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    from pm import paths

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    (home / "config.yaml").write_text("plugins:\n  enabled: [feishu]\n  disabled: []\nmodel: m\n", encoding="utf-8")
    return home, repo


def test_an_unrelated_key_written_meanwhile_neither_refuses_nor_is_lost(prepared):
    """The default install of a platform plugin enabled it while the user answered the dashboard's metrics
    prompt: the whole-file compare refused the enable, leaving the plugin installed but disabled."""
    from hermes_cli.runtime_state import finish_publication, runtime_lock
    from hermes_yaml import safe_load
    from pm.publication import PluginSelection

    home, repo = prepared
    with runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["feishu", "qqbot"], "disabled": []})
        _write_key_from_another_process(home, "telemetry.shared_metrics.prompted", "true")
        change.publish(repo)
        finish_publication(repo)

    config = safe_load((home / "config.yaml").read_text(encoding="utf-8"))
    assert config["plugins"]["enabled"] == ["feishu", "qqbot"]
    assert config["telemetry"]["shared_metrics"]["prompted"] is True
    assert config["model"] == "m"


def test_a_plugin_selection_written_meanwhile_still_refuses_and_survives(prepared):
    from hermes_cli.runtime_state import runtime_lock
    from pm.publication import PluginSelection, SelectionChanged

    home, repo = prepared
    with runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["feishu", "qqbot"], "disabled": []})
        _write_key_from_another_process(home, "plugins.enabled", '["feishu", "other"]')
        theirs = (home / "config.yaml").read_bytes()
        with pytest.raises(SelectionChanged, match="changed while preparing publication"):
            change.publish(repo)

    assert (home / "config.yaml").read_bytes() == theirs


@pytest.mark.parametrize("case", ["creation", "selection", "provider", "eviction"])
def test_edit_after_the_selection_scan_is_not_adopted_as_the_publish_base(prepared, monkeypatch, case):
    from hermes_cli.runtime_state import runtime_lock
    from pm import publication
    from pm.environments import install_state_dir
    from pm.plugin_eviction import PluginEviction

    home, repo = prepared
    config = home / "config.yaml"
    if case == "creation":
        config.unlink()
    with runtime_lock(repo):
        if case == "eviction":
            plugin = home / "plugins" / "feishu"
            plugin.mkdir(parents=True)
            change = PluginEviction([(plugin.parent, plugin.name, plugin)], {plugin: "cannot build"})
        else:
            change = publication.PluginSelection({"home": str(home), "enabled": ["qqbot"], "disabled": [],
                                                  "created_config": {"_config_version": 1}})
        scan = publication.selection_snapshot
        theirs = None

        def scan_then_edit():
            nonlocal theirs
            snapshot = scan()
            if theirs is None:
                if case == "provider":
                    _write_key_from_another_process(home, "memory.provider", '"other"')
                else:
                    _write_key_from_another_process(home, "plugins.enabled", '["other"]')
                theirs = config.read_bytes()
            return snapshot

        monkeypatch.setattr(publication, "selection_snapshot", scan_then_edit)
        with pytest.raises(publication.SelectionChanged):
            change.publish(repo)
        assert config.read_bytes() == theirs
        assert not (install_state_dir(repo) / "publication.json").exists()


def test_a_direct_edit_during_the_journal_write_survives(prepared, monkeypatch):
    from hermes_cli.runtime_state import runtime_lock
    from pm import publication
    from pm.environments import install_state_dir

    home, repo = prepared
    config = home / "config.yaml"
    theirs = b"plugins: {enabled: [other]}\n"
    write = publication.durable_write_bytes

    def write_then_edit(path, data):
        write(path, data)
        if path.name == "publication.json":
            config.write_bytes(theirs)  # an editor that does not take Hermes' lock

    with runtime_lock(repo):
        change = publication.PluginSelection({"home": str(home), "enabled": ["qqbot"], "disabled": []})
        monkeypatch.setattr(publication, "durable_write_bytes", write_then_edit)
        with pytest.raises(publication.SelectionChanged):
            change.publish(repo)
        assert config.read_bytes() == theirs
        assert not (install_state_dir(repo) / "publication.json").exists()


@pytest.mark.require_symlinks
def test_a_link_redirected_during_the_journal_write_is_not_written_through(prepared, monkeypatch):
    """The copy it leads to by then reads the same, but a write to the first file would never reach Hermes."""
    from hermes_cli.runtime_state import runtime_lock
    from pm import publication

    home, repo = prepared
    config = home / "config.yaml"
    before = config.read_bytes()
    first, copy = home.parent / "dotfiles.yaml", home.parent / "copy.yaml"
    config.symlink_to(config.rename(first))
    copy.write_bytes(before)
    write = publication.durable_write_bytes

    def write_then_redirect(path, data):
        write(path, data)
        if path.name == "publication.json":
            config.unlink()
            config.symlink_to(copy)

    with runtime_lock(repo):
        change = publication.PluginSelection({"home": str(home), "enabled": ["qqbot"], "disabled": []})
        monkeypatch.setattr(publication, "durable_write_bytes", write_then_redirect)
        with pytest.raises(publication.SelectionChanged):
            change.publish(repo)
    assert first.read_bytes() == copy.read_bytes() == before


@pytest.mark.parametrize("linked", [False, pytest.param(True, marks=pytest.mark.require_symlinks)])
@pytest.mark.parametrize("existing", [False, True])
def test_eviction_rolls_back_only_its_own_edits_on_a_late_profile_conflict(prepared, monkeypatch, existing, linked):
    from hermes_cli.runtime_state import recover_publication, runtime_lock
    from pm import publication
    from pm.environments import install_state_dir
    from pm.plugin_eviction import PluginEviction

    home, repo = prepared
    first = home / "config.yaml"
    if linked:
        first.symlink_to(first.rename(home.parent / "dotfiles.yaml"))
    before = first.read_bytes()
    profile = home / "profiles" / "work"
    second = profile / "config.yaml"
    trees = [root / "plugins" / "feishu" for root in (home, profile)]
    for tree in trees:
        tree.mkdir(parents=True)
    (profile / "SOUL.md").touch()  # a live profile even without a config yet
    if existing:
        second.write_bytes(before)
    theirs = b"plugins: {enabled: [other]}\n"
    replace = os.replace

    def edit_second_after_first(source, target):
        replace(source, target)
        if Path(target) == first.resolve() and first.read_bytes() != before:
            second.write_bytes(theirs)

    with runtime_lock(repo):
        change = PluginEviction([(tree.parent, tree.name, tree) for tree in trees],
                                {tree.resolve(): "cannot build" for tree in trees})
        monkeypatch.setattr(os, "replace", edit_second_after_first)
        with pytest.raises(publication.SelectionChanged):
            change.publish(repo)
        assert first.read_bytes() == before  # no partial eviction visible to the next lock holder
        recover_publication(repo)
        assert first.read_bytes() == before
        assert first.is_symlink() is linked
        assert second.read_bytes() == theirs
        assert not (install_state_dir(repo) / "publication.json").exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target_in_batch", [False, True])
def test_eviction_rollback_keeps_an_edit_started_after_replacing_a_link(prepared, monkeypatch, target_in_batch):
    from hermes_cli import runtime_state
    from hermes_cli.config_backend import write_config_key
    from hermes_yaml import safe_load
    from pm import publication
    from pm.plugin_eviction import PluginEviction
    from tests.lock_contention import watch_file_lock_contention
    from tests.waiting import wait_until

    home, repo = prepared
    first = home / "config.yaml"
    profile = home / "profiles" / "work"
    trees = [root / "plugins" / "feishu" for root in (home, profile)]
    for tree in trees:
        tree.mkdir(parents=True)
    second = profile / "config.yaml"
    target = first.rename(second if target_in_batch else home / "settings.yaml")
    first.symlink_to(target)
    if not target_in_batch:
        second.write_bytes(first.read_bytes())
    theirs = b"plugins: {enabled: [other]}\n"
    waiting = watch_file_lock_contention(monkeypatch)
    write = publication.durable_write_bytes
    restore = runtime_state._atomic_bytes
    peer = None

    def conflict_after_first(path, data):
        write(path, data)
        if path == first:
            second.write_bytes(theirs)

    def start_peer_before_restore(path, data):
        nonlocal peer
        future = pool.submit(write_config_key, first, "terminal.cwd", "work")
        peer = future
        wait_until(lambda: waiting.is_set() or future.done(), timeout=10)
        restore(path, data)

    monkeypatch.setattr(publication, "durable_write_bytes", conflict_after_first)
    monkeypatch.setattr(runtime_state, "_atomic_bytes", start_peer_before_restore)
    with ThreadPoolExecutor(max_workers=1) as pool, runtime_state.runtime_lock(repo):
        change = PluginEviction([(tree.parent, tree.name, tree) for tree in trees],
                                {tree.resolve(): "cannot build" for tree in trees})
        with pytest.raises(publication.SelectionChanged):
            change.publish(repo)
        assert peer is not None
        peer.result(timeout=10)
    doc = safe_load(first.read_bytes())
    assert doc["plugins"]["enabled"] == ["feishu"]
    assert doc.get("terminal", {}).get("cwd") == "work"
    assert second.read_bytes() == theirs


@pytest.fixture
def pm_waiting(monkeypatch):
    import fcntl
    from threading import Event

    waiting = Event()
    flock = fcntl.flock

    def observe_wait(fd, flags):
        try:
            return flock(fd, flags)
        except BlockingIOError:
            waiting.set()
            raise

    monkeypatch.setattr(fcntl, "flock", observe_wait)
    return waiting


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("key,value", [("plugins.enabled", ["extra"]), ("memory.provider", "other"),
                                       ("terminal.cwd", "work")])
def test_selection_rechecks_other_live_profiles_after_waiting(prepared, pm_waiting, key, value):
    from hermes_cli.config_backend import path_write_lock, write_config_key
    from hermes_cli.runtime_state import finish_publication, runtime_lock
    from hermes_yaml import safe_load
    from pm.environments import install_state_dir
    from pm.publication import PluginSelection, SelectionChanged

    home, repo = prepared
    config = home / "config.yaml"
    before = config.read_bytes()
    other = home / "profiles" / "work" / "config.yaml"
    (other.parent / "plugins" / "extra").mkdir(parents=True)
    other.write_bytes(before)
    with ThreadPoolExecutor(max_workers=1) as pool, runtime_lock(repo):
        change = PluginSelection({"home": str(home), "enabled": ["qqbot"], "disabled": []})
        assert other in change.configs
        with path_write_lock(config, "config"):
            future = pool.submit(change.publish, repo)
            assert pm_waiting.wait(5)
            write_config_key(other, key, value)
            theirs = other.read_bytes()
            section, field = key.split(".")
            assert safe_load(theirs)[section][field] == value
        if key == "terminal.cwd":
            future.result(timeout=10)
            finish_publication(repo)
            assert safe_load(config.read_bytes())["plugins"]["enabled"] == ["qqbot"]
        else:
            with pytest.raises(SelectionChanged):
                future.result(timeout=10)
            assert config.read_bytes() == before
        assert other.read_bytes() == theirs
        assert not (install_state_dir(repo) / "publication.json").exists()


@pytest.mark.platforms("windows", "posix")
def test_inactive_plugin_enabled_while_waiting_for_metadata_needs_a_new_selection(prepared, monkeypatch):
    from hermes_cli.config_backend import path_write_lock, write_config_key
    from hermes_cli.runtime_state import runtime_lock
    from pm.environments import install_state_dir
    from pm.publication import SelectionChanged, StagedPlugin
    from tests.lock_contention import watch_file_lock_contention

    home, repo = prepared
    target = home / "plugins" / "example"
    target.parent.mkdir()
    staged = home / "staged"
    staged.mkdir()
    (staged / "plugin.yaml").write_text('name: example\npython_dependencies: ["example-dep==1.0"]\n', encoding="utf-8")
    waiting = watch_file_lock_contention(monkeypatch)
    with ThreadPoolExecutor(max_workers=1) as pool, runtime_lock(repo):
        change = StagedPlugin({"staged": str(staged), "target": str(target), "target_digest": None,
                               "old_metadata": {}, "new_metadata": {"example": {"revision": "new"}}})
        assert not change.active
        with path_write_lock(change.metadata, "metadata"):
            future = pool.submit(change.publish, repo)
            assert waiting.wait(5)
            write_config_key(home / "config.yaml", "plugins.enabled", ["example"])
        with pytest.raises(SelectionChanged):
            future.result(timeout=10)
        assert staged.exists() and not target.exists()
        assert not change.metadata.exists()
        assert not (install_state_dir(repo) / "publication.json").exists()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("recover", [False, True], ids=["publish", "recover"])
@pytest.mark.parametrize("replaced", ["first", "work"])
def test_eviction_refuses_a_directory_replaced_while_waiting(prepared, pm_waiting, recover, replaced):
    from hermes_cli import runtime_state
    from hermes_cli.config_backend import path_write_lock
    from hermes_yaml import safe_load
    from pm.environments import install_state_dir
    from pm.plugin_eviction import PluginEviction
    from pm.workspace import enabled_plugin_entries

    home, repo = prepared
    profiles = home / "profiles"
    incoming = home / "incoming"
    configs = [profiles / name / "config.yaml" for name in ("first", "work")]
    for root in (configs[0].parent, configs[1].parent, incoming):
        (root / "plugins" / "feishu").mkdir(parents=True)
        (root / "config.yaml").write_bytes((home / "config.yaml").read_bytes())
    (incoming / "config.yaml.lock").touch()
    journal = install_state_dir(repo) / "publication.json"
    with ThreadPoolExecutor(max_workers=1) as pool, runtime_state.runtime_lock(repo):
        entries = enabled_plugin_entries(skip_invalid_secondary=True)
        change = PluginEviction(entries, {tree.resolve(): "cannot build" for _, _, tree in entries})
        if recover:
            change.publish(repo)
        before = [path.read_bytes() for path in configs]
        (incoming / "config.yaml").write_bytes((profiles / replaced / "config.yaml").read_bytes())
        operation = runtime_state.recover_publication if recover else change.publish
        with path_write_lock(configs[1], "config"):
            future = pool.submit(operation, repo)
            assert pm_waiting.wait(5)
            retired = (profiles / replaced).rename(home / "retired")
            incoming.rename(profiles / replaced)
        with pytest.raises(RuntimeError if recover else OSError, match="config lock path changed"):
            future.result(timeout=10)
        assert [path.read_bytes() for path in configs] == before
        assert (retired / "config.yaml").read_bytes() == (profiles / replaced / "config.yaml").read_bytes()
        assert journal.exists() is recover

        operation(repo)
        if not recover:
            runtime_state.finish_publication(repo)
        assert not journal.exists()
        for path in configs:
            assert safe_load(path.read_bytes())["plugins"]["enabled"] == (["feishu"] if recover else [])


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("recover", [False, True], ids=["publish", "recover"])
@pytest.mark.parametrize("target_in_batch", [False, True])
def test_eviction_refuses_a_profile_redirected_while_waiting(prepared, pm_waiting, recover, target_in_batch):
    from hermes_cli import runtime_state
    from hermes_cli.config_backend import path_write_lock
    from hermes_yaml import safe_load
    from pm.environments import install_state_dir
    from pm.plugin_eviction import PluginEviction
    from pm.workspace import enabled_plugin_entries

    home, repo = prepared
    profile = home / "profiles" / "work"
    profile.parent.mkdir()
    first = home / "first"
    second = (profile.parent if target_in_batch else home) / "second"
    for root in (first, second):
        (root / "plugins" / "feishu").mkdir(parents=True)
        (root / "config.yaml").write_bytes((home / "config.yaml").read_bytes())
    profile.symlink_to(first, target_is_directory=True)
    config = profile / "config.yaml"
    journal = install_state_dir(repo) / "publication.json"

    with ThreadPoolExecutor(max_workers=1) as pool, runtime_state.runtime_lock(repo):
        entries = enabled_plugin_entries(skip_invalid_secondary=True)
        change = PluginEviction(entries, {tree.resolve(): "cannot build" for _, _, tree in entries})
        if recover:
            change.publish(repo)
        # Identical bytes defeat both the selection check and the recovery digest.
        before = config.read_bytes()
        other = second / "config.yaml"
        if not target_in_batch:
            other.write_bytes(before)
        assert other.read_bytes() == before
        operation = runtime_state.recover_publication if recover else change.publish
        with path_write_lock(config, "config"):
            future = pool.submit(operation, repo)
            assert pm_waiting.wait(5)
            incoming = home / "incoming"
            incoming.symlink_to(second, target_is_directory=True)
            incoming.replace(profile)
        with pytest.raises(RuntimeError if recover else OSError, match="config lock path changed"):
            future.result(timeout=10)
        assert (first / "config.yaml").read_bytes() == other.read_bytes() == before
        assert journal.exists() is recover

        profile.unlink()
        profile.symlink_to(first, target_is_directory=True)
        operation(repo)
        if not recover:
            runtime_state.finish_publication(repo)
        assert not journal.exists()
        assert safe_load(config.read_bytes())["plugins"]["enabled"] == (["feishu"] if recover else [])


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("link_first", [False, True])
@pytest.mark.parametrize("shared", ["home", "dotfiles", "dotfiles-through-home"])
def test_eviction_keeps_linked_homes_independent(prepared, link_first, shared):
    """*shared*: the file both homes read is the default home's own, or one in the user's dotfiles."""
    from hermes_cli.config_backend import write_config_key
    from hermes_cli.runtime_state import finish_publication, runtime_lock
    from hermes_yaml import safe_load
    from pm.plugin_eviction import PluginEviction

    home, repo = prepared
    profile = home / "profiles" / "work"
    trees = [home / "plugins" / "feishu", profile / "plugins" / "qqbot"]
    for tree in trees:
        tree.mkdir(parents=True)
    config = home / "config.yaml"
    config.write_bytes(b"plugins: {enabled: [feishu, qqbot]}\n")
    if shared != "home":
        config.symlink_to(config.rename(home.parent / "dotfiles.yaml"))
    link = profile / "config.yaml"
    link.symlink_to(config.resolve() if shared == "dotfiles" else config)
    if link_first:
        trees.reverse()
    with runtime_lock(repo):
        change = PluginEviction([(tree.parent, tree.name, tree) for tree in trees],
                                {tree.resolve(): "cannot build" for tree in trees})
        change.publish(repo)
        finish_publication(repo)
    write_config_key(link, "terminal.cwd", "work")
    default = safe_load(config.read_bytes())
    work = safe_load(link.read_bytes())
    assert default["plugins"]["enabled"] == ["qqbot"]
    assert default["plugins"]["disabled"] == ["feishu"]
    assert work["plugins"]["enabled"] == ["feishu"]
    assert work["plugins"]["disabled"] == ["qqbot"]
    assert work["terminal"]["cwd"] == "work"
    assert "terminal" not in default


# PM and the CLI must contend on the same byte on Windows and the same flock on POSIX.
@pytest.mark.platforms("windows", "posix")
@pytest.mark.parametrize("writer", ["set", "unset", "key", "consent", "rollback"])
def test_a_writer_starting_during_replace_keeps_both_changes(prepared, monkeypatch, writer):
    from hermes_cli import runtime_state
    from hermes_cli.config import set_config_value, unset_config_value
    from hermes_cli.config_backend import write_config_key
    from hermes_cli.observability.shared_metrics_consent import save_consent
    from hermes_yaml import safe_load
    from pm import publication
    from tests.lock_contention import watch_file_lock_contention
    from tests.waiting import wait_until

    home, repo = prepared
    config = home / "config.yaml"
    waiting = watch_file_lock_contention(monkeypatch)
    write = publication.durable_write_bytes
    rollback = writer == "rollback"
    edit = {
        "set": lambda: set_config_value("model.default", "changed"),
        "unset": lambda: unset_config_value("model"),
        "key": lambda: write_config_key(config, "model", {"default": "changed"}),
        "consent": lambda: save_consent(False, False),
        "rollback": lambda: set_config_value("model.default", "changed"),
    }[writer]

    pending = None

    def race_replace(path, data):
        nonlocal pending
        if path == config:
            future = pool.submit(edit)
            pending = future
            wait_until(lambda: waiting.is_set() or future.done(), timeout=10)
        write(path, data)

    with ThreadPoolExecutor(max_workers=1) as pool, runtime_state.runtime_lock(repo):
        change = publication.PluginSelection({"home": str(home), "enabled": ["qqbot"], "disabled": []})
        if rollback:
            change.publish(repo)
            monkeypatch.setattr(runtime_state, "_atomic_bytes", race_replace)
            runtime_state.recover_publication(repo)
        else:
            monkeypatch.setattr(publication, "durable_write_bytes", race_replace)
            change.publish(repo)
            runtime_state.finish_publication(repo)
        assert pending is not None
        pending.result(timeout=10)
    doc = safe_load(config.read_bytes())
    assert doc["plugins"]["enabled"] == (["feishu"] if rollback else ["qqbot"])
    if writer == "consent":
        assert doc["telemetry"]["shared_metrics"]["enabled"] is False
    else:
        assert doc.get("model") == (None if writer == "unset" else {"default": "changed"})


@pytest.mark.platforms("posix")
def test_nested_config_write_cannot_reuse_a_displaced_lock(prepared):
    from hermes_cli.config_backend import path_write_lock, write_config_key

    home, _ = prepared
    path = home / "config.yaml"
    with path_write_lock(path, "config"):
        home.rename(home.with_name("retired"))
        home.mkdir()
        path.write_bytes(b"model: replacement\n")
        with pytest.raises(OSError, match="lock path"):
            write_config_key(path, "model", "stale")
    assert path.read_bytes() == b"model: replacement\n"


@pytest.mark.platforms("posix")
def test_waiting_config_writer_keeps_a_peer_edit_after_directory_replacement(prepared, monkeypatch):
    from hermes_cli.config_backend import path_write_lock, write_config_key
    from hermes_yaml import safe_load
    from tests.lock_contention import watch_file_lock_contention
    from tests.waiting import wait_until
    from utils import files

    home, _ = prepared
    path = home / "profiles" / "work" / "config.yaml"
    incoming = home / "incoming"
    for root in (path.parent, incoming):
        root.mkdir(parents=True)
        (root / "config.yaml").write_bytes((home / "config.yaml").read_bytes())
    waiting = watch_file_lock_contention(monkeypatch)
    dump = files._roundtrip_dump
    peer = None

    def start_peer_after_read(*args, **kwargs):
        nonlocal peer
        monkeypatch.setattr(files, "_roundtrip_dump", dump)
        waiting.clear()
        future = pool.submit(write_config_key, path, "terminal.cwd", "work")
        peer = future
        wait_until(lambda: waiting.is_set() or future.done(), timeout=10)
        dump(*args, **kwargs)

    monkeypatch.setattr(files, "_roundtrip_dump", start_peer_after_read)
    with ThreadPoolExecutor(max_workers=2) as pool:
        with path_write_lock(path, "config"):
            writer = pool.submit(write_config_key, path, "model", "changed")
            assert waiting.wait(5)
            path.parent.rename(home / "retired")
            incoming.rename(path.parent)
        writer.result(timeout=10)
        assert peer is not None
        peer.result(timeout=10)
    doc = safe_load(path.read_bytes())
    assert doc["model"] == "changed"
    assert doc.get("terminal", {}).get("cwd") == "work"


@pytest.mark.platforms("posix")
def test_waiting_config_set_keeps_a_peer_edit_when_publication_replaces_a_link(prepared, monkeypatch):
    from hermes_cli import config, runtime_state
    from hermes_cli.config_backend import write_config_key
    from hermes_yaml import safe_load
    from pm import publication
    from tests.lock_contention import watch_file_lock_contention
    from tests.waiting import wait_until

    home, repo = prepared
    path = home / "config.yaml"
    target = path.rename(home / "settings.yaml")
    path.symlink_to(target)
    waiting = watch_file_lock_contention(monkeypatch)
    write = publication.durable_write_bytes
    set_key = config._set_user_key
    edits = []

    def start_set_before_replace(dest, data):
        if dest == path:
            edits.append(pool.submit(config.set_config_value, "model.default", "changed"))
            assert waiting.wait(10)
        write(dest, data)

    def start_peer_after_read(*args):
        waiting.clear()
        peer = pool.submit(write_config_key, path, "terminal.cwd", "work")
        edits.append(peer)
        wait_until(lambda: waiting.is_set() or peer.done())
        return set_key(*args)

    monkeypatch.setattr(publication, "durable_write_bytes", start_set_before_replace)
    monkeypatch.setattr(config, "_set_user_key", start_peer_after_read)
    with ThreadPoolExecutor(max_workers=2) as pool, runtime_state.runtime_lock(repo):
        change = publication.PluginSelection({"home": str(home), "enabled": ["qqbot"], "disabled": []})
        change.publish(repo)
        runtime_state.finish_publication(repo)
        for edit in edits:
            edit.result(timeout=10)
    doc = safe_load(path.read_bytes())
    assert doc["plugins"]["enabled"] == ["qqbot"]
    assert doc["model"]["default"] == "changed"
    assert doc.get("terminal", {}).get("cwd") == "work"
