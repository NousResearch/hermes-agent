"""A launch re-parses a profile's config.yaml only when the file changed since a previous parse."""

import json

import pytest

from pm import plugins_state


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    monkeypatch.setattr(plugins_state, "_selection_cache_path", lambda: tmp_path / "cache" / "selection.json")
    home = tmp_path / "home"
    home.mkdir()
    return home


@pytest.fixture
def root(tmp_path, monkeypatch):
    """A real root home (``HERMES_HOME``): the cache lands where every launch looks for it."""
    monkeypatch.delenv("HERMES_CONFIG_BACKEND", raising=False)
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


@pytest.fixture
def parses(monkeypatch):
    """Count the full YAML reads while leaving them real."""
    calls = []
    real = plugins_state.read_home_selection
    monkeypatch.setattr(plugins_state, "read_home_selection", lambda h: calls.append(h) or real(h))
    return calls


def _write(home, text):
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(text, encoding="utf-8")


def _launch(home):
    """One launch's read of *home* through the cross-launch cache, as its currency check reads it."""
    with plugins_state.remembering_selections():
        cache = plugins_state._SelectionCache()
        selection = cache.read(home)
        cache.store([home])
    return selection


def test_an_unchanged_config_is_parsed_once_across_launches(home, parses):
    _write(home, "plugins:\n  enabled: [alpha, beta]\n  disabled: [beta]\nmemory:\n  provider: mem\nmodel: big\n")
    first = _launch(home)
    second = _launch(home)
    assert len(parses) == 1
    assert first == second == {"plugins": {"enabled": ["alpha", "beta"], "disabled": ["beta"]},
                               "memory": {"provider": "mem"}}


def test_an_edited_config_is_parsed_again_and_the_new_selection_wins(home, parses):
    _write(home, "plugins:\n  enabled: [alpha]\n")
    assert _launch(home)["plugins"]["enabled"] == ["alpha"]
    _write(home, "plugins:\n  enabled: [alpha, gamma]\n")
    assert _launch(home)["plugins"]["enabled"] == ["alpha", "gamma"]
    assert len(parses) == 2


def test_a_broken_config_still_refuses_and_is_never_cached(home, parses):
    _write(home, "plugins: [not, a, mapping]\n")
    for _ in range(2):
        with pytest.raises(ValueError):
            _launch(home)
    assert len(parses) == 2


def test_a_corrupt_cache_file_falls_back_to_the_parse(home, tmp_path, parses):
    _write(home, "plugins:\n  enabled: [alpha]\n")
    cache = tmp_path / "cache" / "selection.json"
    cache.parent.mkdir()
    cache.write_text("{not json", encoding="utf-8")
    assert _launch(home)["plugins"]["enabled"] == ["alpha"]
    assert len(parses) == 1


def test_a_remote_config_backend_never_uses_the_file_cache(home, parses, monkeypatch):
    from hermes_cli import config_backend

    monkeypatch.setenv(config_backend.BACKEND_ENV, "remote")
    _write(home, "plugins:\n  enabled: [alpha]\n")
    monkeypatch.setattr(plugins_state, "read_home_selection", lambda h: parses.append(h) or {"plugins": {}})
    _launch(home)
    _launch(home)
    assert len(parses) == 2


@pytest.fixture
def dotenv_backend(root, monkeypatch):
    """*root*'s ``.env`` selects the config backend; the process env does not name it, and this
    process has not run the deployment bootstrap yet."""
    from hermes_cli import config_backend

    monkeypatch.setenv(config_backend.BACKEND_ENV, "unset")
    monkeypatch.delenv(config_backend.BACKEND_ENV)  # restored to absent, whatever the bootstrap publishes
    monkeypatch.setattr(config_backend, "_BOOTSTRAPPED", False)
    _write(root, "plugins:\n  enabled: [local-plug]\n")
    return lambda kind: (root / ".env").write_text(f"{config_backend.BACKEND_ENV}={kind}\n", encoding="utf-8")


def _seed_cache(root, selection):
    import hashlib

    digest = hashlib.sha256((root / "config.yaml").read_bytes()).hexdigest()
    cache = root / "cache" / "plugin-selection.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"version": plugins_state._SELECTION_CACHE_VERSION,
                                 "homes": {str(root): {"digest": digest, "selection": selection}}}), encoding="utf-8")
    return cache


def test_a_backend_the_dotenv_selects_is_consulted_over_a_warm_file_cache(root, dotenv_backend, monkeypatch):
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from plugins.config_backends import remote

    dotenv_backend("remote")  # selected but unconfigured: the backend refuses rather than serving the file
    monkeypatch.delenv("HERMES_CONFIG_INSTANCE_ID", raising=False)
    cache = _seed_cache(root, {"plugins": {"enabled": ["STALE"]}})
    before = cache.read_bytes()
    remote._reset_for_tests()
    try:
        with pytest.raises(ConfigBackendUnavailable):
            _launch(root)
    finally:
        remote._reset_for_tests()
    assert cache.read_bytes() == before


def test_a_backend_the_dotenv_selects_never_lands_in_a_cold_file_cache(root, dotenv_backend, monkeypatch):
    from hermes_cli import config_backend

    class Served(config_backend.FileBackend):
        name = "served"

        def read_user_doc(self, home):
            return {"plugins": {"enabled": ["served-plug"]}}

    real = config_backend._backend_for
    monkeypatch.setattr(config_backend, "_backend_for", lambda kind: Served() if kind == "served" else real(kind))
    dotenv_backend("served")
    assert _launch(root)["plugins"]["enabled"] == ["served-plug"]
    assert not (root / "cache" / "plugin-selection.json").exists()


_OLDER_CONFIG_BACKEND_CHILD = """
import json, sys
from pathlib import Path
from hermes_cli import config_backend
# Older modules lack this name; dropping it keeps the child on that surface if this one gains it.
vars(config_backend).pop("selected_backend_name", None)
from pm import plugins_state
home = Path(sys.argv[1])
print(json.dumps({"home": plugins_state.read_home_selection(home)["plugins"]["enabled"],
                  "pass": [str(plugins_dir) for plugins_dir in plugins_state.enabled_selection()]}))
"""


def test_the_selection_reads_through_a_config_backend_imported_before_this_checkout(root):
    """``hermes update`` rewrites a source checkout under a long-lived REPL or TUI backend that already
    holds ``hermes_cli.config_backend``; the plugin selection it reads later imports ``pm.plugins_state``
    from the new tree, which must ask the old module only for names it has always had."""
    import os
    import subprocess
    import sys

    _write(root, "plugins:\n  enabled: [local-plug]\n")
    env = {key: value for key, value in os.environ.items() if key != "HERMES_CONFIG_BACKEND"}
    child = subprocess.run([sys.executable, "-c", _OLDER_CONFIG_BACKEND_CHILD, str(root)],
                           env={**env, "HERMES_HOME": str(root)}, capture_output=True, text=True,
                           timeout=60, check=False)
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout.splitlines()[-1]) == {"home": ["local-plug"], "pass": [str(root / "plugins")]}


def test_a_rewrite_the_stat_signature_cannot_see_is_still_noticed(home, parses, monkeypatch):
    """A filesystem with whole-second (or coarse-tick) timestamps gives two same-size in-place writes
    one stat signature. The cache outlives the process, so content, not stat, must decide a hit."""
    from hermes_cli import config_backend

    monkeypatch.setattr(config_backend, "config_version", lambda _path: (1, 2, 3, 4))
    _write(home, "plugins:\n  enabled: [alpha]\n")
    _launch(home)
    _write(home, "plugins:\n  enabled: [omega]\n")
    assert _launch(home)["plugins"]["enabled"] == ["omega"]


def test_the_shared_cache_keeps_only_the_selection_and_no_deleted_profile(root):
    """The file lives in the root home and covers every profile: it holds the three fields the
    selection reads, never the rest of a profile's sections, and forgets a profile once it is gone."""
    import shutil

    other = root / "profiles" / "other"
    _write(other, "plugins:\n  enabled: [beta]\nmemory:\n  provider: mem\n  mem:\n    api_key: canary-provider-setting\n")
    _write(root, "plugins:\n  enabled: [alpha]\n  disabled_by_update: {alpha: {enabled: true}}\n")
    with plugins_state.remembering_selections():
        plugins_state.enabled_selection()
    cache = root / "cache" / "plugin-selection.json"
    assert set(json.loads(cache.read_text(encoding="utf-8"))["homes"]) == {str(root), str(other)}
    assert "canary-provider-setting" not in cache.read_text(encoding="utf-8")
    assert "disabled_by_update" not in cache.read_text(encoding="utf-8")

    shutil.rmtree(other)
    _write(root, "plugins:\n  enabled: [alpha, gamma]\n")
    with plugins_state.remembering_selections():
        plugins_state.enabled_selection()
    assert set(json.loads(cache.read_text(encoding="utf-8"))["homes"]) == {str(root)}


def test_one_selection_pass_reads_and_writes_the_cache_once_whatever_the_profile_count(root, monkeypatch):
    """One selection pass loads and writes the shared cache at most once, however many profiles it reads."""
    for name in ("p1", "p2", "p3", "p4"):
        _write(root / "profiles" / name, f"plugins:\n  enabled: [{name}-plug]\n")
    _write(root, "plugins:\n  enabled: [root-plug]\n")
    loads, stores = [], []
    real_load, real_store = plugins_state._load_selection_cache, plugins_state._store_selection_cache
    monkeypatch.setattr(plugins_state, "_load_selection_cache", lambda: loads.append(1) or real_load())
    monkeypatch.setattr(plugins_state, "_store_selection_cache", lambda homes: stores.append(1) or real_store(homes))

    with plugins_state.remembering_selections():
        plugins_state.enabled_selection()  # cold: every home misses
        assert (len(loads), len(stores)) == (1, 1)
        plugins_state.enabled_selection()  # warm: nothing changed, nothing to write
        assert (len(loads), len(stores)) == (2, 1)


def test_a_selection_read_outside_the_currency_check_writes_nothing_into_the_home(root, parses):
    """Admission, publication and eviction read the selection, and a shipped caller's member list reads
    it too: none of them writes into the home. They still use what a launch's currency check kept."""
    _write(root, "plugins:\n  enabled: [alpha]\n")
    cache = root / "cache" / "plugin-selection.json"
    plugins_state.enabled_selection()
    assert not cache.exists()
    with plugins_state.remembering_selections():
        plugins_state.enabled_selection()
    before = cache.read_bytes()
    assert list(plugins_state.enabled_selection()) == [root / "plugins"]
    assert len(parses) == 2  # the third pass read the kept selection, not the YAML
    assert cache.read_bytes() == before
    _assert_read_only(root, cache, ["alpha", "gamma"])


def _assert_read_only(root, cache, names):
    """An ordinary read of an edited config.yaml sees the edit and leaves the cache file as it was."""
    before = cache.read_bytes()
    _write(root, f"plugins:\n  enabled: [{', '.join(names)}]\n")
    assert plugins_state.enabled_plugins_ordered()[root / "plugins"] == names
    assert cache.read_bytes() == before


def test_a_currency_check_that_raises_leaves_later_reads_read_only(root):
    _write(root, "plugins:\n  enabled: [alpha]\n")
    cache = root / "cache" / "plugin-selection.json"
    with pytest.raises(RuntimeError), plugins_state.remembering_selections():
        plugins_state.enabled_selection()
        raise RuntimeError("the check failed")
    assert cache.exists()
    _assert_read_only(root, cache, ["beta"])


def test_a_nested_permission_ends_with_the_outer_block(root):
    """An inner block's exit keeps the outer block's permission; the outer exit makes reads read-only again."""
    _write(root, "plugins:\n  enabled: [alpha]\n")
    cache = root / "cache" / "plugin-selection.json"
    with plugins_state.remembering_selections():
        with plugins_state.remembering_selections():
            plugins_state.enabled_selection()
        before = cache.read_bytes()
        _write(root, "plugins:\n  enabled: [beta]\n")
        plugins_state.enabled_selection()
        assert cache.read_bytes() != before
    _assert_read_only(root, cache, ["gamma"])
