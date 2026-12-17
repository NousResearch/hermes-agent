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
    """One launch's read of *home* through the cross-launch cache."""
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
    plugins_state.enabled_selection()
    cache = root / "cache" / "plugin-selection.json"
    assert set(json.loads(cache.read_text(encoding="utf-8"))["homes"]) == {str(root), str(other)}
    assert "canary-provider-setting" not in cache.read_text(encoding="utf-8")
    assert "disabled_by_update" not in cache.read_text(encoding="utf-8")

    shutil.rmtree(other)
    _write(root, "plugins:\n  enabled: [alpha, gamma]\n")
    plugins_state.enabled_selection()
    assert set(json.loads(cache.read_text(encoding="utf-8"))["homes"]) == {str(root)}


def test_one_selection_pass_reads_and_writes_the_cache_once_whatever_the_profile_count(root, monkeypatch):
    """Every launch reads the selection of every profile: a per-home load and rewrite of the shared
    file made a cold or edited cache cost one read and one write of the whole file per profile."""
    for name in ("p1", "p2", "p3", "p4"):
        _write(root / "profiles" / name, f"plugins:\n  enabled: [{name}-plug]\n")
    _write(root, "plugins:\n  enabled: [root-plug]\n")
    loads, stores = [], []
    real_load, real_store = plugins_state._load_selection_cache, plugins_state._store_selection_cache
    monkeypatch.setattr(plugins_state, "_load_selection_cache", lambda: loads.append(1) or real_load())
    monkeypatch.setattr(plugins_state, "_store_selection_cache", lambda homes: stores.append(1) or real_store(homes))

    plugins_state.enabled_selection()  # cold: every home misses
    assert (len(loads), len(stores)) == (1, 1)
    plugins_state.enabled_selection()  # warm: nothing changed, nothing to write
    assert (len(loads), len(stores)) == (2, 1)
