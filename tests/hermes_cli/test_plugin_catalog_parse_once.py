"""Every install of a default-plugins pass reads the whole in-tree catalog: an unchanged entry file is parsed once
per process, and an edited one is read again."""

from __future__ import annotations

import pytest

import hermes_cli.plugin_catalog as catalog


@pytest.fixture(autouse=True)
def _racy_clock(monkeypatch):
    """Pin the timestamp clock racy, so a cache key keeps its content digest however slow the runner is."""
    import utils.files

    monkeypatch.setattr(utils.files, "mtime_is_racy", lambda _ns: True)


def test_a_second_catalog_read_parses_only_the_edited_entry(tmp_path, monkeypatch):
    for name in ("alpha", "beta", "gamma"):
        (tmp_path / f"{name}.yaml").write_text(
            f"name: {name}\nrepo: https://example.invalid/{name}\nsha: {'a' * 40}\ndescription: one\n",
            encoding="utf-8")
    parsed: list[str] = []
    real = catalog.yaml.safe_load
    monkeypatch.setattr(catalog.yaml, "safe_load", lambda text: parsed.append(text) or real(text))

    first = catalog.load_catalog(tmp_path)
    assert [e.name for e in first] == ["alpha", "beta", "gamma"] and len(parsed) == 3
    first[0].description = "mutated by a caller"

    (tmp_path / "beta.yaml").write_text(
        f"name: beta\nrepo: https://example.invalid/beta\nsha: {'a' * 40}\ndescription: two, edited\n",
        encoding="utf-8")
    parsed.clear()
    second = catalog.load_catalog(tmp_path)

    assert len(parsed) == 1
    assert {e.name: e.description for e in second} == {"alpha": "one", "beta": "two, edited", "gamma": "one"}


def test_the_cached_live_removals_are_parsed_once_per_file_version(tmp_path, monkeypatch):
    """A plugin load asks for the kill list once per installed plugin; each ask parsed the whole live catalog."""
    import json

    cache = tmp_path / "plugin-catalog.json"
    monkeypatch.setattr(catalog, "_live_cache_path", lambda: cache)
    monkeypatch.setattr(catalog, "load_removed_list", list)
    parses: list[str] = []
    real = catalog.json.loads
    monkeypatch.setattr(catalog.json, "loads", lambda text: parses.append(text) or real(text))

    def names():
        return [entry.name for entry in catalog.cached_removed_entries()]

    assert names() == []  # no live copy yet
    cache.write_text(json.dumps({"entries": [], "removed": [{"name": "evil"}]}), encoding="utf-8")
    assert [names(), names()] == [["evil"], ["evil"]] and len(parses) == 1

    # A recall that arrives later blocks at the next ask, whatever was remembered.
    cache.write_text(json.dumps({"entries": [], "removed": [{"name": "evil"}, {"name": "worse"}]}), encoding="utf-8")
    assert names() == ["evil", "worse"]

    # A read that fails is not remembered as "nothing was recalled".
    cache.write_text(json.dumps({"entries": [], "removed": [{"name": "third"}]}), encoding="utf-8")
    with monkeypatch.context() as broken:
        broken.setattr(catalog, "_stale_live_cache", lambda _path: None)
        assert names() == []
    assert names() == ["third"]
    cache.unlink()
    assert names() == []


def test_threads_reading_the_catalog_at_once_parse_each_entry_once(tmp_path, monkeypatch):
    """Gateway start reads the catalog on several threads at once (the launch recovery and one per served
    profile): a reader that reaches a file another thread is still parsing waits for it, never parses it again."""
    import sys
    import threading

    from tests.waiting import wait_until

    for name in ("alpha", "beta", "gamma"):
        (tmp_path / f"{name}.yaml").write_text(
            f"name: {name}\nrepo: https://example.invalid/{name}\nsha: {'a' * 40}\ndescription: one\n",
            encoding="utf-8")
    parsed: list[str] = []
    first_parse = threading.Event()
    real = catalog.yaml.safe_load
    readers: list[threading.Thread] = []

    def reached_a_catalog_file(thread: threading.Thread) -> bool:
        frame = sys._current_frames().get(thread.ident)
        return frame is not None and frame.f_code.co_name in ("_read_yaml", "held_parse")

    def held_parse(text):
        parsed.append(text)
        if threading.current_thread() is readers[0] and not first_parse.is_set():
            first_parse.set()  # the first file stays mid-parse until every other reader has got to it
            wait_until(lambda: all(reached_a_catalog_file(t) for t in readers[1:]), what="the other readers")
        return real(text)

    monkeypatch.setattr(catalog.yaml, "safe_load", held_parse)
    results: list[list] = []
    readers += [threading.Thread(target=lambda: results.append(catalog.load_catalog(tmp_path))) for _ in range(3)]
    readers[0].start()
    assert first_parse.wait(timeout=10)
    for thread in readers[1:]:
        thread.start()
    for thread in readers:
        thread.join(timeout=30)

    assert len(parsed) == 3
    assert [[e.name for e in entries] for entries in results] == [["alpha", "beta", "gamma"]] * 3


def test_a_same_size_edit_inside_one_timestamp_tick_is_read_again(tmp_path, monkeypatch):
    """Same-size in-place rewrite in one coarse timestamp tick: only the bytes tell the versions apart."""
    from pathlib import Path

    entry = tmp_path / "alpha.yaml"
    entry.write_text(f"name: alpha\nrepo: https://example.invalid/alpha\nsha: {'a' * 40}\ndescription: one\n",
                     encoding="utf-8")
    frozen = entry.stat()
    real_stat = Path.stat
    monkeypatch.setattr(Path, "stat", lambda self, **kw: frozen if self == entry else real_stat(self, **kw))
    assert [e.description for e in catalog.load_catalog(tmp_path)] == ["one"]
    entry.write_text(f"name: alpha\nrepo: https://example.invalid/alpha\nsha: {'a' * 40}\ndescription: two\n",
                     encoding="utf-8")

    assert [e.description for e in catalog.load_catalog(tmp_path)] == ["two"]


def _shipped_catalog(tmp_path, monkeypatch, names=("alpha", "beta", "gamma")):
    """A catalog dir standing in for the shipped one, and a parse counter."""
    root = tmp_path / "plugin-catalog"
    root.mkdir()
    for name in names:
        (root / f"{name}.yaml").write_text(
            f"name: {name}\nrepo: https://example.invalid/{name}\nsha: {'a' * 40}\ndescription: one\n",
            encoding="utf-8")
    monkeypatch.setattr(catalog, "get_catalog_dir", lambda: root)
    parsed: list[str] = []
    real = catalog.yaml.safe_load
    monkeypatch.setattr(catalog.yaml, "safe_load", lambda text: parsed.append(text) or real(text))
    return root, parsed


def _next_process(monkeypatch):
    """What a new process starts with: no parse in memory, nothing read from the store yet."""
    import sys

    monkeypatch.setattr(catalog, "_YAML_CACHE", {})
    store = sys.modules.get("hermes_cli.plugin_catalog_store")
    if store is not None:
        monkeypatch.setattr(store, "_known", {})


def test_the_next_process_reads_an_unchanged_shipped_catalog_without_parsing_it(tmp_path, monkeypatch):
    """Every gateway start waits on a read of the whole shipped catalog (thousands of files): only the first
    process after the checkout changed may parse it."""
    _root, parsed = _shipped_catalog(tmp_path, monkeypatch)
    _next_process(monkeypatch)
    assert [e.name for e in catalog.load_catalog()] == ["alpha", "beta", "gamma"] and len(parsed) == 3

    _next_process(monkeypatch)
    parsed.clear()
    entries = catalog.load_catalog()

    assert parsed == []
    assert [(e.name, e.description) for e in entries] == [("alpha", "one"), ("beta", "one"), ("gamma", "one")]


def test_the_next_process_parses_only_the_entries_edited_since(tmp_path, monkeypatch):
    root, parsed = _shipped_catalog(tmp_path, monkeypatch)
    _next_process(monkeypatch)
    catalog.load_catalog()
    (root / "beta.yaml").write_text(
        f"name: beta\nrepo: https://example.invalid/beta\nsha: {'b' * 40}\ndescription: two, edited\n", encoding="utf-8")
    (root / "gamma.yaml").unlink()
    (root / "delta.yaml").write_text(
        f"name: delta\nrepo: https://example.invalid/delta\nsha: {'a' * 40}\ndescription: new\n", encoding="utf-8")

    _next_process(monkeypatch)
    parsed.clear()
    entries = catalog.load_catalog()

    assert len(parsed) == 2
    assert {e.name: (e.sha[0], e.description) for e in entries} == {
        "alpha": ("a", "one"), "beta": ("b", "two, edited"), "delta": ("a", "new")}


def test_an_unreadable_store_or_an_entry_json_cannot_hold_reads_like_a_fresh_parse(tmp_path, monkeypatch):
    """A YAML date has no JSON form: that entry is parsed in every process, the rest still come from the store.
    A corrupt store is ignored."""
    root, parsed = _shipped_catalog(tmp_path, monkeypatch, names=("alpha", "beta"))
    (root / "gamma.yaml").write_text(
        f"name: gamma\nrepo: https://example.invalid/gamma\nsha: {'a' * 40}\ndescription: dated\n"
        "known_issues:\n  - fixed\nadded: 2026-01-02\n", encoding="utf-8")
    _next_process(monkeypatch)
    first = [e.to_dict() for e in catalog.load_catalog()]

    _next_process(monkeypatch)
    parsed.clear()
    assert [e.to_dict() for e in catalog.load_catalog()] == first and len(parsed) == 1

    from hermes_cli import plugin_catalog_store
    plugin_catalog_store.store_path().write_text("{not json", encoding="utf-8")
    _next_process(monkeypatch)
    parsed.clear()
    assert [e.to_dict() for e in catalog.load_catalog()] == first and len(parsed) == 3


def test_a_catalog_dir_the_caller_names_is_not_stored(tmp_path, monkeypatch):
    """Only the shipped catalog is kept for the next process; a dir a caller passes (a test, a validator) is not."""
    root, parsed = _shipped_catalog(tmp_path, monkeypatch)
    _next_process(monkeypatch)
    catalog.load_catalog(root)
    _next_process(monkeypatch)
    parsed.clear()
    catalog.load_catalog(root)
    assert len(parsed) == 3


def test_a_named_profiles_process_reads_the_catalog_another_profile_parsed(tmp_path, monkeypatch):
    """The store holds the checkout's own files, so each profile's first start does not parse them again."""
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

    _root, parsed = _shipped_catalog(tmp_path, monkeypatch)
    _next_process(monkeypatch)
    catalog.load_catalog()
    profile = get_hermes_home() / "profiles" / "work"
    profile.mkdir(parents=True)
    _next_process(monkeypatch)
    parsed.clear()

    token = set_hermes_home_override(profile)
    try:
        entries = catalog.load_catalog()
    finally:
        reset_hermes_home_override(token)

    assert parsed == [] and [e.name for e in entries] == ["alpha", "beta", "gamma"]
