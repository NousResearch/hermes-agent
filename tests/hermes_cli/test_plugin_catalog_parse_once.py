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


def _write_entries(root, count: int) -> int:
    """*count* entries shaped like the shipped ones; returns their total size on disk."""
    tools = "".join(f"    - example_tool_{i}\n" for i in range(24))
    for n in range(count):
        (root / f"plugin-{n:04d}.yaml").write_text(
            f"name: plugin-{n:04d}\ntitle: Plugin {n}\nrepo: https://github.com/example/plugin-{n:04d}\n"
            f"sha: {'a' * 40}\ndescription: Does one thing for entry {n}, with a sentence of prose.\n"
            "maintainer: example\ntier: community\ncategory: automation\nrequires_hermes: \">=0.23.1\"\n"
            f"docs_url: https://github.com/example/plugin-{n:04d}/blob/{'a' * 40}/README.md\n"
            "platforms:\n  - linux\n  - macos\nknown_issues:\n  - One caveat a user should read first.\n"
            "  - Another caveat, about the optional parts this plugin needs.\n"
            f"capabilities:\n  provides_tools:\n{tools}  provides_hooks: []\n  requires_env: []\n",
            encoding="utf-8")
    return sum(path.stat().st_size for path in root.glob("*.yaml"))


def test_the_process_lifetime_parse_cache_costs_under_twice_the_files_it_holds(tmp_path):
    """A gateway keeps the parse cache for its whole life after one boot-time read of the in-tree catalog
    (thousands of files): it must not hold several times the catalog's size as parsed objects."""
    import gc
    import tracemalloc

    on_disk = _write_entries(tmp_path, 200)
    tracemalloc.start()
    try:
        assert len(catalog.load_catalog(tmp_path)) == 200
        gc.collect()
        with_cache = tracemalloc.get_traced_memory()[0]
        catalog._YAML_CACHE.clear()
        gc.collect()
        held = with_cache - tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()

    assert held < 2 * on_disk, f"cache holds {held} bytes for {on_disk} bytes of catalog"


def test_an_entry_with_a_yaml_timestamp_reads_the_same_every_time(tmp_path):
    """YAML timestamps parse to dates, which the compact cache form cannot hold; such an entry still reads,
    and each caller still gets its own copy."""
    (tmp_path / "alpha.yaml").write_text(
        f"name: alpha\nrepo: https://example.invalid/alpha\nsha: {'a' * 40}\ndescription: one\n"
        "known_issues:\n  - fixed on 2026-01-02\nadded: 2026-01-02\n", encoding="utf-8")

    first = catalog._read_yaml(tmp_path / "alpha.yaml")
    first["description"] = "mutated by a caller"
    second = catalog._read_yaml(tmp_path / "alpha.yaml")

    assert str(second["added"]) == "2026-01-02" and second["description"] == "one"
    assert [e.name for e in catalog.load_catalog(tmp_path)] == ["alpha"]
