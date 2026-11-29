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
