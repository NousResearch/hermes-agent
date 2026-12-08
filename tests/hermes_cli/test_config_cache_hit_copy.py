"""A cached ``load_config()`` / ``read_raw_config()`` hit hands out a copy the caller owns.

Mutable cache hits copy the cached tree with ``config_backend.copy_config_tree`` instead of ``copy.deepcopy``.
These tests pin the contract that copy must keep: no write through a returned dict, list or alias
reaches the cache or another caller, and values that are not plain dicts/lists/scalars (a YAML
timestamp, the fail-open ``FailedConfigRead``) keep their type and attributes.
"""

from __future__ import annotations

import datetime

import pytest


@pytest.fixture()
def config_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "agent:\n"
        "  max_turns: 40\n"
        "base: &base\n"
        "  headers: {x-a: '1'}\n"
        "  tags: [one, two]\n"
        "aliased: *base\n"
        "since: 2026-01-02\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import config as cfgmod

    cfgmod._LOAD_CONFIG_CACHE.clear()
    cfgmod._RAW_CONFIG_CACHE.clear()
    yield home
    cfgmod._LOAD_CONFIG_CACHE.clear()
    cfgmod._RAW_CONFIG_CACHE.clear()


@pytest.mark.parametrize("reader_name", ["load_config", "read_raw_config"])
def test_mutating_a_cache_hit_never_reaches_the_next_reader(config_home, reader_name):
    from hermes_cli import config as cfgmod

    reader = getattr(cfgmod, reader_name)
    readonly = getattr(cfgmod, f"{reader_name}_readonly")
    reader()  # prime: the next call is a cache hit

    hit = reader()
    hit["base"]["headers"]["x-a"] = "changed"
    hit["base"]["tags"].append("three")
    hit["aliased"]["tags"].clear()
    hit["agent"] = "gone"

    for fresh in (reader(), readonly()):
        assert fresh["base"]["headers"] == {"x-a": "1"}
        assert fresh["base"]["tags"] == ["one", "two"]
        assert fresh["aliased"]["tags"] == ["one", "two"]
        assert fresh["agent"]["max_turns"] == 40


def test_a_cache_hit_copy_keeps_non_container_leaf_types(config_home):
    from hermes_cli.config import load_config

    load_config()
    hit = load_config()
    assert hit["since"] == datetime.date(2026, 1, 2)
    assert hit == load_config()


def test_a_cached_fallback_keeps_its_read_error_through_the_copy(config_home):
    from hermes_cli import config as cfgmod
    from hermes_cli.config_read_errors import FailedConfigRead

    cfgmod.load_config()  # a good load: the last-known-good the broken file falls back to
    (config_home / "config.yaml").write_text("agent: [unclosed\n", encoding="utf-8")

    first = cfgmod.load_config()
    cached = cfgmod.load_config()  # served from the cache entry the fallback stored
    for result in (first, cached):
        assert isinstance(result, FailedConfigRead)
        assert result.read_error is not None
        assert result["agent"]["max_turns"] == 40
