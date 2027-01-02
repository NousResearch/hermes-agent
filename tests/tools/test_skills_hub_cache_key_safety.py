"""#82184: tap-controlled cache keys must stay inside the Skills Hub index-cache directory."""

from __future__ import annotations

import tools.skills_hub as hub
from tools.skills_hub_github import _tap_cache_key


def test_tap_cache_key_strips_separators_and_avoids_collisions():
    traversal = _tap_cache_key("owner/repo", r"..\..\..\victim")
    assert "/" not in traversal and "\\" not in traversal
    assert _tap_cache_key("a_b", "c") != _tap_cache_key("a", "b_c")


def test_index_cache_path_stays_inside_cache_dir(tmp_path, monkeypatch):
    cache_dir = tmp_path / "index-cache"
    cache_dir.mkdir()
    monkeypatch.setattr(hub, "_index_cache_dir", lambda: cache_dir)
    monkeypatch.setattr(hub, "_hub_dir", lambda: tmp_path)

    key = r"..\..\..\victim"
    hub._write_index_cache(key, {"sentinel": True})

    assert not (tmp_path / "victim.json").exists()
    files = list(cache_dir.glob("*.json"))
    assert len(files) == 1
    assert files[0].resolve().parent == cache_dir.resolve()
    assert hub._read_index_cache(key) == {"sentinel": True}
