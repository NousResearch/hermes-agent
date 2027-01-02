"""Tests for stat-keyed in-memory caching of web_result_cache's extract index."""

import json
import time

from tools import web_result_cache as wrc


def test_extract_index_memo_avoids_reparse_and_reloads_on_external_write(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert wrc.extract_cache_put("https://example.com/a", "hello a", title="A")

    # Warm the stat-keyed memo and count json.loads calls on subsequent reads.
    assert wrc.extract_cache_get("https://example.com/a") is not None
    loads_calls = 0
    orig_loads = json.loads

    def counted_loads(*args, **kwargs):
        nonlocal loads_calls
        loads_calls += 1
        return orig_loads(*args, **kwargs)

    monkeypatch.setattr(wrc.json, "loads", counted_loads)
    for _ in range(5):
        assert wrc.extract_cache_get("https://example.com/a") is not None
        assert wrc.extract_cache_get("https://example.com/missing") is None
    assert loads_calls == 0

    # Simulate another process replacing extract-index.json atomically.
    d = wrc._cache_dir()
    assert d is not None
    index_path = d / wrc._INDEX_FILENAME
    body_path = d / "external-b.cache.md"
    body_path.write_text("hello b", encoding="utf-8")
    current = orig_loads(index_path.read_text(encoding="utf-8"))
    current[wrc._url_digest("https://example.com/b", None, "")] = {
        "url": "https://example.com/b",
        "title": "B",
        "file": str(body_path),
        "fetched_at": time.time(),
        "content_sha256": wrc._content_sha("hello b"),
    }
    tmp_file = d / "extract-index.tmp"
    tmp_file.write_text(json.dumps(current), encoding="utf-8")
    tmp_file.replace(index_path)

    hit = wrc.extract_cache_get("https://example.com/b")
    assert hit is not None
    assert hit["content"] == "hello b"
    assert loads_calls == 1
