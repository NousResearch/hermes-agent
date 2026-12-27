"""#160205: one compaction must not dump an unbounded archive list into its summary."""

import re

import pytest

from tools.results import (
    ARCHIVE_LIST_HEADING,
    ARCHIVE_LIST_MAX_ENTRIES,
    _expand_archive_manifests,
    archive_list_for_summary,
    strip_archive_list,
)

_MANIFEST_RE = re.compile(r"cache/pruned/manifest-[0-9a-f]{16}\.txt")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    return tmp_path


def _refs(count: int, tag: str = "r0") -> set[str]:
    return {f"cache/pruned/sess_{tag}_{i:04d}.txt" for i in range(count)}


def test_archive_list_is_capped_and_manifest_keeps_every_ref(home):
    refs = _refs(ARCHIVE_LIST_MAX_ENTRIES + 20)
    block = archive_list_for_summary(refs, [])

    listed = [
        line for line in block.splitlines()
        if line.startswith("- ") and "cache/pruned/" in line and "manifest-" not in line
    ]
    assert len(listed) == ARCHIVE_LIST_MAX_ENTRIES
    assert "20 earlier archive(s)" in block

    match = _MANIFEST_RE.search(block)
    assert match, "a capped list must point at its full-index manifest"
    manifest = home / match.group(0)
    assert manifest.is_file()
    assert set(manifest.read_text(encoding="utf-8").splitlines()) == refs
    assert _expand_archive_manifests(home, {match.group(0)}) >= refs


def test_oversized_manifest_falls_back_to_all_paths(home, monkeypatch):
    refs = _refs(ARCHIVE_LIST_MAX_ENTRIES + 1)
    monkeypatch.setattr("tools.results._ARCHIVE_MANIFEST_MAX_BYTES", 64)
    block = archive_list_for_summary(refs, [])
    assert "manifest-" not in block
    assert all(ref in block for ref in refs)


def test_strip_archive_list_removes_the_capped_block(home):
    block = archive_list_for_summary(_refs(ARCHIVE_LIST_MAX_ENTRIES + 20), [])
    body = "## Goal\nship the feature"
    assert strip_archive_list(body + block + block) == body


def test_short_archive_list_keeps_the_existing_format(home):
    block = archive_list_for_summary(_refs(2), [])
    assert block.startswith("\n\n" + ARCHIVE_LIST_HEADING)
    assert block.count("\n- ") == 2
    assert "manifest-" not in block


def test_manifest_keeps_older_archives_through_cleanup(home, monkeypatch):
    import builtins
    from pathlib import Path
    import os
    import time

    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tools.results import cleanup_spillover_cache

    refs = _refs(ARCHIVE_LIST_MAX_ENTRIES + 20)
    for ref in refs:
        path = home / ref
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("archived", encoding="utf-8")
    block = archive_list_for_summary(refs, [])
    match = _MANIFEST_RE.search(block)
    assert match

    db = open_persistence(profile_scope(home=home), eager=True)
    try:
        seed_session(db, "s1", "cli")
        seed_messages(db, "s1", {"role": "user", "content": block})
    finally:
        db.close()
    old = time.time() - 3600
    for path in [home / ref for ref in refs] + [home / match.group(0)]:
        os.utime(path, (old, old))
    assert cleanup_spillover_cache(max_age_hours=1) == 0
    assert all((home / ref).is_file() for ref in refs)

    # Run a sweep at the publication boundary, without relying on thread scheduling.
    manifest = home / match.group(0)
    real_open, real_replace = builtins.open, os.replace
    removed = []

    def opening(path, mode="r", *args, **kwargs):
        stream = real_open(path, mode, *args, **kwargs)
        if mode == "wb" and path == manifest:
            removed.append(cleanup_spillover_cache(max_age_hours=1))
        return stream

    def replacing(src, dst, **kwargs):
        if Path(dst) == manifest:
            removed.append(cleanup_spillover_cache(max_age_hours=1))
        return real_replace(src, dst, **kwargs)

    monkeypatch.setattr(builtins, "open", opening)
    monkeypatch.setattr(os, "replace", replacing)
    assert archive_list_for_summary(refs, []) == block
    assert removed == [0]
    assert sum((home / ref).is_file() for ref in refs) == len(refs)

    # A fallback in-place rewrite may expose a short but valid UTF-8 prefix.
    manifest.write_bytes(manifest.read_bytes().splitlines(keepends=True)[0])
    assert cleanup_spillover_cache(max_age_hours=1) == 0


@pytest.mark.parametrize("retry", [False, True])
def test_last_manifest_owner_releases_only_unshared_originals(home, retry):
    from persistence_assembly import open_persistence, profile_scope
    from session_retention import collect_retired_media
    from tests.fixtures.storage_seed import seed_messages, seed_session

    refs = _refs(ARCHIVE_LIST_MAX_ENTRIES + 20)
    shared = min(refs)
    for ref in refs:
        path = home / ref
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("original", encoding="utf-8")
    block = archive_list_for_summary(refs, [])
    linked = sorted(refs)[1]
    assert shared not in block and linked not in block
    spill = home / "cache/spillover/full.txt"
    spill.parent.mkdir(parents=True, exist_ok=True)
    spill.write_text("full result", encoding="utf-8")
    preview = f"<persisted-output>\n{spill.as_posix()}\n</persisted-output>"
    (home / linked).write_text(preview, encoding="utf-8")
    manifest = home / _MANIFEST_RE.search(block).group(0)
    payload = manifest.read_bytes()
    with open_persistence(profile_scope(home=home), eager=True) as db:
        for sid, text in (("source", preview + archive_list_for_summary(refs, [], cap=False)),
                          ("branch", block), ("other", shared)):
            seed_session(db, sid, "cli")
            seed_messages(db, sid, {"role": "user", "content": text})

        def delete(sid):
            db.sessions.delete(sid, media_root=str(home / "media"))
            collect_retired_media(db, home)

        delete("source")
        assert spill.is_file()
        assert all((home / ref).is_file() for ref in refs)
        if retry:
            manifest.write_bytes(payload[:-1])
        delete("branch")
        if retry:
            assert manifest.is_file() and list(db.admissions.retired_candidates("spillover"))
            assert all((home / ref).is_file() for ref in refs if ref not in block)
            manifest.write_bytes(payload)
            collect_retired_media(db, home)
        assert not manifest.exists()
        assert not spill.exists()
        assert {ref for ref in refs if (home / ref).exists()} == {shared}
        delete("other")
        assert not (home / shared).exists()
        assert not list(db.admissions.retired_candidates("spillover"))
