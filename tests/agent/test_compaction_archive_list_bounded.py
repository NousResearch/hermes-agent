"""#160205: one compaction must not dump an unbounded archive list into its summary."""

import re

import pytest

from tools.results import (
    ARCHIVE_LIST_HEADING,
    ARCHIVE_LIST_MAX_CHARS,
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
    refs = _refs(180)
    block = archive_list_for_summary(refs, [])

    listed = [
        line for line in block.splitlines()
        if line.startswith("- ") and "cache/pruned/" in line and "manifest-" not in line
    ]
    assert 0 < len(listed) < len(refs) and len(block) <= ARCHIVE_LIST_MAX_CHARS
    assert f"{len(refs) - len(listed)} older archived output(s) not listed" in block

    match = _MANIFEST_RE.search(block)
    assert match, "a capped list must point at its full-index manifest"
    manifest = home / match.group(0)
    assert manifest.is_file()
    assert manifest.read_text(encoding="utf-8").splitlines() == [(home / ref).as_posix() for ref in sorted(refs)]
    assert _expand_archive_manifests(home, {match.group(0)}) >= refs


@pytest.mark.parametrize("failure", ["oversized", "write"])
def test_manifest_failure_keeps_the_bounded_fallback(home, monkeypatch, failure):
    def fail_write(path, data):
        raise OSError("read-only directory")

    refs = _refs(180)
    if failure == "oversized":
        monkeypatch.setattr("tools.results._ARCHIVE_MANIFEST_MAX_BYTES", 64)
    else:
        monkeypatch.setattr("tools.results.atomic_write_bytes", fail_write)
    block = archive_list_for_summary(refs, [])
    assert "manifest-" not in block
    assert len(block) <= ARCHIVE_LIST_MAX_CHARS and max(refs) in block and min(refs) not in block


def test_strip_archive_list_removes_the_capped_block(home):
    block = archive_list_for_summary(_refs(180), [])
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

    refs = _refs(180)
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

    refs = _refs(180)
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
        for sid, text in (("source", preview + "\n".join(sorted(refs))),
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


@pytest.mark.parametrize("action", ["sweep", "retire", "incomplete", "missing", "retry", "both"])
def test_summary_referencing_an_earlier_index_keeps_its_originals(home, action, monkeypatch):
    """A later tool result can quote a previous summary's full-index path."""
    import os
    import time

    from persistence_assembly import open_persistence, profile_scope
    from session_retention import collect_retired_media
    from tests.fixtures.storage_seed import seed_messages, seed_session
    from tools.results import cleanup_spillover_cache, pruned_archive_refs

    earlier = _refs(180, "old")
    later = _refs(180, "new")
    for ref in earlier | later:
        path = home / ref
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(ref, encoding="utf-8")
    first = archive_list_for_summary(earlier, [])
    index = _MANIFEST_RE.search(first).group(0)
    rows = [{"role": "tool", "content": f"See {index}"}]
    second = archive_list_for_summary(later | pruned_archive_refs(rows), [])
    assert index not in second  # only reachable through the second index
    orphan = home / "cache/pruned/orphan.txt"
    orphan.write_text("unused", encoding="utf-8")
    old = time.time() - 7200
    for path in orphan.parent.iterdir():
        os.utime(path, (old, old))

    with open_persistence(profile_scope(home=home), eager=True) as db:
        seed_session(db, "branch", "cli")
        if action == "both":
            # The inner index has its own retirement candidate as well.
            seed_messages(db, "branch", {"role": "user", "content": first})
        seed_messages(db, "branch", {"role": "user", "content": second})
        if action in {"incomplete", "missing"}:
            inner = home / index
            data = inner.read_bytes()
            if action == "missing":
                inner.unlink()
            else:
                inner.write_bytes(data[:-1])
            assert cleanup_spillover_cache(max_age_hours=1) == 0
            inner.write_bytes(data)
        if action != "retire":
            assert cleanup_spillover_cache(max_age_hours=1) == 1
            assert not orphan.exists()
            assert all((home / ref).is_file() for ref in earlier | later)
        outer = home / _MANIFEST_RE.search(second).group(0)
        unlink = type(outer).unlink

        def fail_parent(path, *args, **kwargs):
            if path == outer:
                raise OSError("busy index")
            return unlink(path, *args, **kwargs)

        with monkeypatch.context() as mp:
            if action == "retry":
                mp.setattr(type(outer), "unlink", fail_parent)
            db.sessions.delete("branch", media_root=str(home / "media"))
            collect_retired_media(db, home)
        if action == "retry":
            assert outer.exists() and not (home / index).exists()
            collect_retired_media(db, home)
        assert not [path for path in orphan.parent.iterdir() if path != orphan]
        assert not list(db.admissions.retired_candidates("spillover"))
