"""A timestamp ahead of the clock is not a write: it must not keep a scratch entry forever."""

import os
import time

import pytest

import hermes_constants_scratch as scratch

_HOUR = 3600
_YEARS_AHEAD = 5 * 365 * 24 * _HOUR


def _idle_entry(root, name):
    """An entry with one nested file, everything last written 48 hours ago."""
    probe = root / name / "probe"
    probe.mkdir(parents=True)
    payload = probe / "payload.bin"
    payload.write_bytes(b"x" * 64)
    old = time.time() - 48 * _HOUR
    for path in (payload, probe, root / name):
        os.utime(path, (old, old))
    return root / name


def _add_file(entry, name, mtime):
    """Drop *name* into ``entry/probe`` dated *mtime*, leaving the directories 48 hours old."""
    probe = entry / "probe"
    old = probe.stat().st_mtime
    target = probe / name
    target.write_text("generated: fixture\n", encoding="utf-8")
    os.utime(target, (mtime, mtime))
    for path in (probe, entry):
        os.utime(path, (old, old))


@pytest.mark.parametrize("future_dated", ["nested-file", "entry-itself"])
def test_idle_entry_with_a_timestamp_years_ahead_is_pruned(tmp_path, monkeypatch, future_dated):
    root = tmp_path / "scratch"
    entry = _idle_entry(root, "pinned")
    ahead = time.time() + _YEARS_AHEAD
    if future_dated == "nested-file":
        _add_file(entry, "future.yaml", ahead)
    else:
        os.utime(entry, (ahead, ahead))
    # Process inspection is unrelated to determining whether the files are idle.
    monkeypatch.setattr(scratch, "reap_processes_rooted_in", lambda *_: 0)

    assert scratch.prune_idle_entries(root, 24, frozenset()) == 1
    assert not entry.exists()


def test_entry_written_now_or_within_clock_skew_is_kept(tmp_path, monkeypatch):
    root = tmp_path / "scratch"
    fresh = _idle_entry(root, "fresh")
    _add_file(fresh, "result.txt", time.time())
    # Ten minutes ahead is another host's clock on a shared mount, not a fixture date.
    skew = _idle_entry(root, "skew")
    _add_file(skew, "result.txt", time.time() + 600)
    # Fourteen hours ahead is work written before a wrong-timezone clock was corrected.
    wrong_zone = _idle_entry(root, "wrong-zone")
    _add_file(wrong_zone, "result.txt", time.time() + 14 * _HOUR)
    monkeypatch.setattr(scratch, "reap_processes_rooted_in", lambda *_: 0)

    assert scratch.prune_idle_entries(root, 24, frozenset()) == 0
    assert (fresh / "probe" / "result.txt").exists()
    assert (skew / "probe" / "result.txt").exists()
    assert (wrong_zone / "probe" / "result.txt").exists()
