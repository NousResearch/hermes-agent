"""Windows ctime divergence: a file written earlier in the session must still be versionable.

``_file_version`` used to require the handle-based ``fstat`` and the path-based ``stat`` to agree
on ``st_ctime_ns``. On Windows those two report different things for the same file — ``fstat``
gives the NTFS *change* time, ``stat`` gives the *creation* time — so for any file modified after
it was created the check could never pass and the function returned ``None``. The write guard reads
a ``None`` version as "only a partial view was read", which refused every overwrite of an existing
file no matter how completely it had been read.

These tests pin the behaviour on the host filesystem rather than mocking the split, so they fail on
a real Windows checkout before the fix and pass after it. On POSIX the two views agree, so the
assertions hold there too — the defect simply cannot be observed.
"""

import os
import time

import pytest

from tools.builtin.files import tracking as file_tracking


def _write_then_modify(tmp_path):
    """A file that has been written twice, so ctime and creation time differ."""
    target = tmp_path / "modified.txt"
    target.write_text("first\n", encoding="utf-8")
    # The split only exists once the file has been changed after creation.
    time.sleep(0.02)
    target.write_text("first\nsecond\n", encoding="utf-8")
    return target


def test_version_is_not_none_for_a_file_modified_after_creation(tmp_path):
    target = _write_then_modify(tmp_path)
    version = file_tracking._file_version(str(target))
    assert version is not None, (
        "a file written earlier in the session must still be versionable; "
        "None makes the write guard treat a full read as a partial one"
    )
    assert len(version) == 6  # (dev, ino, size, mtime_ns, ctime_ns, sha256)


def test_version_matches_file_metadata_fields(tmp_path):
    """``_file_version`` must stay comparable with ``_file_metadata`` field by field."""
    target = _write_then_modify(tmp_path)
    version = file_tracking._file_version(str(target))
    metadata = file_tracking._file_metadata(str(target))
    assert version is not None and metadata is not None
    assert version[:-1] == metadata


def test_ctime_half_comes_from_the_path_based_stat(tmp_path):
    """The ctime in the tuple is ``stat``'s, not ``fstat``'s — they disagree on Windows."""
    target = _write_then_modify(tmp_path)
    version = file_tracking._file_version(str(target))
    assert version is not None
    assert version[4] == os.stat(str(target)).st_ctime_ns


def test_digest_still_detects_a_rewrite_that_restores_mtime(tmp_path):
    """Dropping the ctime equality must not weaken change detection: the digest covers content."""
    target = tmp_path / "same-size.txt"
    target.write_text("AAAA\n", encoding="utf-8")
    before = file_tracking._file_version(str(target))
    assert before is not None

    st_before = target.stat()
    target.write_text("BBBB\n", encoding="utf-8")
    os.utime(str(target), ns=(st_before.st_atime_ns, st_before.st_mtime_ns))
    after = file_tracking._file_version(str(target))

    assert after is not None
    assert after[:4] == before[:4], "same size and mtime, so the metadata half is unchanged"
    assert after[5] != before[5], "the sha256 half must still see the new bytes"


def test_version_is_stable_across_repeated_reads(tmp_path):
    """Reading the same untouched file twice yields the identical version tuple."""
    target = _write_then_modify(tmp_path)
    first = file_tracking._file_version(str(target))
    second = file_tracking._file_version(str(target))
    assert first is not None and first == second


def test_missing_file_has_no_version(tmp_path):
    assert file_tracking._file_version(str(tmp_path / "absent.txt")) is None
