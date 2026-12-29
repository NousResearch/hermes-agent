"""Live Windows proof: an attachment whose retained path passes MAX_PATH is admitted, read and released (#165574).

Runs ONLY on a real Windows host whose ``LongPathsEnabled`` is 0 (the Windows default). The
on-demand ``wine2e/**`` lane (``.github/workflows/windows-venv-e2e.yml``) turns it off in an earlier
step and selects this file with ``-m "platforms and integration"``; the ordinary OS lane's runner
has long paths on and could not make the claim.

A Desktop upload is staged in the profile image cache and submitted through the real
``SessionAuthority.submit`` (``admit_attachments`` -> ``capture_native_media``). The turn body
calls the real ``restore_attachments`` that ``execute_admission`` calls, and settlement runs the
real release. The retained path is ``<home>/cache/documents/native-inputs/<sha256>/<name>``, so
the 64-hex digest directory pushes an ordinary file name past 260 characters while every
directory stays short enough to create. Checks reach the file through ``\\\\?\\`` spellings the
test builds itself, because a plain ``Path.exists`` answers False beyond MAX_PATH.
"""
import ntpath
import os
from pathlib import Path

import pytest

from tests.gateway.test_native_media_budget import _authority, _staged, _submit

pytestmark = [
    pytest.mark.platforms("windows"),  # MAX_PATH exists only on Windows
    pytest.mark.integration,  # needs LongPathsEnabled = 0; the wine2e lane selects it
]

MAX_PATH = 260
VERBATIM = "\\\\?\\"


def _long_paths_enabled():
    import ctypes
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.RtlAreLongPathsEnabled.restype = ctypes.c_ubyte
    return bool(ntdll.RtlAreLongPathsEnabled())


def _verbatim(path):
    return Path(VERBATIM + ntpath.abspath(os.fspath(path)))


@pytest.mark.asyncio
async def test_attachment_beyond_max_path_is_admitted_restored_and_released(tmp_path, monkeypatch):
    assert not _long_paths_enabled(), "LongPathsEnabled must be 0 in this process (see the lane step)"
    from gateway import session_finite
    from agent.image_replay import _retained_data_url
    from agent.image_routing import build_native_content_parts
    from gateway.session_contract import SessionRef
    from gateway.session_ingress_media import admission_media_references, restore_attachments
    from gateway.session_runtime_workers import join_authority_work
    from gateway.platforms.base import get_image_cache_dir

    db, authority = _authority(tmp_path, monkeypatch)
    with db:
        digest_dir = len(str(tmp_path)) + len("\\cache\\documents\\native-inputs\\") + 64
        # Plain directory creation stops at MAX_PATH - 12 (248): the digest directory must stay under it.
        assert digest_dir < 240, "the digest directory itself must stay creatable"
        # The shape the issue reported: <source>_<timestamp>_<session>_<original name>.
        name = "dashboard_20261207_162244_" + "s" * max(16, MAX_PATH + 20 - digest_dir - 31) + ".png"
        assert len(str(get_image_cache_dir() / name)) < MAX_PATH - 10, "staging must stay ordinary"
        upload = _staged(tmp_path, name, 2048)

        receipt = await _submit(authority, "long", [upload])  # main: WinError 3 on os.replace
        row = db.admissions.get(admission_id=receipt.admission_id)
        retained = admission_media_references(row.payload)[0]["path"]
        assert len(retained) > MAX_PATH and Path(retained).name == name
        assert _verbatim(retained).stat().st_size == 2048
        assert not retained.startswith(VERBATIM), "references keep the plain spelling"

        restored, seen = [], {}

        async def execute(authority, ref, row):
            restored.extend(restore_attachments(row["payload"])["media_urls"])  # main: storage_unavailable
            # The turn's readers: the native image part sent to the model, and history replay.
            seen["parts"], seen["skipped"] = build_native_content_parts("hi", restored)
            seen["replay"] = _retained_data_url(restored[0], {})
            return "done"

        monkeypatch.setattr(session_finite, "execute_finite_admission", execute)
        await authority._drain(SessionRef("owned", "s"))
        assert restored == [retained]
        assert seen["skipped"] == [] and [p["type"] for p in seen["parts"]] == ["text", "image_url"]
        assert seen["replay"] == seen["parts"][1]["image_url"]["url"]
        settled = db.admissions.get(admission_id=receipt.admission_id)
        assert (settled.status, settled.outcome) == ("terminal", "completed")
        await join_authority_work(authority, timeout=5)
        assert not _verbatim(retained).exists(), "settlement must release the retained bytes"
