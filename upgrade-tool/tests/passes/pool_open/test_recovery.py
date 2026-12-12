"""Verify private staging, roll-forward, and skip on a changed auth image."""

import json
import os
import subprocess
import sys
from pathlib import Path
from stat import S_IMODE
from unittest.mock import Mock

import pytest
from test_pool_open import execute

from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover


@pytest.mark.parametrize("corrupt", [False, True])
def test_auth_image_private_during_crash_and_recovery(tmp_path, corrupt):
    auth = tmp_path / "auth.json"
    before = b'{"providers":{},"credential_pool":{"anthropic":[{"id":"manual","priority":3}]}}'
    if corrupt:
        before = before[:-1]
    auth.touch(mode=0o600)
    auth.write_bytes(before)
    env = {**os.environ, "HERMES_UPGRADE_CRASH_AFTER": "5"}
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_pool_open import execute,Path; import sys; execute(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        check=False,
        env=env,
    )
    assert child.returncode == 70
    journal = tmp_path / ".upgrade" / "journal.jsonl"
    assert json.loads(journal.read_bytes().splitlines()[-1])["type"] == "COMMIT_INTENT"
    images = [
        p
        for p in (tmp_path / ".upgrade").rglob("*")
        if p.is_file() and b'"credential_pool"' in p.read_bytes()
    ]
    assert not (tmp_path / "auth.json.corrupt").exists()
    assert auth.read_bytes() == before
    assert images
    if os.name == "posix":
        assert all(S_IMODE(p.stat().st_mode) == 0o600 for p in images)
    result = recover(discover(tmp_path), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    if corrupt:
        saved = tmp_path / "auth.json.corrupt"
        assert auth.read_bytes() == before and saved.read_bytes() == before
    else:
        saved = auth
        assert auth.read_bytes() != before
        assert execute(tmp_path)[1] == [True]
    if os.name == "posix":
        assert S_IMODE(saved.stat().st_mode) == 0o600
