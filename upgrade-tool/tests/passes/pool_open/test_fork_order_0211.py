"""Tagged 0.21.1 root singleton and pool converge on the freshest fork."""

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

FILE = ".anthropic_oauth.json"


def stage_forks(root: Path, expiries: tuple[int, ...]) -> list[Path]:
    paths = []
    for i, expiry in enumerate((100, *expiries)):
        home = root if not i else root / "profiles" / f"profile-{i}"
        home.mkdir(parents=True, exist_ok=True)
        (home / "config.yaml").write_bytes(b"model:\n  provider: anthropic\n")
        pair = f"fixture-not-a-credential-{i}"
        singleton = home / FILE
        singleton.touch(mode=0o600)
        singleton.write_text(json.dumps({"accessToken": pair, "expiresAt": expiry}), encoding="utf-8")
        row = {
            "id": "copied",
            "source": "hermes_pkce",
            "auth_type": "oauth",
            "priority": 0,
            "access_token": pair,
            "expires_at_ms": expiry,
        }
        auth = home / "auth.json"
        auth.touch(mode=0o600)
        auth.write_text(
            json.dumps({"providers": {}, "credential_pool": {"anthropic": [row]}}), encoding="utf-8"
        )
        paths.append(home)
    return paths


def assert_settled(paths: list[Path], winner: int, source="0.21.0", target="0.21.1") -> None:
    auth = paths[0] / "auth.json"
    singleton = paths[0] / FILE
    (row,) = json.loads(auth.read_bytes())["credential_pool"]["anthropic"]
    assert row["expires_at_ms"] == winner
    assert json.loads(singleton.read_bytes())["expiresAt"] == winner
    for home in paths[1:]:
        assert not (home / FILE).exists()
        assert "anthropic" not in json.loads((home / "auth.json").read_bytes())["credential_pool"]
    before = [(p.stat().st_ino, p.stat().st_mtime_ns) for p in (auth, singleton)]
    result, skipped = execute(paths[0], source, target)
    assert not result.owed and skipped == [True]
    assert [(p.stat().st_ino, p.stat().st_mtime_ns) for p in (auth, singleton)] == before


@pytest.mark.parametrize("source,target", [("0.21.0", "0.21.1"), ("0.21.3", "0.21.4")])
@pytest.mark.parametrize("expiries", [(400, 200), (200, 400, 300), (400, 400)])
def test_freshness_wins_regardless_of_profile_order(tmp_path, expiries, source, target):
    paths = stage_forks(tmp_path, expiries)
    result, skipped = execute(tmp_path, source, target)
    assert not result.owed and skipped == [False]
    assert_settled(paths, 400, source, target)


@pytest.mark.parametrize("source,target", [("0.21.0", "0.21.1"), ("0.21.3", "0.21.4")])
def test_anthropic_singleton_recovery_from_private_stage(tmp_path: Path, source: str, target: str) -> None:
    paths = stage_forks(tmp_path, (200, 300))
    singleton = tmp_path / FILE
    before = singleton.read_bytes()
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from test_pool_open import execute, Path; execute(Path(sys.argv[1]), *sys.argv[2:])",
            str(tmp_path),
            source,
            target,
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=30,
        check=False,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70
    journal = tmp_path / ".upgrade" / "journal.jsonl"
    assert json.loads(journal.read_bytes().splitlines()[-1])["type"] == "COMMIT_INTENT"
    stages = [path for path in (tmp_path / ".upgrade").rglob(FILE) if "stage" in path.parts]
    assert len(stages) == 1 and json.loads(stages[0].read_bytes())["expiresAt"] == 300
    assert singleton.read_bytes() == before
    if os.name == "posix":
        assert S_IMODE(stages[0].stat().st_mode) == 0o600
    recovered = recover(discover(tmp_path), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    if os.name == "posix":
        assert S_IMODE(singleton.stat().st_mode) == 0o600
    assert_settled(paths, 300, source, target)
