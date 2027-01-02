"""Both development entrypoints keep their data identities and cleanup contract."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

if os.name == "posix":
    import fcntl


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("entry,prefix", [("dev-sandbox.sh", "HermesSandbox-"), ("dev-minimal-sandbox.sh", "HermesMinimalSandbox-")])
def test_ephemeral_sandbox_preserves_command_and_removes_state(tmp_path, entry, prefix):
    root = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "checkout with spaces"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True, stdin=subprocess.DEVNULL, timeout=10)
    output = tmp_path / "observed.json"
    probe = tmp_path / "probe.py"
    probe.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "keys = ['HERMES_HOME', 'HERMES_DESKTOP_USER_DATA_DIR', 'HERMES_DESKTOP_APP_NAME']\n"
        "Path(sys.argv[1]).write_text(json.dumps({'env': {k: os.environ[k] for k in keys}, 'args': sys.argv[2:]}), encoding='utf-8')\n"
        "sys.exit(7)\n", encoding="utf-8",
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("HERMES_DEV_SANDBOX_")}
    result = subprocess.run(["bash", str(root / "scripts" / entry), "--", sys.executable,
                             str(probe), str(output), "argument with spaces"], cwd=checkout,
                            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20, check=False)
    assert result.returncode == 7, result.stderr
    observed = json.loads(output.read_text(encoding="utf-8-sig"))
    home = Path(observed["env"]["HERMES_HOME"])
    assert observed["args"] == ["argument with spaces"]
    assert observed["env"]["HERMES_DESKTOP_APP_NAME"].startswith(prefix)
    assert Path(observed["env"]["HERMES_DESKTOP_USER_DATA_DIR"]).parent == home.parent
    assert not home.parent.exists()


@pytest.mark.platforms("posix")
def test_persistent_identities_seed_once_and_honor_overrides(tmp_path):
    root = Path(__file__).resolve().parents[2]
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    subprocess.run(["git", "init", "-q", str(checkout)], check=True, stdin=subprocess.DEVNULL, timeout=10)
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "marker").write_text("first", encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if not key.startswith("HERMES_DEV_SANDBOX_")}
    for entry, directory in [("dev-sandbox.sh", ".hermes-sandbox"), ("dev-minimal-sandbox.sh", ".hermes-minimal-sandbox")]:
        command = ["bash", str(root / "scripts" / entry), "--persistent", "--from", str(seed), "--", "true"]
        subprocess.run(command, cwd=checkout, env=env, check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
        marker = checkout / directory / "hermes-home" / "marker"
        assert marker.read_text(encoding="utf-8-sig") == "first"
        marker.write_text("retained", encoding="utf-8")
        subprocess.run(command, cwd=checkout, env=env, check=True, stdin=subprocess.DEVNULL, capture_output=True, timeout=20)
        assert marker.read_text(encoding="utf-8-sig") == "retained"
    env.update(HERMES_DEV_SANDBOX_DIR=".custom", HERMES_DEV_SANDBOX_NAME="CustomSandbox")
    result = subprocess.run(["bash", str(root / "scripts/dev-minimal-sandbox.sh"), "--persistent", "--", "env"],
                            cwd=checkout, env=env, check=True, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
    assert f"HERMES_HOME={checkout / '.custom/hermes-home'}" in result.stdout
    assert "HERMES_DESKTOP_APP_NAME=CustomSandbox" in result.stdout
    assert (checkout / ".custom/user-data").is_dir()


@pytest.mark.platforms("posix")
def test_ephemeral_sandbox_preserves_home_when_gateway_owner_is_unverified(tmp_path):
    root = Path(__file__).resolve().parents[2]
    # An active lock without a verified gateway must never be unlinked or signalled.
    lock = tmp_path / "gateway.lock"
    with lock.open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        result = subprocess.run(
            ["bash", str(root / "scripts/dev-sandbox.sh"), "--", "bash", "-c",
             'ln "$1" "$HERMES_HOME/gateway.lock"; echo "$HERMES_HOME"; exit 7', "probe", str(lock)],
            cwd=root, env={**os.environ, "TMPDIR": str(tmp_path)},
            capture_output=True, text=True, timeout=20, check=False,
        )
        assert result.returncode == 7
        home = Path(result.stdout.strip())
        assert (home / "gateway.lock").samefile(lock)
        assert "preserving" in result.stderr


def test_release_gateway_stops_verified_owner_and_rejects_mismatched_home(tmp_path, monkeypatch):
    from scripts import dev_sandbox_cleanup

    home = tmp_path / "hermes-home"
    home.mkdir()
    other = tmp_path / "other-home"
    other.mkdir()

    monkeypatch.setattr(dev_sandbox_cleanup, "get_process_hermes_home", lambda: home)
    assert dev_sandbox_cleanup.release_gateway(other) is False

    lock_states = iter([True, False])
    stopped: list[int | None] = []
    monkeypatch.setattr(dev_sandbox_cleanup, "is_gateway_runtime_lock_active", lambda _lock: next(lock_states))
    monkeypatch.setattr(dev_sandbox_cleanup, "owned_gateway_pid", lambda: 4242)
    monkeypatch.setattr(
        dev_sandbox_cleanup,
        "stop_profile_gateway",
        lambda *, expected_pid=None: stopped.append(expected_pid) or True,
    )

    assert dev_sandbox_cleanup.release_gateway(home) is True
    assert stopped == [4242]
