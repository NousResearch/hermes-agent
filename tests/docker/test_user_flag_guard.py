"""Runtime smoke tests for Docker --user flag guard.

Build the real image and verify the actual runtime behavior:

  1. docker run --user <arbitrary-uid> is rejected with actionable guidance
  2. --user <hermes-uid> (10000) is allowed (supported non-root start)
  3. that start runs every boot step a root start runs as hermes

Root start (the default) is covered by test_main_invocation.py.
"""
from __future__ import annotations

import json
import subprocess

from hermes_cli.config_migrations import SUPPORT_FLOOR_VERSION
from tests.docker.conftest import wait_for_docker_logs


def test_arbitrary_user_uid_rejected(
    built_image: str,
) -> None:
    """docker run --user 1000 must be rejected with actionable guidance."""
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "1000:1000",
         built_image, "echo", "should_not_reach"],
        capture_output=True, text=True, timeout=60,
        check=False,
    )
    assert r.returncode != 0, (
        f"container started with arbitrary --user UID unexpectedly: {r.stdout}"
    )
    assert "should_not_reach" not in r.stdout, (
        f"container ran despite --user rejection: {r.stdout}"
    )
    combined = r.stdout + r.stderr
    # Must mention the remediation env vars
    assert "HERMES_UID" in combined or "PUID" in combined, (
        f"rejection message missing remediation guidance: {combined[-500:]}"
    )




def test_user_pinned_to_hermes_uid_works(
    built_image: str,
) -> None:
    """docker run --user 10000:10000 (the hermes UID) must be allowed.

    This is the supported non-root start from #34648 / #34837.
    """
    r = subprocess.run(
        ["docker", "run", "--rm", "--user", "10000:10000",
         built_image, "sh", "-c", "echo OK"],
        capture_output=True, text=True, timeout=60,
        check=False,
    )
    assert r.returncode == 0, (
        f"--user 10000:10000 (hermes UID) was rejected: {r.stderr[-500:]}"
    )
    assert "OK" in r.stdout


def test_hermes_uid_start_runs_every_boot_step(built_image: str, container_name: str) -> None:
    """A direct ``s6-setuidgid`` aborts on a non-root start, and the hook only warns: check each step's own output."""
    volume = f"{container_name}-data"
    seed = json.dumps({"providers": {"nous": {"obtained_at": 1, "tokens": {}}}})
    try:
        # A volume from an older image: the hermes user's files, an old config schema.
        subprocess.run(
            ["docker", "run", "--rm", "-v", f"{volume}:/opt/data", "--entrypoint", "sh", built_image, "-c",
             f"echo '_config_version: {SUPPORT_FLOOR_VERSION}' > /opt/data/config.yaml && chown -R 10000:10000 /opt/data"],
            check=True, capture_output=True, timeout=60)
        subprocess.run(
            ["docker", "run", "-d", "--name", container_name, "--user", "10000:10000", "-v", f"{volume}:/opt/data",
             "-e", f"HERMES_AUTH_JSON_BOOTSTRAP={seed}", "-e", f"HERMES_AUTH_JSON_REBOOTSTRAP={seed}",
             built_image, "sleep", "infinity"], check=True, capture_output=True, timeout=60)
        logs = wait_for_docker_logs(container_name, "Setup complete", deadline_s=120)
        saved = subprocess.run(["docker", "exec", container_name, "grep", "^_config_version:", "/opt/data/config.yaml"],
                               check=True, capture_output=True, text=True, timeout=30).stdout
    finally:
        subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=30, check=False)
        subprocess.run(["docker", "volume", "rm", "-f", volume], capture_output=True, timeout=30, check=False)

    assert "unable to set supplementary group list" not in logs, logs[-1500:]
    assert int(saved.split(":")[1]) > SUPPORT_FLOOR_VERSION, (saved, logs[-1500:])
    for step in ("[config-migrate] Migrat", "[stage2] dependency environment:", "[rebootstrap]"):
        assert step in logs, (step, logs[-1500:])
