"""The hand-off's `--gateway` flag, exercised against the real posix script.

`hermes update --gateway` (re)starts the local messaging gateway after the
update. A Desktop served by a remote gateway (#117529) must not ask for that:
the restarted local gateway shares the remote host's channel credentials and
becomes a competing long-poll consumer — Telegram answers the conflict by
rejecting one of the two `getUpdates` callers, taking the production bot
offline. The Desktop therefore passes `--no-gateway` whenever its active
connection is remote-shaped; these tests pin both sides of that contract
against the real `posix.sh`, so neither the default (local ownership) nor the
opt-out can silently regress.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
SHIM_DIR = REPO_ROOT / "scripts" / "desktop-update"

requires_posix_handoff = pytest.mark.skipif(
    not (os.path.exists("/bin/bash") and os.path.exists("/usr/bin/python3")),
    reason="posix.sh detaches through /bin/bash and /usr/bin/python3",
)

# Stands in for `hermes`: answers the `update --help` probe (so --keep-stash
# is kept), and appends every non-help invocation's argv as one JSON line so
# the tests can inspect exactly what the update was invoked with.
FAKE_HERMES = """#!/usr/bin/env bash
case "$*" in *--help*) echo "--keep-stash"; exit 0 ;; esac
printf '%s\\n' "$*" >> "$HERMES_TEST_ARGV"
if [ "$1" = update ]; then
    printf '%s\\n' "${SDKROOT-<unset>}" >> "$HERMES_HOME/update-sdkroot"
    printf '%s\\n' "${HERMES_TEST_UPDATE_OUTPUT:-}"
fi
exit 0
"""

def _run_handoff(tmp_path: Path, extra_args: list[str], update_output: str = "") -> list[str]:
    """Run the real hand-off end to end; return the argv of each hermes call."""
    install_root = tmp_path / "hermes-agent"
    (install_root / "venv" / "bin").mkdir(parents=True)
    hermes = install_root / "venv" / "bin" / "hermes"
    hermes.write_text(FAKE_HERMES)
    hermes.chmod(0o755)

    argv_log = tmp_path / "argv.jsonl"
    # posix.sh honours an ambient HERMES_HOME; the result file must land where this test looks.
    env = {**os.environ, "TMPDIR": str(tmp_path), "HERMES_TEST_ARGV": str(argv_log), "HERMES_HOME": str(tmp_path),
           "HERMES_TEST_UPDATE_OUTPUT": update_output}
    subprocess.run(
        ["/bin/bash", str(SHIM_DIR / "posix.sh"), "--install-root", str(install_root), "--no-ui", *extra_args],
        env=env,
        timeout=60,
        check=True,
    )

    result = tmp_path / ".hermes-update-result.json"
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline and not result.exists():
        time.sleep(0.1)
    assert result.exists(), "hand-off never wrote its result file"

    return argv_log.read_text().splitlines()


@pytest.mark.platforms("posix")
@requires_posix_handoff
@pytest.mark.parametrize("sdkroot", [None, "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"])
def test_detached_update_drops_sdkroot_only_on_macos(tmp_path, monkeypatch, sdkroot):
    if sdkroot is None:
        monkeypatch.delenv("SDKROOT", raising=False)
    else:
        monkeypatch.setenv("SDKROOT", sdkroot)

    _run_handoff(tmp_path, ["--no-gateway"])

    expected = "<unset>" if sys.platform == "darwin" or sdkroot is None else sdkroot
    assert (tmp_path / "update-sdkroot").read_text(encoding="utf-8").splitlines() == [expected]


@requires_posix_handoff
def test_default_handoff_asks_for_the_local_gateway(tmp_path):
    """A locally-served Desktop owns its gateway: the update must restart it."""
    calls = _run_handoff(tmp_path, [])

    update_calls = [c for c in calls if " update " in f" {c} "]
    assert update_calls, "hand-off never ran hermes update"
    assert "--gateway" in update_calls[0].split()

@requires_posix_handoff
def test_no_gateway_flag_omits_gateway_from_update(tmp_path):
    """A remote-served Desktop (#117529): no local gateway may be (re)started.

    The competing long-poll consumer is silent channel outage risk, and the
    flag must survive the hand-off's own retry path — every update invocation
    is checked, not just the first.
    """
    calls = _run_handoff(tmp_path, ["--no-gateway"])

    update_calls = [c for c in calls if " update " in f" {c} "]
    assert update_calls, "hand-off never ran hermes update"
    for call in update_calls:
        argv = call.split()
        assert "--gateway" not in argv, f"--gateway reappeared in update argv: {call}"
        assert "--keep-stash" in argv, "--no-gateway must not disturb --keep-stash"
        assert "--yes" in argv


@requires_posix_handoff
@pytest.mark.parametrize("update_output", ["", "Desktop build failed"])
@pytest.mark.parametrize("handoff_args, forced", [([], False), (["--force"], True)])
def test_only_the_users_choice_to_stop_running_work_forces_the_update(tmp_path, handoff_args, forced, update_output):
    """`hermes update` waits for running work unless it gets --force, so the flag must arrive exactly when the
    user chose "Stop active work & update now", and only on the update, never on the legacy rebuild."""
    calls = [c.split() for c in _run_handoff(tmp_path, handoff_args, update_output)]

    updates = [argv for argv in calls if argv[0] == "update"]
    assert updates and all(("--force" in argv) is forced for argv in updates)
    assert not any("--force" in argv for argv in calls if argv[0] != "update")


@requires_posix_handoff
def test_owed_desktop_build_is_a_manual_outcome_even_when_the_followup_is_truncated(tmp_path):
    """Contract C3: the update committed (exit 0) but this app was not rebuilt.

    The receipt follow-up is capped at 500 chars and leads with whichever product failed first,
    so it can lose the desktop part; the CLI's own whole-line marker is what the hand-off reads.
    """
    followup = "  ⚠ Update follow-up 'build' did not finish: feature dependencies: " + "x" * 440
    _run_handoff(tmp_path, [], f"{followup}\n  Desktop app build owed: desktop app build failed\n✓ Update complete!")

    result = json.loads((tmp_path / ".hermes-update-result.json").read_text(encoding="utf-8-sig"))
    assert result["exit_code"] == 0
    assert result["manual"] is True
    assert "could not be rebuilt" in result["message"]


@requires_posix_handoff
@pytest.mark.parametrize("step", ["gateway_restart", "completion"])
def test_every_owed_followup_reaches_the_desktop_result(tmp_path, step):
    """Contract C3 (review regression 1): a committed update exits 0, but a follow-up it still owes
    (a gateway proven to run old code, a refused resume, a lost completion) must never end as a
    plain "Update complete." -- the result names the owed step."""
    line = f"  ⚠ Update follow-up '{step}' did not finish: old code still serving (the next launch retries it)"
    _run_handoff(tmp_path, [], f"{line}\n✓ Update complete!")

    result = json.loads((tmp_path / ".hermes-update-result.json").read_text(encoding="utf-8-sig"))
    assert result["exit_code"] == 0 and result["ok"] is True
    assert result["manual"] is True
    assert step in result["message"]
    assert ("hermes gateway restart" in result["message"]) is (step == "gateway_restart")


@requires_posix_handoff
def test_dashboard_only_gateway_restart_followup_gets_no_gateway_hint(tmp_path):
    """#141071: the step id stays gateway_restart, but a restart owed only for a serve/dashboard unit
    must not tell the user to run `hermes gateway restart`, which never touches that unit."""
    line = ("  ⚠ Update follow-up 'gateway_restart' did not finish: serve/dashboard unit(s) hermes-dashboard were not"
            " restarted onto the new code; see the systemctl advice above (the next launch retries it)")
    _run_handoff(tmp_path, [], f"{line}\n✓ Update complete!")

    result = json.loads((tmp_path / ".hermes-update-result.json").read_text(encoding="utf-8-sig"))
    assert result["manual"] is True and "gateway_restart" in result["message"]
    assert "hermes gateway restart" not in result["message"]


@requires_posix_handoff
def test_a_clean_update_stays_plain_success(tmp_path):
    _run_handoff(tmp_path, [], "✓ Update complete!")

    result = json.loads((tmp_path / ".hermes-update-result.json").read_text(encoding="utf-8-sig"))
    assert result["exit_code"] == 0 and result["manual"] is False
    assert result["message"] == "Update complete."
