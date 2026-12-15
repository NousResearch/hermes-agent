"""A person can allow one cron job to run one exact command unattended (``hermes cron grants``).

Real ticks in a subprocess (the owner execution seam, a scripted model calling ``terminal``) under
the default ``approvals.cron_mode: deny``; grants are written through the real CLI."""
import json
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tests.fixtures.child_env import hermes_child_env

_REPO = Path(__file__).resolve().parents[2]

_TICK = '''
from cron import scheduler, scheduler_authority
from cron.jobs import update_job
from hermes_time import now
from datetime import timedelta
from tests.cron.conftest import owner_execution_runner
scheduler_authority.run_canonical_job = owner_execution_runner()
update_job("probe", {"next_run_at": (now() - timedelta(minutes=1)).isoformat()})
scheduler.tick(verbose=False, sync=True)
'''


def _child_env(home: Path) -> dict:
    env = hermes_child_env(lambda k: not k.startswith(("HERMES_", "_HERMES_")) and not k.endswith(("_API_KEY", "_TOKEN")))
    env.update(HERMES_HOME=str(home), PYTHONPATH=str(_REPO))
    return env


def _run(home: Path, *argv: str) -> subprocess.CompletedProcess:
    result = subprocess.run([sys.executable, *argv], env=_child_env(home), stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=180, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def _fire(srv: FakeLLMServer, home: Path, *commands: str) -> list[str]:
    """One scheduled fire whose model runs *commands*; returns each terminal result as the model saw it."""
    srv.reset()
    srv.push(*[ToolCall("terminal", {"command": c}) for c in commands], Text("done"))
    _run(home, "-c", _TICK)
    tool_results = [m["content"] for m in srv.main_requests()[-1]["messages"] if m.get("role") == "tool"]
    assert len(tool_results) == len(commands), tool_results
    return tool_results


def _cli(home: Path, *args: str) -> str:
    return _run(home, "-m", "hermes_cli.main", "cron", *args).stdout


def _allow(home: Path, command: str) -> None:
    """Allow *command* by the number ``hermes cron grants`` lists it under."""
    listed = [line.strip() for line in _cli(home, "grants", "probe").splitlines()]
    (number,) = [line.split(". ", 1)[0] for line in listed if line.endswith(f". {command}")]
    assert "Allowed [" in _cli(home, "grants", "probe", "--allow", number)


def test_a_granted_command_runs_unattended_only_for_its_job_version_and_until_revoked(tmp_path):
    from hermes_time import now

    home = tmp_path / "home"
    (tmp_path / "note.txt").write_text("hello from the note\n")
    (tmp_path / "other.txt").write_text("not granted\n")
    read_note = f"sh -c 'cat {tmp_path / 'note.txt'}'"
    read_other = f"sh -c 'cat {tmp_path / 'other.txt'}'"
    with FakeLLMServer([]) as srv:
        write_hermes_home(home, srv.base_url)
        (home / "cron").mkdir()
        (home / "cron" / "jobs.json").write_text(json.dumps({"jobs": [{
            "id": "probe", "name": "note reader", "prompt": "read the note",
            "schedule": {"kind": "interval", "minutes": 240},
            "next_run_at": (now() - timedelta(minutes=1)).isoformat(),
            "enabled": True, "state": "scheduled", "deliver": "local",
            "repeat": {"times": None, "completed": 0}}]}))

        # Default policy: the read is refused, and the refusal is listed for the person to review.
        (refused,) = _fire(srv, home, read_note)
        assert "BLOCKED" in refused and "hello from the note" not in refused
        assert read_note in _cli(home, "grants", "probe")
        _allow(home, read_note)

        # The next fire reads exactly that resource; another target still needs review.
        granted, other = _fire(srv, home, read_note, read_other)
        assert "hello from the note" in granted
        assert "BLOCKED" in other and "not granted" not in other
        assert read_other in _cli(home, "grants", "probe")

        # A stricter global rule wins over the grant.
        config = home / "config.yaml"
        base_config = config.read_text()
        config.write_text(base_config + "approvals:\n  deny:\n    - \"*note.txt*\"\n")
        (denied,) = _fire(srv, home, read_note)
        assert "approvals.deny" in denied and "hello from the note" not in denied
        config.write_text(base_config)

        # Revoking takes effect before the next fire.
        assert "Revoked 1" in _cli(home, "grants", "probe", "--revoke", "all")
        (revoked,) = _fire(srv, home, read_note)
        assert "BLOCKED" in revoked and "hello from the note" not in revoked

        # Editing the job voids a grant made for its previous version.
        _allow(home, read_note)
        _cli(home, "edit", "probe", "--prompt", "read the note and summarise it")
        assert "no longer applies" in _cli(home, "grants", "probe")
        (edited,) = _fire(srv, home, read_note)
        assert "BLOCKED" in edited and "hello from the note" not in edited


def test_the_agent_cannot_grant_a_cron_job_a_command_unasked():
    from approval.detection.patterns import detect_dangerous_command

    for command in ("hermes cron grants probe --allow 1", "hermes -p work cron rehearse probe",
                    "python -m hermes_cli.main cron grants probe --allow=2"):
        assert detect_dangerous_command(command)[0], command
    for command in ("hermes cron grants probe", "hermes cron grants probe --revoke all",
                    "grep -n 'hermes cron rehearse' docs/cron.md"):
        assert not detect_dangerous_command(command)[0], command
