"""Offline checks for the optional Cheso CLI workflow."""

from pathlib import Path


SKILL = (
    Path(__file__).resolve().parents[2]
    / "optional-skills" / "creative" / "cheso-cli" / "SKILL.md"
).read_text(encoding="utf-8")


def test_cheso_cli_setup_precedes_creation():
    setup = SKILL.split("## Prerequisites", 1)[1].split("## How to Run", 1)[0]
    assert "cheso --version" in setup
    assert "cheso whoami --json" in setup
    assert "cheso login" in setup
    assert "cheso task create" not in setup


def test_cheso_cli_reuses_tasks_and_scopes_answers():
    assert SKILL.count("cheso task create ") == 1
    assert "cheso task get TASK_ID" in SKILL
    assert "cheso task wait TASK_ID" in SKILL
    assert "cheso task reply TASK_ID --tool-call-id CALL_ID" in SKILL
    assert "--skip" not in SKILL


def test_cheso_cli_verification_does_not_generate():
    verification = SKILL.split("## Verification", 1)[1]
    assert "cheso whoami --json" in verification
    assert "cheso task" not in verification
    assert "cheso convert" not in verification
