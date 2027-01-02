"""Tests for `hermes curator audit` and the status registry-health block."""

from __future__ import annotations

import argparse
import io
import json

import pytest
from contextlib import redirect_stdout
from types import SimpleNamespace

import hermes_cli.curator as curator_cli
from tools.skills_duplicate_audit import DuplicateCandidate

_CANDIDATES = [
    DuplicateCandidate(
        name_a="ai-voice-cloning",
        name_b="cosyvoice2-voice-cloning",
        confidence="high",
        signals=("identical normalized body hash",),
        ownership_a="agent",
        ownership_b="agent",
    ),
    DuplicateCandidate(
        name_a="git-commit-helper",
        name_b="commit-message-generator",
        confidence="medium",
        signals=("similar descriptions (0.91)",),
        ownership_a="agent",
        ownership_b="hub",
    ),
]


def _run(handler, **kwargs) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = handler(SimpleNamespace(**kwargs))
    assert rc == 0
    return buf.getvalue()


def test_audit_subcommand_is_registered():
    """A handler nobody can dispatch to is dead code."""
    parser = argparse.ArgumentParser(prog="hermes curator")
    curator_cli.register_cli(parser)

    args = parser.parse_args(["audit"])
    assert args.func is curator_cli._cmd_audit
    assert args.json is False

    assert parser.parse_args(["audit", "--json"]).json is True


def test_audit_prints_pairs_with_evidence(monkeypatch):
    """Every pair carries its signals and both origins — without the evidence the
    reader cannot tell a real duplicate from a shared template."""
    from tools import skills_duplicate_audit

    monkeypatch.setattr(skills_duplicate_audit, "scan_duplicates", lambda: _CANDIDATES)

    out = _run(curator_cli._cmd_audit, json=False)

    assert "ai-voice-cloning <-> cosyvoice2-voice-cloning" in out
    assert "identical normalized body hash" in out
    assert "High confidence" in out
    assert "Medium confidence" in out
    assert "hub" in out
    assert "not merge decisions" in out


def test_audit_json_round_trips(monkeypatch):
    from tools import skills_duplicate_audit

    monkeypatch.setattr(skills_duplicate_audit, "scan_duplicates", lambda: _CANDIDATES)

    payload = json.loads(_run(curator_cli._cmd_audit, json=True))

    assert payload["summary"] == {
        "possible_duplicate_pairs": 2,
        "high_confidence_pairs": 1,
        "medium_confidence_pairs": 1,
    }
    assert payload["candidates"][0]["name_a"] == "ai-voice-cloning"
    assert payload["candidates"][0]["signals"] == ["identical normalized body hash"]


def test_audit_reports_clean_registry(monkeypatch):
    from tools import skills_duplicate_audit

    monkeypatch.setattr(skills_duplicate_audit, "scan_duplicates", lambda: [])

    assert "None found" in _run(curator_cli._cmd_audit, json=False)


@pytest.mark.parametrize("managed", [False, True])
def test_registry_health_status_is_opt_in_on_both_paths(tmp_path, monkeypatch, managed):
    from tools import skill_usage

    home = tmp_path / "hermes"
    skills = home / "skills"
    monkeypatch.setenv("HERMES_HOME", str(home))
    for name in ("duplicate-one", "duplicate-two"):
        directory = skills / name
        directory.mkdir(parents=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Same task\n---\n"
            "A sufficiently long shared body to identify these duplicates reliably.\n",
            encoding="utf-8")
    if managed:
        skill_usage.mark_agent_created("duplicate-one")

    def status(*flags):
        buf = io.StringIO()
        with redirect_stdout(buf):
            assert curator_cli.cli_main(["status", *flags]) == 0
        return buf.getvalue()

    plain = status()
    assert "registry health" not in plain
    assert ("curator-managed skills: 1 total" if managed else "no curator-managed skills") in plain
    audited = status("--audit")
    assert "registry health" in audited
    assert "possible duplicate pairs  1" in audited
    assert "curator audit" in audited


def test_registry_health_stays_silent_when_clean(monkeypatch):
    from tools import skills_duplicate_audit

    monkeypatch.setattr(skills_duplicate_audit, "count_duplicates",
                        lambda: skills_duplicate_audit.summarize([]))
    buf = io.StringIO()
    with redirect_stdout(buf):
        curator_cli._print_registry_health()
    assert buf.getvalue() == ""


def test_registry_health_survives_a_broken_scan(monkeypatch):
    from tools import skills_duplicate_audit

    def _boom():
        raise OSError("skills directory vanished")

    monkeypatch.setattr(skills_duplicate_audit, "count_duplicates", _boom)
    buf = io.StringIO()
    with redirect_stdout(buf):
        curator_cli._print_registry_health()
    assert buf.getvalue() == ""
