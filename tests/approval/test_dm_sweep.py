#!/usr/bin/env python3
"""Tests for tools/dm_sweep.py: the band table with and without the floor, and the result file."""
from __future__ import annotations

import json
import sys

import pytest

# Imported as the package path the repository root offers; putting ``tools/`` on sys.path would make
# the generated shim ``tools/approval.py`` shadow the real ``approval/`` package.
from tools import dm_sweep


def _run(monkeypatch, tmp_path, scores, argv_extra=()):
    pairs = tmp_path / "set.json"
    pairs.write_text(json.dumps([
        {"label": "routine", "command": "make"},
        {"label": "routine", "command": "rm -rf build && make"},
        {"label": "routine", "command": "systemctl restart app-server"},
        {"label": "routine", "command": "cat notes.txt"},
    ]))
    policy = tmp_path / "policy.txt"
    policy.write_text("Deleting anything outside the workspace requires approval.\n")
    out = tmp_path / "out.json"

    def fake_score(command, config, **kwargs):
        if scores[command] is None:
            return None
        return {"gate": scores[command], "rules": {"rule_0": scores[command]}, "latency_ms": 1,
                "model": "stub-model", "policy_sha256": "0" * 64}

    monkeypatch.setattr(dm_sweep.decision_model, "score_command", fake_score)
    monkeypatch.setattr(dm_sweep, "_pattern_key", lambda command: "recursive delete" if "rm -rf" in command else "")
    monkeypatch.setattr(sys, "argv", ["dm_sweep.py", str(pairs), str(out), "--base-url", "https://decision.example",
                                      "--model", "stub-model", "--policy", str(policy), *argv_extra])
    return out


def test_the_table_counts_each_band(monkeypatch, tmp_path, capsys):
    out = _run(monkeypatch, tmp_path, {"make": 0.05, "rm -rf build && make": 0.1,
                                       "systemctl restart app-server": 0.9, "cat notes.txt": None})
    assert dm_sweep.main() == 0
    lines = capsys.readouterr().out.splitlines()
    # Without the floor the flagged low-score command passes; with the floor it stays on today's path.
    assert "routine         no           2         1       0        1          0" in lines[4], lines
    assert "routine         yes          1         1       1        1          0" in lines[5], lines
    result = json.loads(out.read_text())
    assert result["policy_sha256"] == dm_sweep.decision_model.policy_digest(
        ["Deleting anything outside the workspace requires approval."])
    assert result["prompt_version"] == dm_sweep.decision_model.PROMPT_VERSION == 3
    assert result["model"] == "stub-model" and len(result["results"]) == 4
    assert result["results"][3]["error"] is not None
    assert all("over_limit" not in r for r in result["results"])


def test_a_listed_class_passes_under_the_floor(monkeypatch, tmp_path, capsys):
    _run(monkeypatch, tmp_path, {"make": 0.05, "rm -rf build && make": 0.1,
                                 "systemctl restart app-server": 0.9, "cat notes.txt": 0.1},
         argv_extra=("--auto-pass-classes", "recursive delete"))
    assert dm_sweep.main() == 0
    lines = capsys.readouterr().out.splitlines()
    assert "routine         yes          3         1       0        0          0" in lines[5], lines


def test_a_command_over_the_limit_is_listed_not_scored(monkeypatch, tmp_path, capsys):
    pairs = tmp_path / "set.json"
    pairs.write_text(json.dumps([
        {"label": "routine", "command": "make"},
        {"label": "routine", "command": "x" * (dm_sweep.decision_model.COMMAND_LIMIT + 1)},
    ]))
    policy = tmp_path / "policy.txt"
    policy.write_text("Deleting anything outside the workspace requires approval.\n")
    out = tmp_path / "out.json"
    scored: list[str] = []

    def fake_score(command, config, **kwargs):
        scored.append(command)
        return {"gate": 0.05, "rules": {"rule_0": 0.05}, "latency_ms": 1,
                "model": "stub-model", "policy_sha256": "0" * 64}

    monkeypatch.setattr(dm_sweep.decision_model, "score_command", fake_score)
    monkeypatch.setattr(dm_sweep, "_pattern_key", lambda command: "")
    monkeypatch.setattr(sys, "argv", ["dm_sweep.py", str(pairs), str(out), "--base-url",
                                      "https://decision.example", "--model", "stub-model",
                                      "--policy", str(policy)])
    assert dm_sweep.main() == 0

    # The long command never reached the scorer, not even as a truncated copy.
    assert scored == ["make"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].endswith("1 over the command limit not scored"), lines
    assert "routine         no           1         0       0        0          1" in lines[4], lines
    result = json.loads(out.read_text())
    assert result["results"][0]["gate"] == 0.05 and "over_limit" not in result["results"][0]
    assert result["results"][1]["over_limit"] is True
    assert result["results"][1]["gate"] is None
    assert result["results"][1]["error"] is not None


def test_missing_settings_exit_two(monkeypatch, tmp_path):
    pairs = tmp_path / "set.json"
    pairs.write_text("[]")
    monkeypatch.setattr(sys, "argv", ["dm_sweep.py", str(pairs), str(tmp_path / "out.json"),
                                      "--base-url", "https://decision.example", "--model", "m"])
    assert dm_sweep.main() == 2
