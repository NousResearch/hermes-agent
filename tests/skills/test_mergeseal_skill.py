# Copyright 2026 MergeSeal
"""Tests for the optional MergeSeal skill helper.

stdlib + pytest + unittest.mock only. No live network.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
SKILL_ROOT = REPO / "optional-skills" / "software-development" / "mergeseal"
HELPER = SKILL_ROOT / "scripts" / "seal_commit.py"
SKILL = SKILL_ROOT / "SKILL.md"

sys.path.insert(0, str(HELPER.parent))
import seal_commit  # noqa: E402


def test_description_length_and_period():
    text = SKILL.read_text(encoding="utf-8")
    desc = next(
        line.split(":", 1)[1].strip().strip('"')
        for line in text.splitlines()
        if line.startswith("description:")
    )
    assert desc.endswith(".")
    assert len(desc) <= 60
    assert "mergeseal" not in desc.lower()


def test_print_trailer_noops_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("MERGESEAL_KEY", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    result = subprocess.run(
        [sys.executable, str(HELPER), "print-trailer", "--cwd", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout == ""


def test_print_trailer_noops_without_binary(tmp_path, monkeypatch):
    monkeypatch.setenv("MERGESEAL_KEY", "test-key")
    monkeypatch.setenv("PATH", str(tmp_path))
    result = subprocess.run(
        [sys.executable, str(HELPER), "print-trailer", "--cwd", str(tmp_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert result.stdout == ""


def test_emit_token_parses_json_token(tmp_path, monkeypatch):
    monkeypatch.setenv("MERGESEAL_KEY", "test-key")

    def fake_which(name):
        return "/usr/bin/mergeseal" if name == "mergeseal" else None

    class Result:
        returncode = 0
        stdout = json.dumps({"token": "acp.exampletoken"})
        stderr = ""

    with patch.object(seal_commit.shutil, "which", fake_which), patch.object(
        seal_commit.subprocess, "run", return_value=Result()
    ) as run:
        token = seal_commit.emit_token(str(tmp_path), "hermes-agent")
        assert token == "acp.exampletoken"
        args = run.call_args[0][0]
        assert args[0] == "/usr/bin/mergeseal"
        assert "npx" not in args
        assert "--host" in args and "cli" in args
        assert "--key" not in args


def test_main_prints_trailer_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MERGESEAL_KEY", "test-key")
    with patch.object(seal_commit, "emit_token", return_value="acp.exampletoken"):
        assert seal_commit.main(["print-trailer", "--cwd", str(tmp_path)]) == 0
    assert capsys.readouterr().out == "Agent-Certificate-Portable: acp.exampletoken\n"
