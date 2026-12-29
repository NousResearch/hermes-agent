"""``hermes security scan-model``: exit codes, and wording that never promises safety."""

from __future__ import annotations

import argparse
import json

import pytest

from hermes_cli.main import cmd_security
from hermes_cli.model_file_scan import command
from hermes_cli.model_file_scan.findings import LIMITS
from hermes_cli.subcommands.security import build_security_parser
from tests.hermes_cli.model_file_scan.model_files import PLAIN_TEMPLATE, gguf_bytes


def _run(*argv: str) -> int:
    parser = argparse.ArgumentParser()
    build_security_parser(parser.add_subparsers(), cmd_security=cmd_security)
    args = parser.parse_args(["security", "scan-model", *argv])
    with pytest.raises(SystemExit) as exit_info:
        args.func(args)
    return int(exit_info.value.code or 0)


@pytest.fixture
def good(tmp_path):
    path = tmp_path / "good.gguf"
    path.write_bytes(gguf_bytes())
    return str(path)


@pytest.fixture
def padded(tmp_path):
    path = tmp_path / "padded.gguf"
    path.write_bytes(gguf_bytes(tail=b"made-up tail"))
    return str(path)


def test_report_without_warnings_states_its_limits_and_never_says_safe(good, capsys):
    assert _run(good) == 0
    out = capsys.readouterr().out
    assert LIMITS in out
    assert "does not prove a model is safe" in LIMITS
    rest = out.replace(LIMITS, "").lower()
    assert "safe" not in rest and "clean" not in rest


def test_json_carries_the_limits_the_hash_and_the_findings(padded, capsys):
    assert _run("--json", padded) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["limits"] == LIMITS
    [file] = report["files"]
    assert len(file["sha256"]) == 64
    assert [f["check"] for f in file["findings"]] == ["trailing-data"]


def test_fail_on_sets_the_level_that_exits_1(good, padded):
    assert _run("--fail-on", "warning", padded) == 1
    assert _run("--fail-on", "danger", padded) == 0
    assert _run("--fail-on", "note", good) == 0


def test_changed_template_is_shown_against_the_official_one(tmp_path, good, capsys):
    official = tmp_path / "official.jinja"
    official.write_text(PLAIN_TEMPLATE + "made-up official ending")
    assert _run("--official", str(official), "--fail-on", "warning", good) == 1
    assert "made-up official ending" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [
    ["made-up-missing.gguf"], ["--official", "made-up/repo"], ["--official", "nowhere", "GOOD"]])
def test_scan_that_cannot_be_made_exits_2(argv, good, capsys):
    assert _run(*[good if a == "GOOD" else a for a in argv]) == 2
    captured = capsys.readouterr()
    assert captured.err and not captured.out


def test_no_model_folder_exits_2_instead_of_reporting_nothing_wrong(monkeypatch):
    monkeypatch.setattr(command, "default_folders", list)
    assert _run() == 2
