"""The ty subprocess timeout is configurable, with a default."""

from pathlib import Path

import pytest

from scripts.ci import lint_baseline


class _Proc:
    returncode = 0
    stdout = "[]"
    stderr = ""


def _record_timeout(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["timeout"] = kwargs.get("timeout")
        return _Proc()

    monkeypatch.setattr(lint_baseline.subprocess, "run", fake_run)
    return seen


def test_ty_timeout_defaults(monkeypatch):
    monkeypatch.delenv("HERMES_TY_TIMEOUT", raising=False)
    seen = _record_timeout(monkeypatch)

    assert lint_baseline._run_ty(Path("."), None, ["ty"]) == "[]"
    assert seen["timeout"] == lint_baseline.TY_TIMEOUT_SECONDS


def test_ty_timeout_reads_the_environment(monkeypatch):
    monkeypatch.setenv("HERMES_TY_TIMEOUT", "900")
    seen = _record_timeout(monkeypatch)

    lint_baseline._run_ty(Path("."), None, ["ty"])
    assert seen["timeout"] == 900


@pytest.mark.parametrize("value", ["soon", "0", "-5", "nan", "inf"])
def test_ty_timeout_rejects_invalid_values(monkeypatch, value):
    monkeypatch.setenv("HERMES_TY_TIMEOUT", value)

    def fake_run(cmd, **kwargs):  # pragma: no cover - must not be reached
        raise AssertionError("subprocess must not run with an invalid timeout")

    monkeypatch.setattr(lint_baseline.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="HERMES_TY_TIMEOUT"):
        lint_baseline._run_ty(Path("."), None, ["ty"])
