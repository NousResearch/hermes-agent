from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from hermes_cli import update_completion


def test_main_rejects_corrupt_completion_request_with_value_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    req = tmp_path / "req.json"
    res = tmp_path / "res.json"
    req.write_text("{bad", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["update_completion.py", str(req), str(res)])
    with pytest.raises(ValueError, match="invalid source completion request"):
        update_completion.main()


def test_main_still_rejects_unsupported_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    req = tmp_path / "req.json"
    res = tmp_path / "res.json"
    req.write_text(json.dumps({"schema": 0, "source": str(tmp_path)}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["update_completion.py", str(req), str(res)])
    with pytest.raises(ValueError, match="unsupported source completion request"):
        update_completion.main()
