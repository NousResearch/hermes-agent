"""Behavioural checks for the bounded Golden Path registry and its blocking guard."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "check_golden_paths.py"
REGISTRY = ROOT / "tests" / "fixtures" / "golden_paths.json"


@pytest.fixture(scope="module")
def checker():
    spec = importlib.util.spec_from_file_location("check_golden_paths", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_golden_paths"] = module
    spec.loader.exec_module(module)
    return module


def test_registry_covers_the_bounded_paths(checker):
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    assert set(checker.validate_registry(registry, ROOT)) >= {
        "saint_conversation",
        "task_lifecycle",
        "cron_execution",
        "production_activation",
    }


def test_deliberately_broken_owner_fails_the_guard(checker, tmp_path):
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    candidate = copy.deepcopy(registry)
    candidate["paths"][0]["owner_files"].remove("agent/tool_guardrails.py")
    with pytest.raises(checker.RegistryError):
        checker.validate_registry(candidate, ROOT)

    broken_registry = tmp_path / "golden_paths.json"
    broken_registry.write_text(json.dumps(candidate), encoding="utf-8")
    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--registry",
            str(broken_registry),
            "--repo-root",
            str(ROOT),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "golden-paths: FAILED" in result.stdout
