"""reference/settings.md is generated: it is current, and its two hand-kept tables match the code."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from hermes_agent.compat.paths import current_path
from hermes_cli._parser import build_top_level_parser

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location("gen_settings_reference", ROOT / "scripts/gen_settings_reference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_page_is_current(generator):
    current = generator.OUTPUT.read_text(encoding="utf-8")
    assert current == generator.build(), (
        "apps/docs/content/en/reference/settings.md is stale. Run: scripts/gen_settings_reference.py")


def test_listed_flags_and_variables_exist(generator):
    _parser, _subparsers, chat = build_top_level_parser()
    options = {option for action in chat._actions for option in action.option_strings}
    assert set(generator.FLAGS) <= options

    for key, name, _wins, reader in generator.SINGLE_ENV:
        assert name in (ROOT / current_path(reader)).read_text(encoding="utf-8"), (key, name, reader)
