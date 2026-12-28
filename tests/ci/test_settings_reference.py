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


def _without_links(page: str) -> list[str]:
    """The page minus its "Explained in" column: editing another page moves a link, which is no reason
    to fail that edit. The next regeneration picks the new link up."""
    return [line.rsplit(" | ", 1)[0] if line.startswith("| `") else line for line in page.splitlines()]


def test_page_is_current(generator):
    current = generator.OUTPUT.read_text(encoding="utf-8-sig")
    assert _without_links(current) == _without_links(generator.build()), (
        "apps/docs/content/en/reference/settings.md is stale. Run: scripts/gen_settings_reference.py")


def test_listed_flags_and_variables_exist(generator):
    _parser, _subparsers, chat = build_top_level_parser()
    options = {option for action in chat._actions for option in action.option_strings}
    assert set(generator.FLAGS) <= options

    for key, name, _wins, reader in generator.SINGLE_ENV:
        assert name in (ROOT / current_path(reader)).read_text(encoding="utf-8-sig"), (key, name, reader)


def test_config_set_accepts_every_listed_setting_without_a_typo_notice(generator, monkeypatch, tmp_path):
    from hermes_cli.config import _validate_config_key

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    listed = {generator.spelled(path) for path, _ in generator.settings()}
    keys = listed | set(generator.without_default(listed))
    assert [key for key in sorted(keys) if not _validate_config_key(key)[0]] == []
