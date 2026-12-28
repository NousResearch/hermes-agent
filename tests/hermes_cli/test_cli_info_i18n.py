"""CLI info/help copy resolves through the i18n catalog: /help consumes ``CommandDef.describe()``,
module-level label tables became call-time lookups, and error copy follows the active language."""

from __future__ import annotations

import pytest

from agent import i18n
from agent.i18n import t
from hermes_cli.commands import COMMAND_REGISTRY, CommandDef
from hermes_cli import cli_info_mixin


@pytest.fixture(autouse=True)
def _fresh_language_cache():
    i18n.reset_language_cache()
    yield
    i18n.reset_language_cache()


def test_describe_falls_back_to_english_field_when_no_catalog_entry():
    cmd = CommandDef("no-such-command-zz", "Does a thing", "Info")
    assert cmd.describe() == "Does a thing"


def test_describe_uses_catalog_entry_when_present(tmp_path, monkeypatch):
    (tmp_path / "en.yaml").write_text("slash:\n  help:\n    description: 'Localized help'\n", encoding="utf-8")
    monkeypatch.setattr(i18n, "_locales_dir", lambda: tmp_path)
    i18n.reset_language_cache()
    try:
        help_cmd = next(c for c in COMMAND_REGISTRY if c.name == "help")
        assert help_cmd.describe() == "Localized help"
    finally:
        i18n.reset_language_cache()


def test_help_section_titles_localize_known_categories_and_pass_unknown_through():
    assert cli_info_mixin._help_section_title("Tools & Skills") == t("cli.help.section_tools_skills")
    assert cli_info_mixin._help_section_title("Custom Plugin Category") == "Custom Plugin Category"
