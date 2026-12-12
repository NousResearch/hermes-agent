"""``hermes skills inspect`` resolves installed skills before the hub registries (#25087).

Inspection answered from hub registries only, so a local skill that ``hermes skills list`` shows and
the runtime resolves printed "No skill named ... found in any source" — and exited 0, so agent-driven
install verification read a working install as a failed one.
"""

from argparse import Namespace
from io import StringIO

import pytest
from rich.console import Console

import hermes_cli.skills_hub as cli_hub
from hermes_constants import get_hermes_home
from tools.skills_hub_models import SkillBundle, SkillMeta


@pytest.fixture
def installed_skill(tmp_path, monkeypatch):
    from tools import skills_tool

    skills_dir = tmp_path / "hermes" / "skills"
    skill_dir = skills_dir / "qa-probe"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: qa-probe\ndescription: Local probe skill\ntags: [probe]\n---\n"
        "\n# QA Probe\n\nBody line.\n", encoding="utf-8")
    monkeypatch.setattr(skills_tool, "SKILLS_DIR", skills_dir)
    skills_tool.clear_skills_cache()
    try:
        yield skill_dir
    finally:
        skills_tool.clear_skills_cache()


def test_inspect_reports_an_installed_skill(installed_skill, monkeypatch):
    monkeypatch.setattr(cli_hub, "_sources",
                        lambda: pytest.fail("inspect queried the hub for an installed skill"))
    console = Console(file=StringIO(), width=100)

    assert cli_hub.do_inspect("qa-probe", console=console) is None

    out = console.file.getvalue()
    assert "Description: Local probe skill" in out
    assert "Source: local" in out
    assert "Body line." in out

    info = cli_hub.inspect_skill("qa-probe")
    assert info["name"] == "qa-probe"
    assert info["description"] == "Local probe skill"
    assert info["source"] == "local"
    assert info["tags"] == ["probe"]
    assert "Body line." in info["skill_md_preview"]


def test_unresolved_inspect_exits_non_zero(monkeypatch, capsys):
    monkeypatch.setattr(cli_hub, "_sources", list)

    code = cli_hub.skills_command(
        Namespace(skills_action="inspect", identifier="no-such-skill-anywhere"))

    assert code == 1
    assert "No skill named 'no-such-skill-anywhere' found in any source." in capsys.readouterr().out


@pytest.fixture
def colliding_skills():
    from tools.skills_tool import clear_skills_cache

    def write_skill(parent):
        folder = get_hermes_home() / "skills" / parent / "qa-probe"
        folder.mkdir(parents=True)
        (folder / "SKILL.md").write_text(
            f"---\nname: qa-probe\ndescription: Probe in {parent}\n---\n\nLocal body in {parent}.\n",
            encoding="utf-8",
        )

    write_skill("first")
    write_skill("second")
    clear_skills_cache()
    yield write_skill
    clear_skills_cache()


def test_ambiguous_bare_name_reports_exact_choices(colliding_skills, monkeypatch, capsys):
    monkeypatch.setattr(cli_hub, "_sources", lambda: pytest.fail("ambiguous local inspect queried the hub"))

    code = cli_hub.skills_command(Namespace(skills_action="inspect", identifier="qa-probe"))

    assert code == 1
    out = capsys.readouterr().out
    assert "Ambiguous skill name 'qa-probe'" in out
    assert "first/qa-probe" in out and "second/qa-probe" in out
    assert cli_hub.inspect_skill("qa-probe") is None


def test_exact_local_path_reports_its_own_disabled_status(colliding_skills, monkeypatch):
    (get_hermes_home() / "config.yaml").write_text(
        "skills:\n  disabled: [first/qa-probe]\n", encoding="utf-8",
    )
    monkeypatch.setattr(cli_hub, "_sources", lambda: pytest.fail("exact local inspect queried the hub"))

    for parent, status in (("first", "disabled"), ("second", "enabled")):
        identifier = f"{parent}/qa-probe"
        console = Console(file=StringIO(), width=100)
        assert cli_hub.do_inspect(identifier, console=console) is None
        assert f"Status: {status}" in console.file.getvalue()
        info = cli_hub.inspect_skill(identifier)
        assert info["identifier"] == identifier
        assert f"Local body in {parent}." in info["skill_md_preview"]


@pytest.mark.parametrize("parent", ["clawhub", "owner/repo"])
def test_explicit_hub_identifier_keeps_its_preview(colliding_skills, monkeypatch, parent):
    colliding_skills(parent)
    identifier = f"{parent}/qa-probe"

    class HubSource:
        def inspect(self, query):
            if query == identifier:
                return SkillMeta("qa-probe", "Hub description", "github", query, "community")

        def fetch(self, query):
            if query == identifier:
                return SkillBundle("qa-probe", {"SKILL.md": "Hub body."}, "github", query, "community")

    monkeypatch.setattr(cli_hub, "_sources", lambda: [HubSource()])

    assert cli_hub.inspect_skill(identifier)["skill_md_preview"] == "Hub body."
