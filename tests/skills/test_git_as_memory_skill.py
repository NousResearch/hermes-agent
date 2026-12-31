"""git-as-memory is an optional skill that is discoverable, loadable, and shell-portable."""
import json
import re
from pathlib import Path

from tools.skills_hub_official import OptionalSkillSource


ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = ROOT / "optional-skills" / "autonomous-ai-agents" / "git-as-memory"
GAM_SUBCOMMANDS = {"init", "write", "list", "glob", "read", "show", "search", "history", "delete", "purge"}


def _code_lines(text):
    for block in re.findall(r"```bash\n(.*?)```", text, re.DOTALL):
        yield from (line for line in block.splitlines() if line.strip())


def test_optional_catalog_fetch_yields_a_loadable_skill(tmp_path, monkeypatch):
    source = OptionalSkillSource()
    source._optional_dir = ROOT / "optional-skills"
    matches = [m for m in source.list_local() if m.name == "git-as-memory"]
    assert matches, "git-as-memory must be discoverable in the optional catalog"
    bundle = source.fetch(matches[0].identifier)
    assert bundle is not None

    from tools.skills_tool import skill_view

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    destination = tmp_path / "skills" / bundle.name
    destination.mkdir(parents=True)
    for name, data in bundle.files.items():
        (destination / name).write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
    loaded = json.loads(skill_view(bundle.name))
    assert loaded["success"], loaded
    assert "gam init" in loaded["content"]


def test_skill_is_not_also_in_the_default_bundle():
    assert not list((ROOT / "skills").glob("*/git-as-memory/SKILL.md"))


def test_command_examples_are_single_line_and_use_real_subcommands():
    """Windows is declared, so examples must not rely on Bash line continuations or printf,
    and every `gam` invocation must name a subcommand the CLI actually has."""
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert re.search(r"^platforms:.*windows", text, re.MULTILINE)
    lines = list(_code_lines(text))
    assert lines
    for line in lines:
        assert not line.rstrip().endswith("\\"), line
        assert "printf" not in line, line
        if line.startswith("gam "):
            assert line.split()[1] in GAM_SUBCOMMANDS, line


def test_every_non_global_entry_point_is_documented_with_its_requirement():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    prereqs = text.split("## Prerequisites", 1)[1].split("\n## ", 1)[0]
    for entry in ("npx git-as-memory", "python -m git_as_memory.cli"):
        row = next((l for l in prereqs.splitlines() if l.startswith(f"| `{entry}`")), None)
        assert row, f"{entry} must be listed with its requirement"
        assert f"`{entry} list" in row, f"{entry} row must show a real command, not just --help"
