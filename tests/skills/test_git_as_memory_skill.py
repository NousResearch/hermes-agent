"""git-as-memory is an optional skill that is discoverable, loadable, and shell-portable."""
import json
import re
from pathlib import Path

from tools.skills_hub_official import OptionalSkillSource


ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = ROOT / "optional-skills" / "autonomous-ai-agents" / "git-as-memory"
GAM_SUBCOMMANDS = {"init", "write", "list", "glob", "read", "show", "search", "history", "delete", "purge"}


def _code_lines(text, *langs):
    for lang, block in re.findall(r"```(\w+)\n(.*?)```", text, re.DOTALL):
        if lang in langs:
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


def test_windows_examples_avoid_constructs_that_break_on_windows():
    """Windows is declared, so its examples must not rely on Bash continuations or heredocs, and
    PowerShell must not pipe into gam (Windows PowerShell 5.1 stores non-ASCII text as '?')."""
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    assert re.search(r"^platforms:.*windows", text, re.MULTILINE)
    windows_lines = list(_code_lines(text, "bat", "powershell"))
    assert windows_lines, "a declared Windows platform needs Windows-specific write examples"
    for line in windows_lines:
        assert not line.rstrip().endswith(("\\", "`", "^")), line
        assert "<<" not in line and "printf" not in line, line
        assert not re.search(r"\|\s*gam(\.cmd)?\s", line), line


def test_every_gam_example_names_a_real_subcommand():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    invocations = [
        re.split(r"\s+", line.split("gam", 1)[1].strip(" '\""), 1)[0]
        for line in _code_lines(text, "bash", "bat", "powershell")
        if re.match(r"^(cmd /c ')?gam ", line)
    ]
    assert invocations
    assert set(invocations) <= GAM_SUBCOMMANDS, set(invocations) - GAM_SUBCOMMANDS


def test_every_non_global_entry_point_is_documented_with_its_requirement():
    text = (SKILL_DIR / "SKILL.md").read_text(encoding="utf-8")
    prereqs = text.split("## Prerequisites", 1)[1].split("\n## ", 1)[0]
    for entry in ("npx git-as-memory", "python -m git_as_memory.cli"):
        row = next((l for l in prereqs.splitlines() if l.startswith(f"| `{entry}`")), None)
        assert row, f"{entry} must be listed with its requirement"
        assert f"`{entry} list" in row, f"{entry} row must show a real command, not just --help"
