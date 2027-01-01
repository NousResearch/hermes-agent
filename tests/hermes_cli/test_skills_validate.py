import argparse
import json

import pytest
from io import StringIO

from rich.console import Console

from hermes_cli.skills_validate import do_validate


def test_do_validate_prints_bundled_skill_issues(tmp_path):
    skill_dir = tmp_path / "productivity" / "slides"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: slides
related_skills: [missing-helper]
---

Run `python scripts/missing.py`.
""",
        encoding="utf-8",
    )
    out = StringIO()
    console = Console(file=out, force_terminal=False, color_system=None, width=140)

    success = do_validate(bundled=True, bundled_dir=tmp_path, console=console)

    output = out.getvalue()
    assert success is True
    assert "Bundled skill validation found 2 issue(s)" in output
    assert "slides" in output
    assert "missing-file-reference" in output
    assert "unknown-related-skill" in output


def test_do_validate_requires_scope(tmp_path):
    out = StringIO()
    console = Console(file=out, force_terminal=False, color_system=None)

    success = do_validate(bundled=False, bundled_dir=tmp_path, console=console)

    assert success is False
    assert "--bundled" in out.getvalue()


def test_do_validate_can_run_selected_checks(tmp_path):
    skill_dir = tmp_path / "productivity" / "slides"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: slides
related_skills: [missing-helper]
---

Run `python scripts/missing.py`.
""",
        encoding="utf-8",
    )
    out = StringIO()
    console = Console(file=out, force_terminal=False, color_system=None, width=140)

    success = do_validate(
        bundled=True,
        bundled_dir=tmp_path,
        checks=["related-skills"],
        console=console,
    )

    output = out.getvalue()
    assert success is True
    assert "unknown-related-skill" in output
    assert "missing-file-reference" not in output


def _validate_json(capsys, *options):
    from hermes_cli.skills_hub import skills_command
    from hermes_cli.subcommands.skills import build_skills_parser

    parser = argparse.ArgumentParser()
    build_skills_parser(parser.add_subparsers(), cmd_skills=skills_command)
    args = parser.parse_args(["skills", "validate", "--json", *options])
    status = args.func(args)
    return status, json.loads(capsys.readouterr().out)


def test_shipped_names_are_lookup_only(tmp_path, monkeypatch, capsys):
    bundled = tmp_path / "skills"
    optional = tmp_path / "optional-skills"
    monkeypatch.setenv("HERMES_BUNDLED_SKILLS", str(bundled))
    monkeypatch.setenv("HERMES_OPTIONAL_SKILLS", str(optional))
    for root, name, related in (
        (optional, "excalidraw", "ignored"),
        (bundled, "p5js", "excalidraw, missing"),
    ):
        path = root / "creative" / name / "SKILL.md"
        path.parent.mkdir(parents=True)
        path.write_text(
            f"---\nname: {name}\nrelated_skills: [{related}]\n---\n", encoding="utf-8-sig"
        )
    status, issues = _validate_json(capsys, "--bundled", "--check", "related-skills")
    assert status is None
    assert [(i["path"], i["target"]) for i in issues] == [
        ("creative/p5js/SKILL.md", "missing")
    ]
    assert _validate_json(capsys, "--bundled", "--check", "local-file-references") == (
        None,
        [],
    )


@pytest.mark.parametrize("case", ["scope", "check", "missing", "file"])
def test_validate_reports_invocation_and_discovery_errors(
    case, tmp_path, monkeypatch, capsys
):
    root = tmp_path / "skills"
    if case == "file":
        root.touch()
    elif case != "missing":
        root.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_SKILLS", str(root))
    options = [] if case == "scope" else ["--bundled"]
    if case == "check":
        options.extend(["--check", "unknown"])
    status, payload = _validate_json(capsys, *options)
    assert status == 1
    assert payload["error"]
