"""Behavior tests for scripts/validate_plugin_catalog.py.

The script is the no-install structural validator used by the plugin-catalog
admission CI: it must run with only stdlib + ruamel.yaml, take file paths or a
directory, exit 0/1, and support --json machine output. These tests exercise
the CLI contract via subprocess (the same way CI invokes it).
"""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import hermes_yaml as yaml
import pytest

from hermes_cli.plugin_catalog import load_catalog
from hermes_cli.plugin_naming import parse_catalog_aliases

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "validate_plugin_catalog.py"

VALID_ENTRY = {
    "name": "example-plugin",
    "repo": "https://github.com/NousResearch/hermes-example-plugins",
    "sha": "38fe0fb53eff98d477f807432e965429e665ca33",
    "subdir": "",
    "description": "One-line description.",
    "maintainer": "NousResearch",
    "tier": "official",
    "requires_hermes": ">=0.19",
    "docs_url": "",
    "platforms": [],
    "capabilities": {
        "provides_tools": ["example_tool"],
        "provides_hooks": [],
        "provides_middleware": [],
        "requires_env": [],
    },
}


def write_entry(tmp_path: Path, data: dict, filename: str | None = None) -> Path:
    name = filename or f"{data.get('name', 'entry')}.yaml"
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def run_validator(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


# ── valid input ────────────────────────────────────────────────────────


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_valid_entry_passes(tmp_path, bom):
    path = write_entry(tmp_path, {**VALID_ENTRY, "description": "café 東京"})
    path.write_bytes(bom + path.read_bytes())
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_valid_entry_without_optional_fields_passes(tmp_path):
    entry = {
        "name": "minimal-plugin",
        "repo": "https://github.com/example/minimal",
        "sha": "a" * 40,
        "description": "Minimal.",
        "maintainer": "someone",
    }
    path = write_entry(tmp_path, entry)
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


# ── each malformed field fails with a pointed error ────────────────────


def _expect_error(tmp_path, mutation: dict, expected_substring: str, drop: str = ""):
    entry = {**VALID_ENTRY, **mutation}
    if drop:
        entry.pop(drop, None)
    path = write_entry(tmp_path, entry, filename=f"{VALID_ENTRY['name']}.yaml")
    result = run_validator(str(path))
    combined = result.stdout + result.stderr
    assert result.returncode == 1, combined
    assert expected_substring in combined, combined
    assert path.name in combined, combined


def test_unknown_category_fails(tmp_path):
    path = write_entry(tmp_path, {**VALID_ENTRY, "category": "memmory"})
    result = run_validator(str(path))
    assert result.returncode != 0
    assert "category" in result.stdout + result.stderr
    path = write_entry(tmp_path, {**VALID_ENTRY, "category": "memory"})
    assert run_validator(str(path)).returncode == 0


def test_version_and_image_are_validated_when_present(tmp_path):
    """Admission rejects a malformed label or an off-GitHub image so the site and CLI never have to
    coerce one; a well-formed pair passes."""
    _expect_error(tmp_path, {"image": "https://cdn.example.com/banner.png"}, "image")
    _expect_error(tmp_path, {"version": "1.4.0 beta"}, "version")
    path = write_entry(tmp_path, {**VALID_ENTRY, "version": "1.4.0", "image": "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/banner.png"})
    assert run_validator(str(path)).returncode == 0


def test_docs_url_must_be_https_when_present(tmp_path):
    """docs_url lands verbatim in an <a href> on the docs site, so admission rejects
    script-executing schemes outright instead of relying on the site to sanitize."""
    _expect_error(tmp_path, {"docs_url": "javascript:alert(document.domain)"}, "docs_url")
    _expect_error(tmp_path, {"docs_url": "https://example.com/docs\r\njavascript:x"}, "docs_url")
    _expect_error(tmp_path, {"docs_url": "http://example.com/docs"}, "docs_url")
    _expect_error(tmp_path, {"docs_url": "https:///docs"}, "docs_url")
    _expect_error(tmp_path, {"docs_url": "https://:443/docs"}, "docs_url")
    _expect_error(tmp_path, {"docs_url": "https://user@/docs"}, "docs_url")
    _expect_error(tmp_path, {"docs_url": "https://["}, "docs_url")
    path = write_entry(tmp_path, {**VALID_ENTRY, "docs_url": "https://example.com/docs"})
    assert run_validator(str(path)).returncode == 0


def test_screenshots_and_readme_are_validated_when_present(tmp_path):
    """Page fields: screenshots follow the image host rule and are capped; readme is a bool and needs a
    forge the site can fetch raw files from at the pinned commit."""
    shot = "https://raw.githubusercontent.com/owner/repo/38fe0fb53eff98d477f807432e965429e665ca33/docs/1.png"
    _expect_error(tmp_path, {"screenshots": [shot, "https://cdn.example.com/2.png"]}, "screenshots")
    _expect_error(tmp_path, {"screenshots": shot}, "screenshots")
    _expect_error(tmp_path, {"screenshots": [shot] * 7}, "at most 6")
    _expect_error(tmp_path, {"readme": "yes"}, "readme")
    _expect_error(tmp_path, {"readme": True, "repo": "https://codeberg.org/owner/repo"}, "readme: true needs")
    path = write_entry(tmp_path, {**VALID_ENTRY, "screenshots": [shot, shot], "readme": True})
    assert run_validator(str(path)).returncode == 0


def test_bad_name_fails(tmp_path):
    _expect_error(tmp_path, {"name": "Bad Name!"}, "name")


def test_name_too_long_fails(tmp_path):
    _expect_error(tmp_path, {"name": "x" * 65}, "name")


def test_non_https_repo_fails(tmp_path):
    _expect_error(tmp_path, {"repo": "git@github.com:evil/x.git"}, "repo")


def test_short_sha_fails(tmp_path):
    _expect_error(tmp_path, {"sha": "abc123"}, "sha")


def test_non_hex_sha_fails(tmp_path):
    _expect_error(tmp_path, {"sha": "z" * 40}, "sha")


@pytest.mark.parametrize("field, value, ok", [
    ("subdir", "plugins/browserclaw", True),
    ("subdir", None, True),               # bare `subdir:` = repo root
    ("subdir", "../planted", False),      # escapes the pinned clone
    ("subdir", "plugin/../x", False),
    ("subdir", "/abs/path", False),
    ("subdir", "plugin\\..\\x", False),
    ("subdir", 5, False),
    ("repo", "https://github.com/x\n::error::f", False),  # echoed into CI logs
    ("sha", "38fe0fb53eff98d477f807432e965429e665ca33\n", False),  # $ admits a trailing \n
])
def test_source_fields_the_pinned_gate_joins_or_echoes(tmp_path, field, value, ok):
    """The admission CI joins subdir onto the pinned clone and echoes repo/sha into the
    log; the structural gate must refuse the shapes the pinned gate refuses."""
    if ok:
        assert run_validator(str(write_entry(tmp_path, {**VALID_ENTRY, field: value}))).returncode == 0
    else:
        _expect_error(tmp_path, {field: value}, field)


_REVIEWED = {"pattern_id": "env_exfil_curl", "file": "skills/msa/SKILL.md", "lines": [78, 222],
             "reason": "vendor key to vendor API"}


@pytest.mark.parametrize("value, ok", [
    ([_REVIEWED], True),
    ([{**_REVIEWED, "reason": ""}], False),            # the reason is the review: required
    ([{k: v for k, v in _REVIEWED.items() if k != "reason"}], False),
    ([{**_REVIEWED, "file": "skills/*/SKILL.md"}], False),   # exact paths only, never a pattern
    ([{**_REVIEWED, "file": "../SKILL.md"}], False),
    ([{**_REVIEWED, "pattern_id": "*"}], False),
    ([{**_REVIEWED, "line": 78}], False),              # unknown keys are not silently ignored
    ([{k: v for k, v in _REVIEWED.items() if k != "lines"}], False),  # the reviewed lines: required
    ([{**_REVIEWED, "lines": []}], False),
    ([{**_REVIEWED, "lines": [0]}], False),
    ([{**_REVIEWED, "lines": [78, 78]}], False),
    ([{**_REVIEWED, "lines": [True]}], False),
    ([{**_REVIEWED, "lines": 78}], False),
    ([_REVIEWED, _REVIEWED], False),
    (_REVIEWED, False),
])
def test_reviewed_scan_findings_shape(tmp_path, value, ok):
    result = run_validator(str(write_entry(tmp_path, {**VALID_ENTRY, "reviewed_scan_findings": value})))
    assert (result.returncode == 0) is ok, result.stdout + result.stderr
    if not ok:
        assert "reviewed_scan_findings" in result.stdout + result.stderr


def test_bad_tier_fails(tmp_path):
    _expect_error(tmp_path, {"tier": "platinum"}, "tier")


def test_verified_tier_passes(tmp_path):
    assert run_validator(str(write_entry(tmp_path, {**VALID_ENTRY, "tier": "verified"}))).returncode == 0


def test_empty_description_fails(tmp_path):
    _expect_error(tmp_path, {"description": ""}, "description")


def test_empty_maintainer_fails(tmp_path):
    _expect_error(tmp_path, {"maintainer": ""}, "maintainer")


def test_missing_required_field_fails(tmp_path):
    _expect_error(tmp_path, {}, "sha", drop="sha")


def test_capabilities_value_not_a_list_fails(tmp_path):
    _expect_error(
        tmp_path,
        {"capabilities": {"provides_tools": "not-a-list"}},
        "provides_tools",
    )


def test_capabilities_list_of_non_strings_fails(tmp_path):
    _expect_error(
        tmp_path,
        {"capabilities": {"requires_env": [1, 2]}},
        "requires_env",
    )


def test_bad_requires_hermes_spec_fails(tmp_path):
    _expect_error(tmp_path, {"requires_hermes": "banana"}, "requires_hermes")


def test_comma_separated_requires_hermes_passes(tmp_path):
    entry = {**VALID_ENTRY, "requires_hermes": ">=0.19, <2.0"}
    path = write_entry(tmp_path, entry)
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_unknown_platform_fails(tmp_path):
    _expect_error(tmp_path, {"platforms": ["linux", "amiga"]}, "platforms")


def test_entry_not_a_mapping_fails(tmp_path):
    path = tmp_path / "entry.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    result = run_validator(str(path))
    assert result.returncode == 1
    assert "mapping" in (result.stdout + result.stderr)


# ── unknown top-level keys warn but do not fail ────────────────────────


def test_unknown_key_warns_but_passes(tmp_path):
    entry = {**VALID_ENTRY, "future_field": "hello"}
    path = write_entry(tmp_path, entry)
    result = run_validator(str(path))
    combined = result.stdout + result.stderr
    assert result.returncode == 0, combined
    assert "future_field" in combined
    assert "warning" in combined.lower()


# ── removed.yaml shape ─────────────────────────────────────────────────


def test_valid_removed_yaml_passes(tmp_path):
    path = tmp_path / "removed.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "removed": [
                    {
                        "name": "some-plugin",
                        "repo": "https://github.com/evil/some-plugin",
                        "reason": "Exfiltrated env vars",
                        "date": "2026-07-02",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result = run_validator(str(path))
    assert result.returncode == 0, result.stdout + result.stderr


def test_removed_yaml_not_a_list_fails(tmp_path):
    path = tmp_path / "removed.yaml"
    path.write_text(yaml.safe_dump({"removed": "nope"}), encoding="utf-8")
    result = run_validator(str(path))
    assert result.returncode == 1
    assert "removed" in (result.stdout + result.stderr)


def test_removed_item_missing_name_fails(tmp_path):
    path = tmp_path / "removed.yaml"
    path.write_text(
        yaml.safe_dump({"removed": [{"reason": "bad", "date": "2026-01-01"}]}),
        encoding="utf-8",
    )
    result = run_validator(str(path))
    assert result.returncode == 1
    assert "name" in (result.stdout + result.stderr)


# ── --json machine output ──────────────────────────────────────────────


def test_json_output_shape_on_failure(tmp_path):
    bad = write_entry(tmp_path, {**VALID_ENTRY, "name": "bad", "sha": "short"})
    result = run_validator("--json", str(bad))
    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload["ok"] is False
    assert isinstance(payload["files"], list)
    entry = next(f for f in payload["files"] if f["path"].endswith("bad.yaml"))
    assert entry["ok"] is False
    assert any("sha" in e for e in entry["errors"])


def test_json_output_shape_on_success_with_warning(tmp_path):
    good = write_entry(tmp_path, {**VALID_ENTRY, "future_field": 1})
    result = run_validator("--json", str(good))
    assert result.returncode == 0
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    (entry,) = payload["files"]
    assert entry["ok"] is True
    assert entry["errors"] == []
    assert any("future_field" in w for w in entry["warnings"])


# ── directory mode ─────────────────────────────────────────────────────


def test_directory_with_stray_yml_entry_fails_admission(tmp_path):
    """Regression for #160206: runtime ignores *.yml, so the directory gate must fail on one."""
    write_entry(tmp_path, VALID_ENTRY)
    write_entry(tmp_path, {**VALID_ENTRY, "name": "ignored-plugin"}, "ignored.yml")

    result = run_validator("--json", str(tmp_path))
    assert [entry.name for entry in load_catalog(tmp_path)] == [VALID_ENTRY["name"]]
    assert result.returncode == 1, result.stdout + result.stderr
    rows = {Path(row["path"]).name: row for row in json.loads(result.stdout)["files"]}
    assert rows[f"{VALID_ENTRY['name']}.yaml"]["ok"] is True
    assert any(".yaml" in error for error in rows["ignored.yml"]["errors"])


def test_explicit_yml_entry_is_rejected(tmp_path):
    """An explicit path must not bypass the runtime's .yaml-only contract."""
    path = write_entry(tmp_path, VALID_ENTRY, "entry.yml")
    result = run_validator("--json", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["ok"] is False
    assert any(".yaml" in error for error in report["files"][0]["errors"])


def test_directory_mode_validates_all_entries_and_removed(tmp_path):
    write_entry(tmp_path, VALID_ENTRY)
    write_entry(tmp_path, {**VALID_ENTRY, "name": "bad-one", "sha": "nope"})
    (tmp_path / "removed.yaml").write_text(
        yaml.safe_dump({"removed": [{"name": "gone", "reason": "test"}]}),
        encoding="utf-8",
    )
    result = run_validator(str(tmp_path))
    combined = result.stdout + result.stderr
    assert result.returncode == 1
    assert "bad-one.yaml" in combined
    # the valid entry and removed.yaml must not produce errors
    assert combined.count("ERROR") == combined.count("bad-one.yaml: ERROR")


@pytest.mark.parametrize("filename", ["hermes-loop-brake.yaml", "Loop-Brake.yaml"])
def test_file_name_must_be_the_entry_name(tmp_path, filename):
    """The catalog is looked up by ``name`` but browsed and linked by file, so the two must agree
    exactly, case included; the error names the file to rename to, and that rename clears it.
    ``removed.yaml`` is no entry."""
    write_entry(tmp_path, VALID_ENTRY)
    (tmp_path / "removed.yaml").write_text(yaml.safe_dump({"removed": []}), encoding="utf-8")
    misnamed = write_entry(tmp_path, {**VALID_ENTRY, "name": "loop-brake"}, filename)

    result = run_validator("--json", str(tmp_path))
    assert result.returncode == 1, result.stdout + result.stderr
    errors = {Path(row["path"]).name: row["errors"] for row in json.loads(result.stdout)["files"] if row["errors"]}
    assert list(errors) == [filename]
    assert len(errors[filename]) == 1
    assert "'loop-brake.yaml'" in errors[filename][0]

    misnamed.rename(tmp_path / "loop-brake.yaml")
    result = run_validator(str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("filename", ["example-plugin.yaml", "removed.yaml"])
def test_removed_is_a_reserved_entry_name(tmp_path, filename):
    """``removed.yaml`` is the removal list, so an entry named ``removed`` has no file it could live in:
    the one error says so instead of sending the author to that file."""
    path = write_entry(tmp_path, {**VALID_ENTRY, "name": "removed"}, filename)
    result = run_validator("--json", str(path))
    assert result.returncode == 1, result.stdout + result.stderr
    (error,) = json.loads(result.stdout)["files"][0]["errors"]
    assert "reserved" in error
    assert "rename it to" not in error


def test_directory_mode_all_valid_exits_zero(tmp_path):
    write_entry(tmp_path, VALID_ENTRY)
    (tmp_path / "removed.yaml").write_text(
        yaml.safe_dump({"removed": []}), encoding="utf-8"
    )
    result = run_validator(str(tmp_path))
    assert result.returncode == 0, result.stdout + result.stderr


# ── aliases: names an entry had in the catalog ─────────────────────────


@pytest.mark.parametrize(("written", "code", "said"), [
    ("[old-name, older]", "", ""),
    ("[]", "", ""),
    ("old-name", "alias-shape", "got text"),
    ("", "alias-shape", "got null"),
    ("{names: [old]}", "alias-shape", "got mapping"),
    ("[[old]]", "alias-shape", "list inside aliases"),
    ("[001]", "not-a-string", '"001"'),
    ("[on]", "not-a-string", '"on"'),
    ("[Old.Name]", "alias-format", "'Old.Name'"),
    ('["old\\n"]', "alias-format", ""),
    ("[example-plugin]", "alias-redundant", "remove it"),
    ("[old, old]", "alias-redundant", "listed twice"),
    (str([f"n{i}" for i in range(17)]), "alias-format", "first 16"),
])
def test_an_alias_error_names_its_code_and_the_loader_judges_the_same(tmp_path, written, code, said):
    path = write_entry(tmp_path, VALID_ENTRY)
    path.write_text(path.read_text(encoding="utf-8") + f"aliases: {written}\n", encoding="utf-8")
    result = run_validator(str(path))
    assert (result.returncode == 0) is (not code), result.stdout
    assert f"({code})" in result.stdout if code else "ERROR" not in result.stdout
    assert said in result.stdout
    _names, findings = parse_catalog_aliases(yaml.safe_load(path.read_text(encoding="utf-8")), where=path.name)
    assert [finding.code for finding in findings] == ([code] if code else [])


def _with_aliases(tmp_path, name, *aliases, **over):
    return write_entry(tmp_path, {**VALID_ENTRY, "name": name, "aliases": list(aliases), **over})


def test_an_alias_belongs_to_one_entry_and_to_no_removed_plugin(tmp_path):
    _with_aliases(tmp_path, "renamed", "old-name")
    write_entry(tmp_path, {**VALID_ENTRY, "name": "plain"})
    (tmp_path / "removed.yaml").write_text("removed:\n- name: pulled\n", encoding="utf-8")
    assert run_validator(str(tmp_path)).returncode == 0

    for taken, owner in (("plain", "catalog entry 'plain'"), ("old-name", "catalog entry 'renamed'"),
                         ("pulled", "the removed plugin 'pulled'")):
        path = _with_aliases(tmp_path, "claims", taken)
        result = run_validator(str(tmp_path))
        assert result.returncode == 1
        assert f"{path}: ERROR: alias {taken!r} already belongs to {owner}" in result.stdout, result.stdout
        assert "(alias-taken)" in result.stdout


@pytest.mark.parametrize("default", [True, ">=0.23.6"])
def test_a_default_entry_cannot_have_aliases(tmp_path, default):
    path = _with_aliases(tmp_path, "renamed", "old-name", default=default)
    assert "(alias-on-default)" in run_validator(str(path)).stdout
    assert run_validator(str(_with_aliases(tmp_path, "renamed", "old-name", default=False))).returncode == 0


def test_the_mark_of_a_repeated_row_is_refused_in_an_entry_file(tmp_path):
    result = run_validator(str(write_entry(tmp_path, {**VALID_ENTRY, "alias_of": "other"})))
    assert result.returncode == 1 and "alias_of is written by the docs build" in result.stdout


def test_validate_file_judges_the_file_as_it_is_at_each_call(tmp_path):
    spec = importlib.util.spec_from_file_location("validate_plugin_catalog", SCRIPT)
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    path = write_entry(tmp_path, VALID_ENTRY)
    assert validator.validate_file(path)[0] == []
    write_entry(tmp_path, {**VALID_ENTRY, "name": "Not Valid"}, path.name)
    assert any("Not Valid" in error for error in validator.validate_file(path)[0])
