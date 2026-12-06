"""The pinned-source gate's confinement and field rules, on any POSIX host.

``test_plugin_catalog_ci_confinement.py`` runs the whole workflow step and is Linux-only; these
cases pin the two decisions it rests on: a resolved path must stay inside the pinned clone, and
PR-controlled entry fields are refused before anything uses them.
"""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "ci"))

import catalog_entry_fields as fields
import catalog_validate_pinned_entries as gate

pytestmark = pytest.mark.platforms("posix")


@pytest.fixture
def clone(tmp_path):
    root = tmp_path / "clone"
    (root / "plugin").mkdir(parents=True)
    (root / ".git").mkdir()
    (tmp_path / "outside").mkdir()
    return root


def test_symlink_escaping_the_clone_is_found_behind_an_in_clone_link(clone, tmp_path):
    # plugin/ext -> ../lib is confined; the walk must still reach lib/evil -> outside.
    (clone / "lib").mkdir()
    (clone / "lib" / "evil").symlink_to(tmp_path / "outside")
    (clone / "plugin" / "ext").symlink_to("../lib")
    root = os.path.realpath(clone)
    assert gate.escaping_symlink(root) == f"{root}/lib/evil"
    assert gate.is_confined(f"{root}/plugin/ext", root)
    assert not gate.is_confined(f"{root}/plugin/ext/evil", root)


def test_in_clone_links_and_git_internals_pass(clone, tmp_path):
    (clone / "plugin" / "alias.yaml").symlink_to("plugin.yaml")
    (clone / ".git" / "hook").symlink_to(tmp_path / "outside")
    root = os.path.realpath(clone)
    assert gate.escaping_symlink(root) is None
    assert gate.is_confined(root, root)
    # A sibling sharing the clone's name as a prefix is outside it.
    assert not gate.is_confined(root + "-other", root)


SHA = "a" * 40


@pytest.mark.parametrize("entry, bad", [
    ({"repo": "https://x/y", "sha": SHA, "subdir": "plugin"}, ""),
    ({"repo": "https://x/y", "sha": SHA, "subdir": None}, ""),
    ({"repo": "https://x/y", "sha": SHA, "subdir": "../x"}, "subdir must be a relative path"),
    ({"repo": "https://x/y", "sha": SHA, "subdir": 0}, "subdir must be a string"),
    ({"repo": "file:///x", "sha": SHA}, "repo must be an https:// git URL"),
    ({"repo": "https://x/y\n::error::x", "sha": SHA}, "repo must be an https:// git URL"),
    ({"repo": "https://x/y", "sha": SHA + "\n"}, "sha must be exactly 40 lowercase hex"),
    ({"repo": "https://x/y", "sha": "main"}, "sha must be exactly 40 lowercase hex"),
    ({"repo": "https://x/y", "sha": SHA, "attested_binaries": ["bin/host"]}, ""),
    ({"repo": "https://x/y", "sha": SHA, "attested_binaries": ["../../etc/passwd"]},
     "attested_binaries entry '../../etc/passwd' is not a plain relative path"),
    ({"repo": "https://x/y", "sha": SHA, "attested_binaries": ["/bin/sh"]},
     "attested_binaries entry '/bin/sh' is not a plain relative path"),
    ({"repo": "https://x/y", "sha": SHA, "requires_hermes": ">=0.22.5,<0.23.6"}, ""),
    ({"repo": "https://x/y", "sha": SHA, "requires_hermes": ">=0.1\n::error::x"},
     "requires_hermes must be comparator clauses"),
    ({"repo": "https://x/y", "sha": SHA, "requires_hermes": 0.23}, "requires_hermes must be a string"),
    (["not", "a", "mapping"], "entry yaml must be a mapping"),
    (None, "entry yaml is empty or unparseable"),
])
def test_entry_fields_are_refused_before_use(entry, bad):
    verdict = fields.source_fields(entry)["BAD"]
    assert verdict.startswith(bad) if bad else verdict == ""


ENTRY = "plugin-catalog/fixture.yaml"


def _check(clone, **kwargs):
    root = str(clone)
    return gate._check_readme(ENTRY, root, f"{root}/plugin", "plugin",
                              repo="https://github.com/o/r", sha="a" * 40, **kwargs)


def test_subdir_readme_present_is_silent(clone, capsys):
    (clone / "plugin" / "README.md").write_text("# fixture\n", encoding="utf-8")
    _check(clone)
    assert "::warning" not in capsys.readouterr().out


def test_root_readme_only_warns(clone, capsys):
    (clone / "README.md").write_text("# root\n", encoding="utf-8")
    _check(clone)  # must not raise: the build-time fallback renders the root README
    out = capsys.readouterr().out
    assert out.count("::warning") == 1 and f"file={ENTRY}" in out and "repo-root" in out


def test_no_readme_anywhere_is_rejected(clone):
    with pytest.raises(gate.EntryRejected, match="no README.md in subdir 'plugin'"):
        _check(clone)


def test_zero_byte_readmes_count_as_absent(clone, capsys):
    (clone / "plugin" / "README.md").write_bytes(b"")
    (clone / "README.md").write_bytes(b"")
    with pytest.raises(gate.EntryRejected, match="no README.md"):
        _check(clone)
    # ... but a zero-byte subdir README over a real root README is the warning branch.
    (clone / "README.md").write_text("# root\n", encoding="utf-8")
    _check(clone)
    assert "::warning" in capsys.readouterr().out


def test_readme_opt_out_and_root_entries_are_exempt(clone, capsys):
    _check(clone, readme_opt_out=True)  # readme: false — silent even with no README at all
    root = str(clone)
    gate._check_readme(ENTRY, root, root, "", repo="https://github.com/o/r", sha="a" * 40)
    assert "::warning" not in capsys.readouterr().out


def test_readme_field_is_false_only_for_a_literal_opt_out():
    assert fields.source_fields({"readme": False})["README"] == "false"
    assert fields.source_fields({})["README"] == ""
    assert fields.source_fields({"readme": True})["README"] == ""
    assert fields.source_fields({"readme": "false"})["README"] == ""

