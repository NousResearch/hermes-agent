"""Tests for the three guards added so skill drift cannot regenerate itself:

1. ``reference-not-indexed`` / ``reference-count-mismatch`` - a reference file nothing indexes is
   loaded by nobody, and a declared count that disagrees with its own list is the signature of a file
   that arrived after the index was written.
2. ``oversized-body`` past the HARD ceiling - the same 95,000 limit skill-health-check.py enforces.
3. ``_skill_md_ceiling_error`` - a RATCHET, not a wall: refuse a write that makes an over-ceiling
   SKILL.md larger, allow one that shrinks it (otherwise the extraction that is the only way back
   under the ceiling could never run).
4. ``_index_reference`` - names a just-written reference in INDEX.md and bumps the declared count,
   preserving the file's own line endings, and inventing nothing when there is no index.
"""

from tools.skill_linter import (
    ERROR,
    WARNING,
    lint_content,
)

MINIMAL = "---\nname: s\ndescription: D.\n---\n\n# S\n\n## When to Use\n\n- always\n"


def _refs_skill(tmp_path, index_body, files):
    skill = tmp_path / "references"
    skill.mkdir()
    (skill / "INDEX.md").write_text(index_body, encoding="utf-8", newline="")
    for name, body in files.items():
        (skill / name).write_text(body, encoding="utf-8", newline="")
    return tmp_path


def _rules(path):
    return {f.rule: f for f in lint_content(MINIMAL, skill_dir=path)}


def test_unindexed_reference_is_an_error(tmp_path):
    d = _refs_skill(tmp_path,
                    "1 file(s).\n\n- [`a.md`](a.md) - a\n",
                    {"a.md": "# A\n", "orphan.md": "# Orphan\n"})
    found = _rules(d)
    assert "reference-not-indexed" in found
    assert found["reference-not-indexed"].severity == ERROR
    assert "orphan.md" in found["reference-not-indexed"].message


def test_fully_indexed_references_are_clean(tmp_path):
    d = _refs_skill(tmp_path,
                    "2 file(s).\n\n- [`a.md`](a.md) - a\n- [`b.md`](b.md) - b\n",
                    {"a.md": "# A\n", "b.md": "# B\n"})
    found = _rules(d)
    assert "reference-not-indexed" not in found
    assert "reference-count-mismatch" not in found


def test_declared_count_that_contradicts_the_list_is_an_error(tmp_path):
    d = _refs_skill(tmp_path, "9 file(s).\n\n- [`a.md`](a.md) - a\n", {"a.md": "# A\n"})
    assert "reference-count-mismatch" in _rules(d)


def test_body_over_the_hard_ceiling_is_an_error():
    body = "# S\n\n## When to Use\n\n" + ("x" * 96_000)
    findings = [f for f in lint_content(body) if f.rule == "oversized-body"]
    assert findings and findings[0].severity == ERROR


def test_body_past_the_soft_budget_is_only_a_warning():
    body = "# S\n\n## When to Use\n\n" + ("x" * 30_000)
    findings = [f for f in lint_content(body) if f.rule == "oversized-body"]
    assert findings and findings[0].severity == WARNING


def test_small_body_produces_no_oversized_finding():
    body = "# S\n\n## When to Use\n\n" + ("x" * 5_000)
    assert not [f for f in lint_content(body) if f.rule == "oversized-body"]


# --- the ratchet -------------------------------------------------------------------------------

def test_ceiling_refuses_a_growing_write():
    from tools.skill_manager_tool import _skill_md_ceiling_error
    assert _skill_md_ceiling_error(0, 96_000)          # creating one over the ceiling
    assert _skill_md_ceiling_error(96_000, 99_000)     # making a bad file worse
    assert _skill_md_ceiling_error(94_000, 96_000)     # crossing the line


def test_ceiling_allows_a_shrinking_write_even_while_over():
    from tools.skill_manager_tool import _skill_md_ceiling_error
    assert _skill_md_ceiling_error(96_000, 95_000) is None
    assert _skill_md_ceiling_error(110_000, 100_000) is None
    assert _skill_md_ceiling_error(94_000, 90_000) is None


# --- index maintenance on write ----------------------------------------------------------------

def test_index_reference_appends_entry_and_bumps_count(tmp_path):
    from tools.skill_manager_tool import _index_reference
    d = _refs_skill(tmp_path, "2 file(s).\n\n- [`a.md`](a.md) — a\n- [`b.md`](b.md) — b\n",
                    {"a.md": "# A\n", "b.md": "# B\n"})
    rep = _index_reference(d, "references/c.md", "# C topic\n\nbody\n")
    assert rep["index_entry_appended"] == "- [`c.md`](c.md) — C topic"
    text = (d / "references" / "INDEX.md").read_text(encoding="utf-8")
    assert "- [`c.md`](c.md) — C topic" in text
    assert "3 file(s)." in text


def test_index_reference_is_idempotent(tmp_path):
    from tools.skill_manager_tool import _index_reference
    d = _refs_skill(tmp_path, "1 file(s).\n\n- [`a.md`](a.md) - a\n", {"a.md": "# A\n"})
    assert _index_reference(d, "references/c.md", "# C\n")
    assert _index_reference(d, "references/c.md", "# C\n") == {}
    assert (d / "references" / "INDEX.md").read_text(encoding="utf-8").count("c.md") == 2  # entry only


def test_index_reference_preserves_crlf(tmp_path):
    from tools.skill_manager_tool import _index_reference
    d = _refs_skill(tmp_path, "1 file(s).\r\n\r\n- [`a.md`](a.md) - a\r\n", {"a.md": "# A\r\n"})
    _index_reference(d, "references/c.md", "# C\n")
    raw = (d / "references" / "INDEX.md").read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n")      # every newline is still CRLF
    assert b"\r\r" not in raw


def test_index_reference_reports_a_missing_index_and_invents_nothing(tmp_path):
    from tools.skill_manager_tool import _index_reference
    d = tmp_path / "references"
    d.mkdir()
    (d / "a.md").write_text("# A\n", encoding="utf-8")
    rep = _index_reference(tmp_path, "references/b.md", "# B\n")
    assert "index_missing" in rep
    assert not (d / "INDEX.md").exists()


def test_index_reference_ignores_non_reference_paths(tmp_path):
    from tools.skill_manager_tool import _index_reference
    d = _refs_skill(tmp_path, "1 file(s).\n\n- [`a.md`](a.md) - a\n", {"a.md": "# A\n"})
    assert _index_reference(d, "templates/x.md", "# X\n") == {}