"""Contracts for the agent-facing docs lint (scripts/ci/check_agent_docs.py).

The lint exists to replace prose rules, so it needs its own behaviour tests: a check
that silently stops firing is worse than the paragraph it replaced.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "check_agent_docs", REPO / "scripts" / "ci" / "check_agent_docs.py")
assert _SPEC and _SPEC.loader
cad = importlib.util.module_from_spec(_SPEC)
sys.modules["check_agent_docs"] = cad
_SPEC.loader.exec_module(cad)


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return tmp_path


def test_size_check_flags_doc_over_delivery_cap(tmp_path):
    doc = "x" * (cad.HINT_CHAR_CAP + 1)
    root = _tree(tmp_path, {"AGENTS.md": doc, "agent/mod.py": "x = 1\n"})
    findings = cad.check_size([root / "AGENTS.md"], root, {})
    assert [f["check"] for f in findings] == ["size"]


def test_size_ratchet_blocks_growth_but_allows_shrink(tmp_path):
    root = _tree(tmp_path, {"agent/AGENTS.md": "abcd"})
    doc = root / "agent" / "AGENTS.md"
    baseline = {"agents_md_chars": {"agent/AGENTS.md": 4}}
    assert cad.check_size([doc], root, baseline) == []
    doc.write_text("abcdef", encoding="utf-8")
    assert cad.check_size([doc], root, baseline)[0]["check"] == "size-growth"


def test_path_drift_flags_missing_repo_path(tmp_path):
    root = _tree(tmp_path, {
        "AGENTS.md": "See `agent/gone.py` and `agent/here.py`.\n",
        "agent/here.py": "x = 1\n",
    })
    findings, _ = cad.check_paths([root / "AGENTS.md"], root)
    details = [f["detail"] for f in findings]
    assert "`agent/gone.py` does not resolve" in details
    assert not any("here.py" in d for d in details)


def test_placeholder_paths_are_not_claims(tmp_path):
    root = _tree(tmp_path, {
        "AGENTS.md": "Use `<stem>_<topic>.py`, `tools/your_tool.py`, and `apps/x/.../y.ts`.\n",
        "agent/mod.py": "x = 1\n",
    })
    findings, _ = cad.check_paths([root / "AGENTS.md"], root)
    assert findings == []


def test_hermes_literal_flags_path_builder_only(tmp_path):
    root = _tree(tmp_path, {"agent/mod.py": (
        '"""Docs mention ~/.hermes/config.yaml in prose."""\n'
        'from pathlib import Path\n'
        'PROSE = "~/.hermes is where state lives"\n'
        'HOME = Path("~/.hermes")\n'
    )})
    files = cad.python_files(root)
    findings = cad.check_hermes_literal(root, files, {})
    assert len(findings) == 1 and findings[0]["line"] == 4


def test_argv_check_ignores_flag_presence_and_own_argv(tmp_path):
    root = _tree(tmp_path, {"agent/mod.py": (
        'import sys\n'
        'a = "--help" in sys.argv\n'
        'b = "serve" in cmdline\n'
    )})
    findings = cad.check_argv(root, cad.python_files(root), {})
    assert len(findings) == 1 and "serve" in findings[0]["detail"]


def test_ladder_counter_reports_one_per_chain(tmp_path):
    body = "".join(f'    elif kind == "k{i}":\n        return {i}\n' for i in range(6))
    src = 'def f(kind):\n    if kind == "k0":\n        return 0\n' + body
    root = _tree(tmp_path, {"agent/mod.py": src})
    count, first = cad._ladder_count(root / "agent" / "mod.py")
    assert count == 1 and first >= 1


def test_table_dispatch_is_not_a_ladder(tmp_path):
    src = (
        'def f(kind):\n'
        '    table = {"a": 1, "b": 2, "c": 3, "d": 4}\n'
        '    if kind == "a":\n        return 1\n'
        '    elif kind == "b":\n        return 2\n'
        '    return table.get(kind)\n'
    )
    root = _tree(tmp_path, {"agent/mod.py": src})
    assert cad._ladder_count(root / "agent" / "mod.py")[0] == 0


def test_test_source_read_is_flagged(tmp_path):
    root = _tree(tmp_path, {"tests/test_x.py": (
        'from pathlib import Path\n'
        'src = Path("agent/mod.py").read_text()\n'
        'assert "spawn(" in src\n'
    )})
    assert cad._test_source_reads(root) == ["tests/test_x.py:2"]


def test_repo_root_doc_fits_the_delivery_cap():
    root_doc = (REPO / "AGENTS.md").read_text(encoding="utf-8")
    assert len(root_doc) <= cad.HINT_CHAR_CAP, (
        f"root AGENTS.md is {len(root_doc)} chars; agent/subdirectory_hints.py drops the tail "
        f"past {cad.HINT_CHAR_CAP}")
