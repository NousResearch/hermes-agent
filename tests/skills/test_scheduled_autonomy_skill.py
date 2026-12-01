"""Tests for the scheduled-autonomy bundled skill.

The skill is instructions only; these checks pin the parts a cron run depends on: the three
tiers, the no-workaround rule for BLOCKED results, and the request block the user answers.
"""

from __future__ import annotations

from pathlib import Path

import hermes_yaml as yaml

SKILL_MD = Path(__file__).resolve().parents[2] / "skills" / "productivity" / "scheduled-autonomy" / "SKILL.md"


def _split():
    content = SKILL_MD.read_text(encoding="utf-8")
    _, fm, body = content.split("---", 2)
    return yaml.safe_load(fm), body


def test_frontmatter_names_the_skill():
    fm, _ = _split()
    assert fm["name"] == "scheduled-autonomy"
    assert fm["metadata"]["hermes"]["category"] == "productivity"


def test_three_tiers_are_defined():
    _, body = _split()
    for tier in ("| Free |", "| Needs OK |", "| Never alone |"):
        assert tier in body


def test_blocked_results_are_reported_not_bypassed():
    _, body = _split()
    assert "If a tool result starts with `BLOCKED`, do not reach the same effect another way" in body


def test_request_block_template_is_present():
    _, body = _split()
    assert "### Precisa do seu OK" in body
    assert 'Responda "ok 1", "ok todos" ou "não 2".' in body


def test_skill_keeps_cron_mode_deny():
    _, body = _split()
    assert "`approvals.cron_mode: deny`" in body
    assert "cron_mode: approve" not in body
