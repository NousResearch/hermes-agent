"""Invariants for scripts/ci/validate_deploy_index.py — the deploy snapshot gate.

Regression context (PR review): deploy-site.yml reused a skills-index snapshot
after checking only the RAW row count against the 1500 floor, but
prepare-catalogs.mjs filters retired sources before publishing (publicationIndex)
and validateFeeds enforces the floor on the FILTERED index. A reused snapshot
with >= 1500 raw rows that retained fewer after the retirement filter passed the
workflow gate and then aborted the deploy at publication time.

These tests pin the contracts:
  1. The gate applies the shared retired-source filter and checks the FILTERED
     count against policy minTotal, matching validate-feeds.mjs.
  2. A snapshot that survives filtering (even with retired rows present) passes.
  3. Staleness, mirror-freshness and malformed-input rejections are preserved.
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import scripts.ci.validate_deploy_index as gate

NOW = datetime.now(UTC)


def _write(tmp_path, data):
    path = tmp_path / "skills-index.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return str(path)


def _snapshot(rows, generated_at=NOW):
    stamp = generated_at.isoformat() if isinstance(generated_at, datetime) else generated_at
    return {"skill_count": len(rows), "generated_at": stamp, "skills": rows}


def _rows(n, source="official"):
    return [{"source": source, "identifier": f"skill-{i}"} for i in range(n)]


def test_reused_snapshot_with_retired_rows_passes_when_retained_count_meets_floor(tmp_path, capsys):
    retained = _rows(1500)
    retired = [
        {"source": "skills.sh", "identifier": "skills-sh/old"},
        {"source": "ClawHub", "identifier": "clawhub/old"},
        {"source": "github", "identifier": "clawhub/prefixed"},
    ]
    path = _write(tmp_path, _snapshot(retained + retired))
    assert gate.validate(path) == 0
    assert "1500 of 1503 skills after the retired-source filter" in capsys.readouterr().out


def test_snapshot_passing_raw_count_but_below_floor_after_filter_is_rejected(tmp_path, capsys):
    retained = _rows(1499)
    retired = [{"source": "skills-sh", "identifier": "x"} for _ in range(50)]
    path = _write(tmp_path, _snapshot(retained + retired))
    assert gate.validate(path) == 1
    assert "1499 of 1549 retained" in capsys.readouterr().err


def test_min_total_is_read_from_the_shared_policy():
    assert gate.POLICY["minTotal"] == 1500
    assert {"skills.sh", "skills-sh", "clawhub"} <= {s.lower() for s in gate.POLICY["retiredSources"]}


def test_retirement_matches_validate_feeds_semantics():
    assert gate.is_retired({"source": " Skills.SH ", "identifier": "x"})
    assert gate.is_retired({"source": "github", "installIdentifier": "ClawHub/repo"})
    assert gate.is_retired({"source": "github", "identifier": "clawhub/repo"})
    # Both identifier and installIdentifier are checked independently.
    assert gate.is_retired({"source": "github", "identifier": "clawhub/bad", "installIdentifier": "github/safe"})
    assert gate.is_retired({"source": "github", "identifier": "skills-sh/o/r/s", "installIdentifier": ""})
    assert gate.is_retired({"source": "github", "identifier": "github/safe", "installIdentifier": "skills-sh/o/r/s"})
    # Client-refused spellings: typo aliases, leading slashes, @owner/slug, and registry URLs.
    for ident in (
        "skils-sh/o/r/s",
        "skils.sh/o/r/s",
        "/skills-sh/o/r/s",
        "//clawhub/slug",
        "  /skils.sh/o/r/s ",
        "@owner/slug",
        "/@owner/slug",
        "http://skills.sh/o/r/s",
        "https://skills.sh/o/r/s",
        "http://www.skills.sh/o/r/s",
        "HTTPS://WWW.CLAWHUB.AI/owner/skills/slug",
        "https://clawhub.ai:443/slug?a=1",
        "https://skills.sh",
    ):
        assert gate.is_retired({"source": "github", "identifier": ident}), ident
    # Typo alias in source field.
    assert gate.is_retired({"source": "skils-sh", "identifier": "github/safe"})
    assert gate.is_retired({"source": "skils.sh", "identifier": "github/safe"})
    # Prose mentions, lookalike hosts, malformed URLs, and adjacent prefixes stay allowed.
    for row in (
        {"source": "github", "identifier": "clawhub-adjacent/repo"},
        {"source": "github", "identifier": "https://evil-skills.sh/x"},
        {"source": "github", "identifier": "https://skills.sh.evil.com/x"},
        {"source": "github", "identifier": "https://sub.skills.sh/x"},
        {"source": "github", "identifier": "https://www.www.skills.sh/x"},
        {"source": "github", "identifier": "http://["},
        {"source": "official", "identifier": "skill"},
        {
            "source": "browse-sh",
            "identifier": "browse-sh/agentpowers.ai/search-skills-plugins-subagents-1at6ii",
            "description": "Search skills (native vs. external like ClawHub and skills.sh).",
        },
        "not-a-dict",
    ):
        assert not gate.is_retired(row), row


def test_retirement_policy_agrees_with_client_refusal_rules():
    from tools.skills_hub_search import _UNSEARCHED_REGISTRIES, source_refusal_notice
    from tools.skills_hub_skillssh import SkillsShSource

    expected_sources = {sid.lower() for sid in _UNSEARCHED_REGISTRIES} | {
        alias.rstrip("/").lower() for alias in SkillsShSource._ID_PREFIX_ALIASES
    }
    assert {s.strip().lower() for s in gate.POLICY["retiredSources"]} == expected_sources
    for host in gate.POLICY["retiredHosts"]:
        assert source_refusal_notice(f"https://{host}/x")
        assert source_refusal_notice(f"https://www.{host}/x")
    assert {"skills.sh", "clawhub.ai"} <= {h.strip().lower() for h in gate.POLICY["retiredHosts"]}

    cases = [
        ("github", "skills-sh/o/r/s"),
        ("github", "skills.sh/o/r/s"),
        ("github", "skils-sh/o/r/s"),
        ("github", "skils.sh/o/r/s"),
        ("github", "/skills-sh/o/r/s"),
        ("github", "//clawhub/slug"),
        ("github", "  /skils.sh/o/r/s "),
        ("github", "clawhub/slug"),
        ("github", "@owner/slug"),
        ("github", "/@owner/slug"),
        ("github", "http://skills.sh/o/r/s"),
        ("github", "https://www.skills.sh/o/r/s"),
        ("github", "https://clawhub.ai/owner/skills/slug"),
        ("github", "HTTPS://WWW.CLAWHUB.AI/owner/skills/slug"),
        ("github", "https://evil-skills.sh/x"),
        ("github", "https://skills.sh.evil.com/x"),
        ("github", "clawhub-adjacent/repo"),
        ("github", "anthropics/skills/skills/pdf"),
        ("github", "skills-sh/"),
        ("github", "clawhub"),
        ("well-known", "https://example.com/.well-known/skills/x"),
        ("browse-sh", "browse-sh/agentpowers.ai/search-skills-plugins-subagents-1at6ii"),
        ("skils-sh", "safe/repo/skill"),
        ("skils.sh", "safe/repo/skill"),
        ("skills.sh", "safe/repo/skill"),
        ("clawhub", "safe-slug"),
    ]
    for source, identifier in cases:
        got = gate.is_retired({"source": source, "identifier": identifier})
        want = bool(source_refusal_notice(identifier, source))
        assert got == want, f"({source!r}, {identifier!r}): is_retired={got}, client={want}"


def test_stale_snapshot_is_rejected(tmp_path, capsys):
    path = _write(tmp_path, _snapshot(_rows(1600), generated_at=NOW - timedelta(hours=27)))
    assert gate.validate(path) == 1
    assert "stale" in capsys.readouterr().err


def test_missing_generated_at_is_rejected(tmp_path, capsys):
    path = _write(tmp_path, _snapshot(_rows(1600), generated_at=None))
    assert gate.validate(path) == 1
    assert "no valid generated_at" in capsys.readouterr().err


def test_snapshot_predating_the_mirror_floor_is_rejected(tmp_path, capsys):
    floor = NOW.isoformat()
    older = (NOW - timedelta(minutes=5)).isoformat()
    path = _write(tmp_path, _snapshot(_rows(1600), generated_at=older))
    assert gate.validate(path, floor) == 1
    assert "predates the published mirror" in capsys.readouterr().err
    # The floor is only meaningful while it is itself not in the future.
    path = _write(tmp_path, _snapshot(_rows(1600), generated_at=older))
    assert gate.validate(path, (NOW + timedelta(hours=1)).isoformat()) == 0


def test_invalid_json_and_missing_skills_list_are_rejected(tmp_path, capsys):
    path = tmp_path / "skills-index.json"
    path.write_text("[{", encoding="utf-8")
    assert gate.validate(str(path)) == 1
    assert "invalid skills index JSON" in capsys.readouterr().err
    path = _write(tmp_path, {"generated_at": NOW.isoformat()})
    assert gate.validate(str(path)) == 1
    assert "skills index too small: missing" in capsys.readouterr().err


def test_mismatched_missing_or_non_int_skill_count_is_rejected(tmp_path, capsys):
    rows = _rows(1600)
    for bad in (1, 1599, None, True, "1600", 1600.0):
        payload = {"generated_at": NOW.isoformat(), "skills": rows}
        if bad is not None:
            payload["skill_count"] = bad
        path = _write(tmp_path, payload)
        assert gate.validate(path) == 1
        assert "skill_count" in capsys.readouterr().err


def test_cli_invocation_exits_nonzero_on_rejected_snapshot(tmp_path):
    import subprocess

    retained = _rows(1499)
    path = _write(tmp_path, _snapshot(retained))
    result = subprocess.run(
        [sys.executable, str(Path(gate.__file__)), path],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "too small" in result.stderr
