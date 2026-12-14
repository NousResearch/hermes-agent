"""Contracts for optional-skills/research/parallel-cli/scripts/cohort_table.py (wide-study coverage table)."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "optional-skills" / "research" / "parallel-cli" / "scripts" / "cohort_table.py"
)

COHORT = {
    "intent": "Find pricing and release maturity",
    "required_fields": ["pricing"],
    "maturity_levels": ["announced", "beta", "GA"],
    "evidence_floor": 2,
    "entities": [
        {"id": "acme", "name": "Acme Corp", "aliases": ["ACME Inc"]},
        {"id": "globex", "name": "Globex"},
        {"id": "initech", "name": "Initech"},
    ],
}


def _run(tmp_path, *results, retry=True):
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps(COHORT), encoding="utf-8")
    args = [sys.executable, str(SCRIPT), "--cohort", str(cohort)]
    for i, batch in enumerate(results):
        path = tmp_path / f"results-{i}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in batch), encoding="utf-8")
        args += ["--results", str(path)]
    if retry:
        args += ["--retry-out", str(tmp_path / "retry.json")]
    return subprocess.run(args, capture_output=True, text=True, encoding="utf-8", check=False)


def test_alias_and_failed_lookup_reconcile_before_totals_and_retry_closes_the_gap(tmp_path):
    first = [
        {"entity": "Acme Corp", "status": "ok", "maturity": "beta",
         "fields": {"pricing": "$20/mo"}, "sources": ["https://acme.example/pricing"]},
        {"entity": "acme inc.", "status": "ok", "maturity": "beta",
         "fields": {"pricing": "$20/mo"}, "sources": ["https://news.example/acme"]},
        {"entity": "Globex", "status": "failed", "error": "timeout"},
        {"entity": "Initech", "status": "ok", "maturity": "GA",
         "fields": {"pricing": "free"}, "sources": ["https://initech.example"]},
    ]
    out = _run(tmp_path, first)
    assert out.returncode == 0, out.stderr
    # Three unique entities, not four rows: the alias merged into acme's two sources.
    assert out.stdout.startswith("**1/3 entities complete** · 2 unresolved (1 failed, 1 below-evidence-floor)")
    assert "1 alias merge(s)" in out.stdout
    assert "| globex | Globex | ⚠️ failed |" in out.stdout and "error: timeout" in out.stdout
    assert "| initech | Initech | ⚠️ below-evidence-floor |" in out.stdout and "1/2 sources" in out.stdout
    retry = json.loads((tmp_path / "retry.json").read_text(encoding="utf-8"))
    assert [(e["id"], e["retry_reason"]) for e in retry["entities"]] == [
        ("globex", "failed"), ("initech", "below-evidence-floor")]
    assert "parallel-cli enrich run --data '[{\"entity\": \"Globex\"}, {\"entity\": \"Initech\"}]'" in out.stdout

    second = [
        {"entity": "Globex", "status": "ok", "maturity": "announced",
         "fields": {"pricing": "contact sales"}, "sources": ["https://globex.example", "https://b.example/globex"]},
        {"entity": "Initech", "status": "ok", "maturity": "GA",
         "fields": {"pricing": "free"}, "sources": ["https://review.example/initech"]},
    ]
    done = _run(tmp_path, first, second)
    assert done.stdout.startswith("**3/3 entities complete** · 0 unresolved (none)")
    assert "Targeted retry" not in done.stdout


def test_a_label_naming_two_entities_is_refused(tmp_path):
    clash = {**COHORT, "entities": [*COHORT["entities"], {"id": "acme-eu", "name": "ACME Inc"}]}
    cohort = tmp_path / "cohort.json"
    cohort.write_text(json.dumps(clash), encoding="utf-8")
    (tmp_path / "r.jsonl").write_text("", encoding="utf-8")
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--cohort", str(cohort), "--results", str(tmp_path / "r.jsonl")],
        capture_output=True, text=True, encoding="utf-8", check=False,
    )
    assert out.returncode == 2
    assert "names both 'acme' and 'acme-eu'" in out.stderr
