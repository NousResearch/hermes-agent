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


def _run(tmp_path, *results, retry=True, extra=(), cohort=COHORT):
    path = tmp_path / "cohort.json"
    path.write_text(json.dumps(cohort), encoding="utf-8")
    args = [sys.executable, str(SCRIPT), "--cohort", str(path)]
    for i, batch in enumerate(results):
        path = tmp_path / f"results-{i}.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in batch), encoding="utf-8")
        args += ["--results", str(path)]
    if retry:
        args += ["--retry-out", str(tmp_path / "retry.json")]
    args += list(extra)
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
    assert "Targeted retry: none" in done.stdout
    # The same --retry-out is rewritten, so nothing already complete stays queued for a paid rerun.
    assert json.loads((tmp_path / "retry.json").read_text(encoding="utf-8"))["entities"] == []


def test_retry_corrections_unicode_names_and_cell_text_reconcile_exactly(tmp_path):
    cohort = {**COHORT, "evidence_floor": 1, "entities": [
        {"id": "tencent", "name": "腾讯"}, {"id": "baidu", "name": "百度"},
        {"id": "pipe", "name": "Foo | Bar"}]}
    first = [
        {"entity": "百度", "status": "ok", "maturity": "GA",
         "fields": {"pricing": "-10"}, "sources": ["https://baidu.example"]},
        {"entity": "腾讯", "status": "ok", "maturity": "production",
         "fields": {"pricing": "10"}, "sources": ["https://tencent.example"]},
        {"entity": "Foo | Bar", "status": "failed", "error": "line one\nline | two"},
        {"entity": "Hooli", "status": "ok"},
    ]
    retry = [{"entity": "腾讯", "status": "ok", "maturity": "ga",
              "fields": {"pricing": "10"}, "sources": ["https://tencent.example/b"]}]
    out = _run(tmp_path, first, retry, cohort=cohort)
    assert out.returncode == 0, out.stderr
    # 百度's result did not complete 腾讯; the rubric-valid retry replaced the off-rubric level.
    assert "| baidu | 百度 | ✅ complete | GA |" in out.stdout
    assert "| tencent | 腾讯 | ✅ complete | ga |" in out.stdout
    assert "| pipe | Foo \\| Bar | ⚠️ failed |" in out.stdout and "error: line one line \\| two |" in out.stdout
    rows = [line for line in out.stdout.splitlines() if line.startswith("| ") and "---" not in line]
    assert len(rows) == 4 and all(line.count(" | ") == 6 for line in rows)
    as_json = json.loads(_run(tmp_path, first, retry, cohort=cohort, extra=["--json"]).stdout)
    assert as_json["off_cohort"] == ["Hooli"]
    signs = [first[0], {**first[0], "fields": {"pricing": "10"}, "sources": ["https://b.example"]}]
    assert "conflict: pricing: '-10' vs '10'" in _run(tmp_path, signs, cohort=cohort).stdout


def test_ambiguous_cohorts_and_malformed_sources_are_refused(tmp_path):
    ok = {"entity": "Globex", "status": "ok", "maturity": "beta", "fields": {"pricing": "x"}}
    cases = {
        "duplicate entity id 'acme'": ({**COHORT, "entities": [*COHORT["entities"], {"id": "acme", "name": "Other"}]}, ok),
        "has no letters or digits": ({**COHORT, "entities": [*COHORT["entities"], {"id": "x", "name": "!!"}]}, ok),
        "must be a list of URLs": (COHORT, {**ok, "sources": "https://globex.example/one"}),
        "is not an http(s) URL": (COHORT, {**ok, "sources": ["globex press release"]}),
    }
    for message, (cohort, record) in cases.items():
        (tmp_path / "cohort.json").write_text(json.dumps(cohort), encoding="utf-8")
        (tmp_path / "r.jsonl").write_text(json.dumps(record), encoding="utf-8")
        out = subprocess.run(
            [sys.executable, str(SCRIPT), "--cohort", str(tmp_path / "cohort.json"), "--results", str(tmp_path / "r.jsonl")],
            capture_output=True, text=True, encoding="utf-8", check=False,
        )
        assert out.returncode == 2 and message in out.stderr, (message, out.stderr)
    for value in (False, None, "", {}, 0):
        out = _run(tmp_path, [{**ok, "sources": value}])
        assert out.returncode == 2 and "must be a list of URLs" in out.stderr
    for floor in (-1, 1.9, True, False, None, "2"):
        out = _run(tmp_path, [ok], cohort={**COHORT, "evidence_floor": floor})
        assert out.returncode == 2 and "evidence_floor" in out.stderr and "Traceback" not in out.stderr
    for record in (None, 0, {**ok, "fields": ["price"]}, {**ok, "fields": None}):
        out = _run(tmp_path, [record])
        assert out.returncode == 2 and "object" in out.stderr and "Traceback" not in out.stderr
    assert "✅ complete" in _run(tmp_path, [ok], cohort={**COHORT, "evidence_floor": 0}).stdout


def test_blank_values_and_padded_or_hostless_urls_never_complete_a_row(tmp_path):
    cohort = {**COHORT, "required_fields": ["pricing", "ga"], "entities": [
        {"id": "blank", "name": "Blank"}, {"id": "empty", "name": "Empty"},
        {"id": "padded", "name": "Padded"}, {"id": "zero", "name": "Zero"}]}
    two = ["https://a.example/x", "https://b.example/y"]
    rows = [
        {"entity": "Blank", "maturity": "GA", "fields": {"pricing": "   ", "ga": True}, "sources": two},
        {"entity": "Empty", "maturity": "GA", "fields": {"pricing": [], "ga": {}}, "sources": two},
        {"entity": "Padded", "maturity": "GA", "fields": {"pricing": "$5", "ga": True},
         "sources": ["https://a.example/x", " https://a.example/x \n"]},
        # Zero and false are answers, not gaps.
        {"entity": "Zero", "maturity": "GA", "fields": {"pricing": 0, "ga": False}, "sources": two},
    ]
    out = _run(tmp_path, rows, cohort=cohort)
    assert out.returncode == 0, out.stderr
    assert out.stdout.startswith("**1/4 entities complete** · 3 unresolved (2 missing-data, 1 below-evidence-floor)")
    assert "| zero | Zero | ✅ complete |" in out.stdout
    assert "| padded | Padded | ⚠️ below-evidence-floor | GA | 1 |" in out.stdout
    retry = json.loads((tmp_path / "retry.json").read_text(encoding="utf-8"))
    assert [(e["id"], e["missing"]) for e in retry["entities"]] == [
        ("blank", ["pricing"]), ("empty", ["pricing", "ga"]), ("padded", [])]

    hostless = [{**rows[3], "sources": ["https://a.example/x", "https://not a host"]}]
    refused = _run(tmp_path, hostless, cohort=cohort)
    assert refused.returncode == 2 and "'https://not a host' for 'Zero' is not an http(s) URL" in refused.stderr


def test_same_url_across_aliases_counts_once_but_path_and_query_case_matter(tmp_path):
    original = "https://A.EXAMPLE:443/x?q=A"
    first = {"entity": "Acme Corp", "maturity": "beta", "fields": {"pricing": "$5"}, "sources": [original]}
    equivalent = ["https://a.example/x?q=A", "https://a.example:443/x?q=A", "https://a.example/%78?q=%41",
                  "https://a.example/%2e/x?q=A", "https://a.example/d/%2E%2e/x?q=A#part"]
    alias = {**first, "entity": "ACME Inc", "sources": equivalent}
    out = _run(tmp_path, [first], [alias], extra=["--json"])
    assert json.loads(out.stdout)["rows"][0]["sources"] == [original]
    assert json.loads((tmp_path / "retry.json").read_text())["entities"][0]["id"] == "acme"
    distinct = ["https://a.example/X?q=A", "https://a.example/x?q=a", "https://a.example:444/x?q=A",
                "https://a.example/x%2fy?q=A", "https://a.example/x/y?q=A", "https://a.example/x?q=A%26b",
                "https://a.example/x?q=A&b", "https://a.example/%2578?q=A"]
    out = _run(tmp_path, [first, alias], [{**alias, "sources": [*distinct, "https://a.example/x%2Fy?q=A"]}], extra=["--json"])
    assert json.loads(out.stdout)["rows"][0]["sources"] == [original, *distinct]


def test_malformed_second_source_cannot_meet_evidence_floor(tmp_path):
    row = {"entity": "Globex", "maturity": "GA", "fields": {"pricing": "$5"}}
    for invalid in ("a.\texample/x", "b.example:bad/x", ".", "b.example:99999/x", "b..example", "b.example/x\x00",
                    "a.example:%34%34%34/1", "999.999.999.999", "127.0.1", "a.example/1%", "a.example/?q=%xy", "a.example/#%0"):
        out = _run(tmp_path, [{**row, "sources": ["https://a.example/x", f"https://{invalid}"]}], cohort=COHORT)
        assert out.returncode == 2 and "is not an http(s) URL" in out.stderr, (invalid, out.stdout, out.stderr)
    valid = _run(tmp_path, [{**row, "sources": ["https://[::1]:443/x", "https://bücher.example./", "https://192.0.2.1/"]}], cohort=COHORT)
    assert valid.returncode == 0, valid.stderr


def test_unicode_worker_records_only_credit_the_matching_entity(tmp_path):
    cohort = {**COHORT, "entities": [{"id": "sony", "name": "Sony", "aliases": ["सोनी"]},
                                    {"id": "coffee", "name": "Café"}]}
    row = {"status": "ok", "fields": {"pricing": "free\u2028tier"}, "maturity": "GA",
           "sources": ["https://a.example", "https://b.example"]}
    out = _run(tmp_path, [{**row, "entity": name} for name in ("सैनी", "Cafe\u0301")],
               cohort=cohort, extra=["--json"])
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout)
    assert data["off_cohort"] == ["सैनी"]
    assert [r["status"] for r in data["rows"]] == ["not-run", "complete"]
    for invalid in ({"entities": [{**cohort["entities"][0], "aliases": "Sony"}]},
                    {"maturity_levels": ["GA", "—"]}, {"required_fields": "pricing"}):
        assert _run(tmp_path, [], cohort={**cohort, **invalid}).returncode == 2


def test_equivalent_resource_spellings_cannot_finish_a_retry(tmp_path):
    first = {"entity": "Acme Corp", "maturity": "GA", "fields": {"pricing": 1},
             "sources": ["https://[::1]/x"]}
    retry = {"entity": "ACME Inc", "sources": ["https://[0:0:0:0:0:0:0:1]/x", "https://[::1]/./x",
                                              "https://[::1]/a/../x"]}
    out = _run(tmp_path, [first], [retry], extra=["--json"])
    assert json.loads(out.stdout)["rows"][0]["status"] == "below-evidence-floor"
    retry["sources"].append("https://[::1]//x")
    out = _run(tmp_path, [first], [retry], extra=["--json"])
    assert json.loads(out.stdout)["rows"][0]["sources"] == ["https://[::1]/x", "https://[::1]//x"]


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
