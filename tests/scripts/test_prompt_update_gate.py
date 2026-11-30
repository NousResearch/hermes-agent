"""Prompt-skill updates must preserve review recall and reading precision."""

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "prompt_update_gate.py"
SPEC = importlib.util.spec_from_file_location("prompt_update_gate", SCRIPT)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def _write_run(root: Path, *, caught: int, partial: int, touched: int,
               findings: int, response_chars: int, missed: int = 1) -> Path:
    root.mkdir()
    cases = [{"commit": f"case-{i}", "diff": "fix"}
             for i in range(caught + partial + missed)]
    (root / "corpus.json").write_text(json.dumps({"cases": cases}))
    scores = (["caught"] * caught + ["partial"] * partial
              + ["missed"] * missed)
    (root / "scores.json").write_text(json.dumps([
        {"case": i, "verdict": verdict} for i, verdict in enumerate(scores, 1)
    ]))
    (root / "overfire.json").write_text(json.dumps({"a": {
        "rows": [], "findings": findings, "touched": touched,
    }}))
    responses = root / "responses"
    responses.mkdir()
    (responses / "01.md").write_text("x" * response_chars)
    return root


def test_equal_true_findings_with_less_reading_passes(tmp_path):
    baseline = _write_run(
        tmp_path / "baseline", caught=10, partial=1, touched=13,
        findings=23, response_chars=71_202,
    )
    candidate = _write_run(
        tmp_path / "candidate", caught=10, partial=1, touched=13,
        findings=23, response_chars=11_484,
    )

    report = gate.evaluate_update(baseline, "a", candidate, "a")

    assert report["allowed"] is True
    assert report["candidate"]["touched"] == report["baseline"]["touched"] == 13
    assert report["reading_reduction"] == 6.2
    assert report["reasons"] == []


def test_recall_regression_blocks_update(tmp_path, capsys):
    baseline = _write_run(
        tmp_path / "baseline", caught=10, partial=1, touched=13,
        findings=23, response_chars=11_467,
    )
    candidate = _write_run(
        tmp_path / "candidate", caught=9, partial=1, touched=13,
        findings=23, response_chars=11_467, missed=2,
    )

    status = gate.main([
        "--baseline-run", str(baseline), "--candidate-run", str(candidate),
    ])

    report = json.loads(capsys.readouterr().out)
    assert status == 1
    assert report["allowed"] is False
    assert report["reasons"] == ["blocking-bug recall regressed"]


def test_overfire_regression_blocks_update(tmp_path, capsys):
    baseline = _write_run(
        tmp_path / "baseline", caught=10, partial=1, touched=13,
        findings=23, response_chars=11_467,
    )
    candidate = _write_run(
        tmp_path / "candidate", caught=10, partial=1, touched=13,
        findings=24, response_chars=11_467,
    )

    status = gate.main([
        "--baseline-run", str(baseline), "--candidate-run", str(candidate),
    ])

    report = json.loads(capsys.readouterr().out)
    assert status == 1
    assert report["allowed"] is False
    assert report["reasons"] == ["over-fire rate rose"]


def test_different_corpus_blocks_update(tmp_path, capsys):
    baseline = _write_run(
        tmp_path / "baseline", caught=10, partial=1, touched=13,
        findings=23, response_chars=11_467,
    )
    candidate = _write_run(
        tmp_path / "candidate", caught=10, partial=1, touched=13,
        findings=23, response_chars=11_467,
    )
    corpus_path = candidate / "corpus.json"
    corpus = json.loads(corpus_path.read_text())
    corpus["cases"][0]["commit"] = "a-different-case"
    corpus_path.write_text(json.dumps(corpus))

    status = gate.main([
        "--baseline-run", str(baseline), "--candidate-run", str(candidate),
    ])

    report = json.loads(capsys.readouterr().out)
    assert status == 2
    assert report["allowed"] is False
    assert "different case corpora" in report["error"]


def test_small_recall_regression_does_not_round_away(tmp_path):
    baseline = _write_run(
        tmp_path / "baseline", caught=1_000, partial=0, missed=1_000,
        touched=1_000, findings=2_000, response_chars=1_000,
    )
    candidate = _write_run(
        tmp_path / "candidate", caught=999, partial=1, missed=1_000,
        touched=1_000, findings=2_000, response_chars=1_000,
    )

    report = gate.evaluate_update(baseline, "a", candidate, "a")

    assert report["baseline"]["recall_pct"] == report["candidate"]["recall_pct"]
    assert report["allowed"] is False
    assert report["reasons"] == ["blocking-bug recall regressed"]


def test_small_overfire_regression_does_not_round_away(tmp_path):
    baseline = _write_run(
        tmp_path / "baseline", caught=10, partial=1, touched=1_000,
        findings=2_000, response_chars=1_000,
    )
    candidate = _write_run(
        tmp_path / "candidate", caught=10, partial=1, touched=1_000,
        findings=2_001, response_chars=1_000,
    )

    report = gate.evaluate_update(baseline, "a", candidate, "a")

    assert report["baseline"]["overfire_pct"] == report["candidate"]["overfire_pct"]
    assert report["allowed"] is False
    assert report["reasons"] == ["over-fire rate rose"]
