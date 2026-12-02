import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from bench.compare import CompareError, compare_runs
from bench.tasks.catalog import HELDOUT_ENV

ROOT = Path(__file__).resolve().parents[2]


def _summary(d: Path, per_task, rates, **over):
    d.mkdir(parents=True, exist_ok=True)
    s = {"run_id": d.name, "candidate_id": "c", "candidate_hash": "sha256:" + d.name, "split": "train", "repeat": len(rates),
         "mock": False, "model": "m", "provider": "p", "temperature_requested": 0.0, "timeout_seconds": 120.0,
         "max_steps": 15, "pinned_commit": "x", "task_ids": sorted(per_task), "partial": False, "error_or_timeout": 0,
         "aggregate": {"repeats": len(rates),
                       "suite": {"pass_rate_per_repeat": rates, "tokens_total": {"mean": 1000.0, "std": 0.0},
                                 "steps_total": {"mean": 10.0, "std": 0.0}, "time_seconds_total": {"mean": 5.0, "std": 0.0}},
                       "per_task": {t: {"pass_rate": p, "flaky": 0 < p < 1} for t, p in per_task.items()}}}
    s.update(over)
    (d / "summary.json").write_text(json.dumps(s), encoding="utf-8")
    return d


def test_deltas_regressions_and_range_check(tmp_path):
    base = _summary(tmp_path / "base", {"a": 1.0, "b": 0.5, "c": 0.0}, [0.4, 0.5, 0.45])
    cand = _summary(tmp_path / "cand", {"a": 0.0, "b": 1.0, "c": 1.0}, [0.7, 0.8, 0.75])
    r = compare_runs(base, cand)
    assert r["delta_pass_rate_mean"] == pytest.approx(0.3)
    assert r["ranges_do_not_overlap"] is True
    assert r["improved"] == ["b", "c"] and r["worsened"] == ["a"]
    assert r["regressed_previously_passing"] == ["a"]  # b was 0.5 = not a majority, so not "previously passing"
    assert r["tasks"]["b"]["previously_passing"] is False
    assert r["flaky_tasks"] == ["b"]
    assert r["tokens_total_delta"] == 0.0


def test_overlapping_ranges_not_flagged(tmp_path):
    base = _summary(tmp_path / "base", {"a": 0.5}, [0.3, 0.6, 0.5])
    cand = _summary(tmp_path / "cand", {"a": 0.6}, [0.5, 0.7, 0.6])
    assert compare_runs(base, cand)["ranges_do_not_overlap"] is False


def test_refusals(tmp_path):
    base = _summary(tmp_path / "base", {"a": 1.0}, [1.0])
    with pytest.raises(CompareError, match="no evidence"):
        compare_runs(base, tmp_path / "missing")
    with pytest.raises(CompareError, match="partial"):
        compare_runs(base, _summary(tmp_path / "p", {"a": 1.0}, [1.0], partial=True))
    compare_runs(base, _summary(tmp_path / "p2", {"a": 1.0}, [1.0], partial=True), allow_partial=True)
    other = _summary(tmp_path / "o", {"a": 1.0}, [1.0], model="other")
    with pytest.raises(CompareError, match="not a fair comparison: model differs"):
        compare_runs(base, other)
    r = compare_runs(base, other, allow_config_mismatch=True)
    assert any("model differs" in w for w in r["warnings"])
    with pytest.raises(CompareError, match="splits differ"):
        compare_runs(base, _summary(tmp_path / "h", {"a": 1.0}, [1.0], split="heldout"))


def test_heldout_needs_gate(tmp_path, monkeypatch):
    b = _summary(tmp_path / "hb", {"a": 1.0}, [1.0], split="heldout")
    c = _summary(tmp_path / "hc", {"a": 1.0}, [1.0], split="heldout")
    monkeypatch.delenv(HELDOUT_ENV, raising=False)
    with pytest.raises(PermissionError):
        compare_runs(b, c)
    monkeypatch.setenv(HELDOUT_ENV, "1")
    assert compare_runs(b, c)["split"] == "heldout"


def test_same_hash_warns(tmp_path):
    a = _summary(tmp_path / "a", {"t": 1.0}, [1.0], candidate_hash="sha256:same")
    b = _summary(tmp_path / "b", {"t": 1.0}, [1.0], candidate_hash="sha256:same")
    assert any("itself" in w for w in compare_runs(a, b)["warnings"])


def test_cli_on_two_mock_runs(tmp_path):
    def bundle(d):
        d.mkdir(parents=True, exist_ok=True)
        (d / "bundle.json").write_text(json.dumps({"candidate_id": "c", "parent_id": None, "description": "t",
                                                   "policy_file": "policy.md"}), encoding="utf-8")
        (d / "policy.md").write_text("# p\n", encoding="utf-8")
        return d

    env = {k: v for k, v in os.environ.items() if k != HELDOUT_ENV}
    outs = []
    for name, seed in (("o1", "42"), ("o2", "7")):
        out = tmp_path / name
        p = subprocess.run([sys.executable, "-m", "bench", "run", "--candidate", str(bundle(tmp_path / ("c" + name))),
                            "--split", "train", "--repeat", "3", "--mock", "--seed", seed, "--out", str(out)],
                           cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)
        assert p.returncode == 0, p.stderr
        outs.append(out)
    q = subprocess.run([sys.executable, "-m", "bench.compare", str(outs[0]), str(outs[1])], cwd=str(ROOT), env=env,
                       capture_output=True, text=True, timeout=60)
    assert q.returncode == 0, q.stderr
    r = json.loads((outs[1] / "comparison.json").read_text(encoding="utf-8"))
    assert len(r["tasks"]) == 12 and r["split"] == "train"
    bad = subprocess.run([sys.executable, "-m", "bench.compare", str(outs[0]), str(tmp_path / "nope")], cwd=str(ROOT),
                         env=env, capture_output=True, text=True, timeout=60)
    assert bad.returncode == 2 and "no evidence" in bad.stderr
