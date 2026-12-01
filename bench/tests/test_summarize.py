import json
import os
import subprocess
import sys
from pathlib import Path

from bench.scorer.report import build_score_report, write_score_report
from bench.summarize import summarize_run
from bench.tasks.catalog import HELDOUT_ENV

ROOT = Path(__file__).resolve().parents[2]


def _bundle(d: Path):
    d.mkdir(parents=True, exist_ok=True)
    (d / "bundle.json").write_text(json.dumps({"candidate_id": "candidate-t", "parent_id": None,
                                               "description": "t", "policy_file": "policy.md"}), encoding="utf-8")
    (d / "policy.md").write_text("# p\n", encoding="utf-8")
    return d


def _run(*args, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k != HELDOUT_ENV}
    env.update(env_extra or {})
    return subprocess.run([sys.executable, *args], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300)


def _fake_run(tmp_path, split="train"):
    run = tmp_path / "run"
    (run / "reports").mkdir(parents=True)
    (run / "trajectories").mkdir()
    (run / "summary.json").write_text(json.dumps({"run_id": "r", "candidate_id": "c", "candidate_hash": "sha256:x",
                                                  "split": split, "repeat": 2, "partial": False,
                                                  "error_or_timeout": 0}), encoding="utf-8")

    def rep(task, name, outcome, reason=None):
        r = build_score_report(run_id="r", task_id=task, candidate_id="c", split=split, outcome=outcome,
                               tokens=100, steps=4, time_seconds=2.0, trajectory_ref=f"bench/runs/r/trajectories/{name}.jsonl",
                               failure_reason=reason)
        write_score_report(r, run / "reports" / f"{name}.json")

    rep("train-a", "train-a__r1", "passed")
    rep("train-a", "train-a__r2", "failed", "AssertionError: edge case")
    rep("train-b", "train-b__r1", "failed", "AssertionError: x")
    rep("train-b", "train-b__r2", "failed", "AssertionError: x")
    rep("train-c", "train-c__r1", "passed")
    rep("train-c", "train-c__r2", "passed")
    with open(run / "trajectories" / "train-a__r2.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "agent_result", "data": {"final_response": "I could not handle the edge case"}}) + "\n")
    return run


def test_summary_content_flaky_and_ranking(tmp_path):
    s = summarize_run(_fake_run(tmp_path))
    assert s["split"] == "train" and s["failure_summary_version"] == 1 and s["candidate_hash"] == "sha256:x"
    a, b, c = s["tasks"]["train-a"], s["tasks"]["train-b"], s["tasks"]["train-c"]
    assert a["pass_rate"] == 0.5 and a["flaky"] is True and a["n"] == 2
    assert b["pass_rate"] == 0.0 and b["flaky"] is False
    assert c["pass_rate"] == 1.0 and c["failed_repeats"] == []
    assert a["failed_repeats"] == [{"repeat": 2, "outcome": "failed", "failure_reason": "AssertionError: edge case",
                                    "final_response_excerpt": "I could not handle the edge case"}]
    assert b["failure_reasons"] == [{"reason": "AssertionError: x", "count": 2}]
    assert s["ranked_failing_tasks"] == ["train-b", "train-a"]
    assert s["suite_pass_rate_per_repeat"] == [2 / 3, 1 / 3]


def test_no_suffix_means_repeat_1(tmp_path):
    run = tmp_path / "run"
    (run / "reports").mkdir(parents=True)
    (run / "summary.json").write_text(json.dumps({"split": "train", "repeat": 1}), encoding="utf-8")
    r = build_score_report(run_id="r", task_id="train-a", candidate_id="c", split="train", outcome="failed", tokens=1,
                           steps=1, time_seconds=1.0, trajectory_ref="bench/runs/r/trajectories/train-a.jsonl",
                           failure_reason="x")
    write_score_report(r, run / "reports" / "train-a.json")
    assert summarize_run(run)["tasks"]["train-a"]["failed_repeats"][0]["repeat"] == 1


def test_refuses_heldout_and_missing_summary(tmp_path):
    out = tmp_path / "ho"
    p = _run("-m", "bench", "run", "--candidate", str(_bundle(tmp_path / "c")), "--split", "heldout", "--repeat", "1",
             "--mock", "--out", str(out), env_extra={HELDOUT_ENV: "1"})
    assert p.returncode == 0, p.stderr
    q = _run("-m", "bench.summarize", str(out))
    assert q.returncode == 2 and "train-only" in q.stderr
    assert not (out / "failure_summary.json").exists()
    empty = tmp_path / "empty"
    empty.mkdir()
    q = _run("-m", "bench.summarize", str(empty))
    assert q.returncode == 2 and "no evidence" in q.stderr


def test_cli_on_mock_train_run_writes_file(tmp_path):
    out = tmp_path / "o"
    p = _run("-m", "bench", "run", "--candidate", str(_bundle(tmp_path / "c")), "--split", "train", "--repeat", "2",
             "--mock", "--out", str(out))
    assert p.returncode == 0, p.stderr
    q = _run("-m", "bench.summarize", str(out))
    assert q.returncode == 0, q.stderr
    s = json.loads((out / "failure_summary.json").read_text(encoding="utf-8"))
    assert len(s["tasks"]) == 12 and s["repeat"] == 2 and s["split"] == "train"
