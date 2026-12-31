"""Tests for batch_runner checkpoint behavior — incremental writes, resume, atomicity."""

import json
from pathlib import Path

import pytest

# batch_runner uses relative imports, ensure project root is on path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from batch_runner import BatchRunner, _process_batch_worker

@pytest.fixture
def runner(tmp_path):
    """Create a BatchRunner with all paths pointing at tmp_path."""
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text("")
    output_file = tmp_path / "output.jsonl"
    checkpoint_file = tmp_path / "checkpoint.json"
    r = BatchRunner.__new__(BatchRunner)
    r.run_name = "test_run"
    r.checkpoint_file = checkpoint_file
    r.output_file = output_file
    r.prompts_file = prompts_file
    return r

class TestSaveCheckpoint:
    """Verify _save_checkpoint writes readable JSON."""

    def test_overwrites_previous_checkpoint(self, runner):
        runner._save_checkpoint({"run_name": "test", "completed_prompts": [1]})
        runner._save_checkpoint({"run_name": "test", "completed_prompts": [1, 2, 3]})

        result = json.loads(runner.checkpoint_file.read_text())
        assert result["completed_prompts"] == [1, 2, 3]

class TestLoadCheckpoint:
    """Verify _load_checkpoint reads existing data or returns defaults."""

    def test_loads_existing_checkpoint(self, runner):
        data = {"run_name": "test_run", "completed_prompts": [5, 10, 15],
                "batch_stats": {"0": {"processed": 3}}}
        runner.checkpoint_file.write_text(json.dumps(data))

        result = runner._load_checkpoint()
        assert result["completed_prompts"] == [5, 10, 15]
        assert result["batch_stats"]["0"]["processed"] == 3

    def test_handles_corrupt_json(self, runner):
        runner.checkpoint_file.write_text("{broken json!!")

        result = runner._load_checkpoint()
        # Should return empty/default, not crash
        assert isinstance(result, dict)

class TestBatchWorkerResumeBehavior:
    def test_discarded_no_reasoning_prompts_are_marked_completed(self, tmp_path, monkeypatch):
        batch_file = tmp_path / "batch_1.jsonl"
        prompt_result = {
            "success": True,
            "trajectory": [{"from": "human", "value": "hi"},
                            {"role": "assistant", "content": "x"}],
            "reasoning_stats": {"has_any_reasoning": False},
            "tool_stats": {},
            "metadata": {},
            "completed": True,
            "api_calls": 1,
            "toolsets_used": [],
        }

        monkeypatch.setattr("batch_runner._process_single_prompt", lambda *args, **kwargs: prompt_result)

        result = _process_batch_worker((
            1,
            [(0, {"prompt": "hi"})],
            tmp_path,
            set(),
            {"verbose": False},
        ))

        assert result["discarded_no_reasoning"] == 1
        assert result["completed_prompts"] == [0]

        # A tombstone row must be written so the content-based resume scan
        # can see this prompt was already processed and discarded.
        assert batch_file.exists()
        lines = [l for l in batch_file.read_text(encoding="utf-8").strip().split("\n") if l]
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert entry["discarded"] == "no_reasoning"
        # The lightweight tombstone carries the human prompt text so the
        # content scan can match it without a full trajectory payload.
        assert entry["prompt"] == "hi"

    def test_resume_after_all_discarded_batch_reruns_zero_prompts(self, tmp_path, monkeypatch):
        """Regression for the issue: a resumed run must not re-execute
        prompts that were already processed and discarded for having no
        reasoning — the content-based scan must see the discard tombstone.
        """
        prompt_result = {
            "success": True,
            "trajectory": [{"from": "human", "value": "hi"},
                            {"role": "assistant", "content": "x"}],
            "reasoning_stats": {"has_any_reasoning": False},
            "tool_stats": {},
            "metadata": {},
            "completed": True,
            "api_calls": 1,
            "toolsets_used": [],
        }
        monkeypatch.setattr("batch_runner._process_single_prompt", lambda *args, **kwargs: prompt_result)

        # First run: prompt 0 gets processed and discarded, writing its
        # tombstone row into batch_1.jsonl.
        _process_batch_worker((1, [(0, {"prompt": "hi"})], tmp_path, set(), {"verbose": False}))

        # Simulate a fresh resume: scan batch files by content, exactly as
        # BatchRunner.run() does.
        r = BatchRunner.__new__(BatchRunner)
        r.output_dir = tmp_path
        completed_prompt_texts = r._scan_completed_prompts_by_content()

        assert "hi" in completed_prompt_texts, (
            "discarded prompt is invisible to the content-based resume scan"
        )

        r.dataset = [{"prompt": "hi"}]
        filtered_entries, skipped_indices = r._filter_dataset_by_completed(completed_prompt_texts)

        assert filtered_entries == [], "discarded prompt was rescheduled on resume"
        assert skipped_indices == [0]


def _no_reasoning_result():
    return {
        "success": True,
        "trajectory": [{"from": "human", "value": "hi"},
                        {"role": "assistant", "content": "x"}],
        "reasoning_stats": {"has_any_reasoning": False},
        "tool_stats": {},
        "metadata": {},
        "completed": True,
        "api_calls": 1,
        "toolsets_used": [],
    }


class TestNoReasoningFilterRespectsDisabledReasoning:
    """Regression for #179572: --reasoning_disabled / --reasoning_effort=none
    paid for every call and then discarded every sample for having no
    reasoning. Explicitly disabling reasoning must keep the samples."""

    @pytest.mark.parametrize("reasoning_config", [
        {"effort": "none"},                    # --reasoning_disabled spelling
        {"enabled": True, "effort": "none"},   # --reasoning_effort=none spelling
        {"enabled": False},                    # canonical parsed disabled form
        {"enabled": False, "effort": "none"},
        {"effort": " None "},                  # normalization matches the agent's
    ])
    def test_samples_kept_when_reasoning_explicitly_disabled(self, tmp_path, monkeypatch, reasoning_config):
        monkeypatch.setattr(
            "batch_runner._process_single_prompt",
            lambda *args, **kwargs: _no_reasoning_result(),
        )

        result = _process_batch_worker((
            1,
            [(0, {"prompt": "hi"})],
            tmp_path,
            set(),
            {"verbose": False, "reasoning_config": reasoning_config},
        ))

        assert result["discarded_no_reasoning"] == 0
        assert result["completed_prompts"] == [0]
        rows = [json.loads(line) for line in (tmp_path / "batch_1.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(rows) == 1
        assert "conversations" in rows[0]
        assert "discarded" not in rows[0]

    @pytest.mark.parametrize("reasoning_config", [
        {"enabled": True, "effort": "medium"},
        {"enabled": True, "effort": "high"},
        {},
        None,
    ])
    def test_samples_still_discarded_when_reasoning_expected(self, tmp_path, monkeypatch, reasoning_config):
        monkeypatch.setattr(
            "batch_runner._process_single_prompt",
            lambda *args, **kwargs: _no_reasoning_result(),
        )

        result = _process_batch_worker((
            1,
            [(0, {"prompt": "hi"})],
            tmp_path,
            set(),
            {"verbose": False, "reasoning_config": reasoning_config},
        ))

        assert result["discarded_no_reasoning"] == 1
        rows = [json.loads(line) for line in (tmp_path / "batch_1.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert rows[0]["discarded"] == "no_reasoning"


@pytest.mark.parametrize("turns, kept", [
    ([], False),  # the API call failed
    ([{"role": "assistant", "content": "(empty)"}], False),  # every reply stayed empty
    ([{"role": "assistant", "content": "half an ans"}], True),
    ([{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]}], True),
])
def test_only_what_the_model_produced_is_saved_with_reasoning_off(turns, kept, tmp_path, monkeypatch):
    class Agent:
        def __init__(self, **_kw):
            pass

        def run_conversation(self, prompt, task_id):
            return {"messages": [{"role": "user", "content": prompt}, *turns], "completed": False, "api_calls": 1}

        def _convert_to_trajectory_format(self, messages, *_a):
            return [{"from": m["role"], "value": m["content"]} for m in messages]

        def close(self):
            pass

    monkeypatch.setattr("batch_runner.AIAgent", Agent)
    result = _process_batch_worker((1, [(0, {"prompt": "hi"})], tmp_path, set(), {
        "distribution": "default", "model": "m", "max_iterations": 1, "reasoning_config": {"effort": "none"}}))

    assert (tmp_path / "batch_1.jsonl").exists() is kept
    assert result["completed_prompts"] == ([0] if kept else [])  # an unsaved prompt stays open for --resume


class TestAllDiscardedSummaryWarning:
    def _summary_runner(self, tmp_path):
        r = BatchRunner.__new__(BatchRunner)
        r.output_dir = tmp_path
        r.stats_file = tmp_path / "statistics.json"
        r.checkpoint_file = tmp_path / "checkpoint.json"
        return r

    def _print(self, runner, capsys, *, discarded, kept):
        runner._print_summary(
            [{"processed": discarded, "discarded_no_reasoning": discarded}],
            {},
            {"total_assistant_turns": 0, "turns_with_reasoning": 0, "turns_without_reasoning": 0},
            kept,
            1,
            0,
        )
        return capsys.readouterr().out

    def test_warns_when_every_sample_discarded_and_nothing_kept(self, tmp_path, capsys):
        out = self._print(self._summary_runner(tmp_path), capsys, discarded=3, kept=0)
        assert "No trajectories were kept" in out
        assert "--reasoning_disabled" in out

    @pytest.mark.parametrize("discarded,kept", [(3, 1), (0, 0)])
    def test_no_warning_when_trajectories_kept_or_nothing_discarded(self, tmp_path, capsys, discarded, kept):
        out = self._print(self._summary_runner(tmp_path), capsys, discarded=discarded, kept=kept)
        assert "No trajectories were kept" not in out
