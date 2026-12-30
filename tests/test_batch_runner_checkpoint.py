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

    @pytest.mark.parametrize(
        "reasoning_config",
        [{"effort": "none"}, {"enabled": False, "effort": "none"}],
        ids=["reasoning_disabled", "enabled_false"],
    )
    def test_explicitly_disabled_reasoning_keeps_samples_without_reasoning(
        self, tmp_path, monkeypatch, reasoning_config
    ):
        """Regression for #179572: zero-reasoning samples are expected output, not discards,
        when the run explicitly disabled reasoning."""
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
        seen_configs = []

        def fake_process_single_prompt(prompt_index, prompt_data, batch_num, config):
            seen_configs.append(config)
            return prompt_result

        monkeypatch.setattr("batch_runner._process_single_prompt", fake_process_single_prompt)
        config = {"verbose": False, "reasoning_config": reasoning_config}

        result = _process_batch_worker((1, [(0, {"prompt": "hi"})], tmp_path, set(), config))

        assert seen_configs == [config]
        assert result["discarded_no_reasoning"] == 0
        assert result["completed_prompts"] == [0]
        lines = [line for line in batch_file.read_text(encoding="utf-8").splitlines() if line]
        assert len(lines) == 1
        entry = json.loads(lines[0])
        assert "discarded" not in entry
        assert entry["conversations"] == prompt_result["trajectory"]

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


@pytest.mark.parametrize(
    "agent_result",
    [
        {
            "final_response": "Invalid API response",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Your request was not processed."},
            ],
            "completed": False,
            "partial": True,
            "failed": True,
            "api_calls": 1,
            "error": "Invalid API response after 3 retries",
        },
        {
            "final_response": "",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "hi"},
            ],
            "completed": False,
            "partial": True,
            "api_calls": 1,
        },
    ],
    ids=["explicit_failed", "no_assistant_turn"],
)
def test_failed_or_assistantless_result_is_retryable_and_not_exported(
    tmp_path, monkeypatch, agent_result
):
    """Regression for #179591 review: failed results must not become completed samples."""

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def run_conversation(self, prompt, task_id=None):
            return agent_result

        def _convert_to_trajectory_format(self, messages, prompt, completed):
            return [
                {"role": message["role"], "value": message.get("content", "")}
                for message in messages
            ]

        def close(self):
            pass

    monkeypatch.setattr("batch_runner.AIAgent", FakeAgent)
    monkeypatch.setattr("batch_runner.sample_toolsets_from_distribution", lambda distribution: [])

    result = _process_batch_worker((
        1,
        [(0, {"prompt": "hi"})],
        tmp_path,
        set(),
        {
            "distribution": "default",
            "model": "test-model",
            "max_iterations": 1,
            "reasoning_config": {"enabled": False},
            "verbose": False,
        },
    ))

    assert result["completed_prompts"] == []
    assert not (tmp_path / "batch_1.jsonl").exists()


def test_partial_result_with_assistant_turn_is_still_exported(tmp_path, monkeypatch):
    """Regression for #179591 review: legitimate partial output stays exportable."""

    class FakeAgent:
        def __init__(self, **kwargs):
            pass

        def run_conversation(self, prompt, task_id=None):
            return {
                "final_response": "partial answer",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "partial answer"},
                ],
                "completed": False,
                "partial": True,
                "api_calls": 1,
            }

        def _convert_to_trajectory_format(self, messages, prompt, completed):
            return [
                {"from": "human", "value": prompt},
                {"from": "gpt", "value": messages[-1]["content"]},
            ]

        def close(self):
            pass

    monkeypatch.setattr("batch_runner.AIAgent", FakeAgent)
    monkeypatch.setattr("batch_runner.sample_toolsets_from_distribution", lambda distribution: [])

    result = _process_batch_worker((
        1,
        [(0, {"prompt": "hi"})],
        tmp_path,
        set(),
        {
            "distribution": "default",
            "model": "test-model",
            "max_iterations": 1,
            "reasoning_config": {"enabled": False},
            "verbose": False,
        },
    ))

    assert result["completed_prompts"] == [0]
    lines = (tmp_path / "batch_1.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["partial"] is True
    assert entry["completed"] is False
    assert "failed" not in entry


def test_all_completed_resume_rebuilds_trajectories_without_rerunning(tmp_path, monkeypatch):
    """Regression for #179591 review: finalize the export even when no prompts remain."""

    row = {
        "prompt_index": 0,
        "conversations": [
            {"from": "human", "value": "hi"},
            {"from": "gpt", "value": "answer"},
        ],
        "metadata": {},
        "completed": True,
        "partial": False,
        "api_calls": 1,
        "toolsets_used": [],
        "tool_stats": {},
        "tool_error_counts": {},
    }
    (tmp_path / "batch_1.jsonl").write_text(json.dumps(row), encoding="utf-8")
    runner = BatchRunner.__new__(BatchRunner)
    runner.output_dir = tmp_path
    runner.dataset = [{"prompt": "hi"}]

    def fail_run_pool(*args, **kwargs):
        raise AssertionError("all-completed resume must not start workers")

    monkeypatch.setattr(runner, "_run_pool", fail_run_pool)
    assert not (tmp_path / "trajectories.jsonl").exists()

    runner.run(resume=True)

    lines = (tmp_path / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == row
