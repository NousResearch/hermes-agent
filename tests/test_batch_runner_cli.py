"""Regression tests for batch_runner values after Python Fire CLI parsing."""

import fire

import batch_runner


def _run_cli(monkeypatch, run_name="20260926"):
    captured = {}

    class _Runner:
        def __init__(self, **kwargs):
            captured.update(kwargs)

        def run(self, resume=False):
            pass

    monkeypatch.setattr(batch_runner, "BatchRunner", _Runner)
    fire.Fire(
        batch_runner.main,
        command=[
            "--dataset_file=d.jsonl",
            "--batch_size=1",
            f"--run_name={run_name}",
            "--providers_allowed=anthropic,openai",
            "--providers_ignored=together, deepinfra",
            "--providers_order=anthropic, ,openai",
        ],
    )
    return captured


def test_cli_values_survive_fire_parsing(monkeypatch):
    captured = _run_cli(monkeypatch)

    assert captured["providers_allowed"] == ["anthropic", "openai"]
    assert captured["providers_ignored"] == ["together", "deepinfra"]
    assert captured["providers_order"] == ["anthropic", "openai"]
    assert captured["run_name"] == "20260926"


def test_cli_accepts_numeric_zero_run_name(monkeypatch):
    captured = _run_cli(monkeypatch, run_name="0")

    assert captured["run_name"] == "0"


def test_split_csv_returns_none_for_empty_or_blank_values():
    assert batch_runner._split_csv(None) is None
    assert batch_runner._split_csv("") is None
    assert batch_runner._split_csv(" , , ") is None
    assert batch_runner._split_csv((" ", "")) is None
