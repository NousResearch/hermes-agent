"""Exercise the offline local-versus-remote preview (#178227)."""

import subprocess
import sys

import pytest


DEFAULTS = {
    "required-gib": "16",
    "local-free-gib": "16",
    "local-queue-s": "600",
    "local-run-s": "1200",
    "remote-setup-s": "60",
    "remote-run-s": "300",
    "remote-usd-per-hour": "2.50",
    "budget-usd": "0.25",
}


def _preview(*extra, **overrides):
    args = [f"--{key}={value}" for key, value in (DEFAULTS | overrides).items()]
    return subprocess.run(
        [sys.executable, "-m", "evals.local_inference_compare.fit_preview", *args, *extra],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )


def test_public_preview_includes_setup_cost_and_local_queue():
    result = _preview("--privacy=public")
    assert result.returncode == 0, result.stderr
    assert "Local: fits (16 GiB required, 16 GiB available); 1800 s" in result.stdout
    assert "Remote: 360 s; estimated $0.25 at $2.50/h (budget $0.25)" in result.stdout
    assert "Preview: remote" in result.stdout


@pytest.mark.parametrize("privacy", [(), ("--privacy=unknown",), ("--privacy=private",)])
@pytest.mark.parametrize(("local_free", "choice"), [("16", "local"), ("15", "defer")])
def test_nonpublic_work_never_recommends_remote(privacy, local_free, choice):
    result = _preview(*privacy, **{"local-free-gib": local_free})
    assert result.returncode == 0, result.stderr
    assert "Remote: ineligible" in result.stdout
    assert f"Preview: {choice}" in result.stdout


def test_budget_check_does_not_round_down_to_the_budget():
    result = _preview("--privacy=public", **{"remote-usd-per-hour": "2.5001"})
    assert result.returncode == 0, result.stderr
    assert "estimated $0.26" in result.stdout
    assert "Preview: local" in result.stdout


def test_equal_time_prefers_local():
    result = _preview("--privacy=public", **{"local-queue-s": "60", "local-run-s": "300"})
    assert result.returncode == 0, result.stderr
    assert "Preview: local" in result.stdout


def test_public_remote_can_be_the_only_viable_option():
    result = _preview(
        "--privacy=public",
        **{"local-free-gib": "15", "local-run-s": "1", "local-queue-s": "0"},
    )
    assert result.returncode == 0, result.stderr
    assert "Local: does not fit" in result.stdout
    assert "Preview: remote" in result.stdout


def test_no_viable_option_defers():
    result = _preview("--privacy=public", **{"local-free-gib": "15", "budget-usd": "0.24"})
    assert result.returncode == 0, result.stderr
    assert "Preview: defer" in result.stdout


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("required-gib", "0"),
        ("local-free-gib", "-1"),
        ("remote-run-s", "NaN"),
        ("remote-usd-per-hour", "Infinity"),
        ("budget-usd", "0.251"),
        ("privacy", "typo"),
    ],
)
def test_invalid_estimates_are_rejected(flag, value):
    result = _preview(**{flag: value})
    assert result.returncode == 2
    assert f"--{flag}" in result.stderr
    assert not result.stdout
