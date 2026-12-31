"""The Context Overhead doctor check: warns only when the always-on prompt crosses half
the window, names the top contributors, and never warns on an unknown window."""

import pytest

from hermes_cli import doctor_context
from hermes_cli.doctor_report import Finding


def _budget(static_tokens: int, context_length: int, top: tuple[tuple[str, int], ...] = ()) -> dict:
    return {
        "static_tokens": static_tokens,
        "context_length": context_length,
        "top_contributors": [{"label": label, "tokens": tokens} for label, tokens in top],
    }


@pytest.fixture
def isolated_home(tmp_path, monkeypatch):
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.chdir(tmp_path)
    return hermes_home


@pytest.mark.parametrize("budget,warn", [
    (_budget(10_000, 200_000), False),
    (_budget(100_000, 200_000), False),   # exactly half is not yet over
    (_budget(100_001, 200_000), True),
    (_budget(50_000, 0), False),          # unknown window: never a warning
])
def test_verdict_warns_only_above_half_the_window(budget, warn):
    verdict = doctor_context.static_overhead_verdict(budget)
    assert verdict["warn"] is warn
    assert verdict["static_tokens"] == budget["static_tokens"]
    if budget["context_length"]:
        assert verdict["share"] == pytest.approx(budget["static_tokens"] / budget["context_length"])
    else:
        assert verdict["share"] is None


def test_check_warns_and_names_top_contributors(monkeypatch, capsys, isolated_home):
    monkeypatch.setattr(
        "hermes_cli.prompt_size.compute_prompt_breakdown",
        lambda platform="cli": {"context": _budget(120_000, 200_000, (("Tool schemas", 70_000), ("Skills index", 30_000)))})

    finding = doctor_context._check_context_overhead(False)

    out = capsys.readouterr().out
    assert "⚠" in out and "Static prompt overhead ~120,000 tokens" in out
    assert "60% of a 200,000-token window" in out
    assert "Tool schemas: ~70,000 tokens" in out
    assert "Skills index: ~30,000 tokens" in out
    assert len(finding.manual_issues) == 1 and "hermes prompt-size" in finding.manual_issues[0]


def test_check_passes_below_the_threshold(monkeypatch, capsys, isolated_home):
    monkeypatch.setattr("hermes_cli.prompt_size.compute_prompt_breakdown",
                        lambda platform="cli": {"context": _budget(20_000, 200_000)})

    finding = doctor_context._check_context_overhead(False)

    out = capsys.readouterr().out
    assert "✓" in out and "10% of a 200,000-token window" in out
    assert not finding.manual_issues


def test_check_reports_unknown_window_without_a_share(monkeypatch, capsys, isolated_home):
    monkeypatch.setattr("hermes_cli.prompt_size.compute_prompt_breakdown",
                        lambda platform="cli": {"context": _budget(20_000, 0)})

    finding = doctor_context._check_context_overhead(False)

    out = capsys.readouterr().out
    assert "✓" in out and "context window unknown" in out
    assert "% of a" not in out
    assert not finding.manual_issues


def test_check_is_best_effort_when_measurement_raises(monkeypatch, capsys, isolated_home):
    """A broken inspection prints a warning row instead of taking doctor down."""
    def boom(platform="cli"):
        raise RuntimeError("no agent today")

    monkeypatch.setattr("hermes_cli.prompt_size.compute_prompt_breakdown", boom)

    finding = doctor_context._check_context_overhead(False)

    out = capsys.readouterr().out
    assert "Context overhead" in out and "no agent today" in out
    assert not finding.manual_issues
