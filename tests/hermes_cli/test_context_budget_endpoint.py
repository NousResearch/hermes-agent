"""/api/ops/context-budget: the read-only prompt breakdown the System page card renders."""

import asyncio

import pytest


def test_endpoint_returns_context_budget_and_skills_summary(monkeypatch, tmp_path):
    from hermes_cli.web_routers import status

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setattr(
        "hermes_cli.prompt_size.compute_prompt_breakdown",
        lambda platform="cli": {
            "model": "test-model", "platform": platform,
            "context": {"estimated": True, "context_length": 200_000, "static_tokens": 40_000},
            "skills_summary": {"installed_count": 2, "loaded_count": 1},
        })

    result = asyncio.run(status.get_context_budget())

    assert result == {
        "model": "test-model", "platform": "cli",
        "context": {"estimated": True, "context_length": 200_000, "static_tokens": 40_000},
        "skills": {"installed_count": 2, "loaded_count": 1},
    }
