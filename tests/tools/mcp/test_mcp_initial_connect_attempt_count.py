"""The initial-connect give-up warnings report the attempts made, not the retry-only limit."""
from __future__ import annotations

import asyncio
import logging
from unittest.mock import AsyncMock

import pytest

from tools.mcp import models as mcp_models
from tools.mcp.connection import MCPServerTask, _RetryBudget


@pytest.mark.parametrize("single_instance", [False, True])
def test_initial_connect_exhaustion_logs_actual_attempt_count(monkeypatch, caplog, single_instance):
    async def _run() -> None:
        server = MCPServerTask("attempt-count")
        server._single_instance = single_instance
        budget = _RetryBudget(initial_retries=mcp_models._MAX_INITIAL_CONNECT_RETRIES)
        park = AsyncMock(return_value=False)
        monkeypatch.setattr(server, "_park_initial_failure", park)
        exc = ConnectionError("transient failure")

        with caplog.at_level(logging.WARNING, logger="tools.mcp.client"):
            assert await server._on_initial_connect_error(exc, exc, "transient", budget) is False

        # The first attempt plus every allowed retry has failed by now.
        attempts = mcp_models._MAX_INITIAL_CONNECT_RETRIES + 1
        assert budget.initial_retries == attempts
        assert f"failed initial connection after {attempts} attempts" in caplog.text
        park.assert_awaited_once()

    asyncio.run(_run())
