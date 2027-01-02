"""GET /api/model/options carries each model's ``agent.reasoning_overrides`` level, so an external
client shows the level a chat without its own pick runs at (#168891)."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter

CONFIG = """
model:
  provider: lmstudio
  default: qwen4-35b
agent:
  reasoning_effort: medium
  reasoning_overrides:
    qwen4-35b: high
    gemma-5: none
"""


@pytest.mark.asyncio
async def test_configured_effort_reaches_http_clients():
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(CONFIG, encoding="utf-8")
    row = {"slug": "lmstudio", "name": "LM Studio", "models": ["qwen4-35b", "gemma-5", "other"],
           "total_models": 3, "is_current": True, "is_user_defined": False, "source": "built-in"}
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    app = web.Application()
    app.router.add_get("/api/model/options", adapter._handle_model_options)

    with patch("hermes_cli.model_switch.list_authenticated_providers", return_value=[row]):
        async with TestClient(TestServer(app)) as cli:
            response = await cli.get("/api/model/options?include_unconfigured=false")
            assert response.status == 200
            payload = await response.json()

    [served] = [p for p in payload["providers"] if p["slug"] == "lmstudio"]
    levels = {model: caps.get("configured_effort") for model, caps in served["capabilities"].items()}
    assert levels == {"qwen4-35b": "high", "gemma-5": "none", "other": None}
    assert "configured_effort" not in served["capabilities"]["other"]
