"""Prompt targets and provider output limits are independent."""

import pytest

from agent.auxiliary_client import _build_call_kwargs
from agent.auxiliary_task_config import session_auxiliary_scope
from agent.context_compressor import ContextCompressor


@pytest.mark.parametrize("value, expected", [(None, 10000), (True, 10000), (-1, 10000), (12000, 12000)])
def test_prompt_ceiling_on_creation_and_model_change(value, expected):
    with session_auxiliary_scope({"compression": {"max_summary_tokens": value}}):
        compressor = ContextCompressor("model-a", config_context_length=262144, quiet_mode=True)
        assert compressor.max_summary_tokens == expected
        compressor.update_model("model-b", context_length=32000)
        assert compressor.max_summary_tokens == 1600
        compressor.update_model("model-c", context_length=262144)
        assert compressor.max_summary_tokens == expected


def test_configured_output_limit_only_reaches_matching_summary():
    config = {"provider": "deepseek", "model": "deepseek-flash", "max_tokens": 16384}
    with session_auxiliary_scope({"compression": config}):
        def request(task="compression", provider="deepseek", model="deepseek-flash", **kwargs):
            return _build_call_kwargs(provider, model, [], task=task, **kwargs)

        assert request()["max_tokens"] == 16384
        assert "max_tokens" not in request(task="vision")
        assert "max_tokens" not in request(model="deepseek-pro")
        assert "max_tokens" not in request(provider="openrouter")
        assert request(extra_body={"max_tokens": 24000})["extra_body"]["max_tokens"] == 24000
        assert "max_tokens" not in request(extra_body={"max_tokens": 24000})


@pytest.mark.parametrize("value", [None, False, True, -1, 0, "invalid", 1.5])
def test_no_implicit_wire_limit(value):
    with session_auxiliary_scope({"compression": {"provider": "deepseek", "model": "deepseek-flash", "max_tokens": value}}):
        assert "max_tokens" not in _build_call_kwargs("deepseek", "deepseek-flash", [], task="compression")
