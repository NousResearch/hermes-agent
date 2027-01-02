"""The summary call's log lines name the route that serves it, never the session's main model.

Regression for #143576.
"""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.compaction.context_compressor import ContextCompressor

_MESSAGES = [
    {"role": "system", "content": "You summarize."},
    {"role": "user", "content": "Summarize this conversation."},
]


def _log_lines(caplog, call_llm, **compressor_kwargs):
    compressor = ContextCompressor(model="main-model", provider="main-provider", quiet_mode=True,
                                   config_context_length=100_000, **compressor_kwargs)
    with caplog.at_level(logging.INFO, logger="agent.compaction.summary"), patch(
        "agent.compaction.context_compressor.call_llm", side_effect=call_llm
    ):
        compressor._call_summary_llm(_MESSAGES, 0.0)


def _line(caplog, stage):
    return next(m for m in caplog.messages if m.startswith(f"Compression summary call {stage}:"))


@pytest.mark.parametrize("override, dispatched", [(None, "auto"), ("pinned-aux", "pinned-aux")])
def test_summary_log_names_the_route_not_the_main_model(caplog, override, dispatched):
    def _call(**kwargs):
        kwargs["route_info"].update(provider="aux-provider", model="aux-model")
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="summary " * 20), finish_reason="stop")])

    _log_lines(caplog, _call, summary_model_override=override)

    assert f"model={dispatched} " in _line(caplog, "dispatched")
    assert "provider=aux-provider model=aux-model " in _line(caplog, "finished")


def test_summary_call_failing_before_a_route_logs_it_as_unknown(caplog):
    with pytest.raises(RuntimeError, match="no provider"):
        _log_lines(caplog, RuntimeError("no provider"))

    assert "provider=unknown model=unknown " in _line(caplog, "finished")
