"""compression.extra_instructions is appended to the summariser system prompt."""
from unittest.mock import patch

from agent.context_compressor import ContextCompressor


def _system(**kw) -> str:
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        compressor = ContextCompressor(model="test", quiet_mode=True, **kw)
    return compressor._build_summary_prompt("x", 500, "topic", "", True)[0]["content"]


def test_extra_instructions_in_system_prompt_before_focus():
    system = _system(extra_instructions="Keep ticket ids verbatim.")
    assert "ADDITIONAL INSTRUCTIONS:\nKeep ticket ids verbatim." in system
    assert system.index("Keep ticket ids verbatim.") < system.index("FOCUS TOPIC")


def test_default_adds_nothing():
    assert "ADDITIONAL INSTRUCTIONS" not in _system()
