"""#131104: a reply that opens with the merged carrier's prior-context header is an echo, not an answer.

After a compaction folds the summary into the live assistant row, that row opens with the model-only
``[PRIOR CONTEXT ...]`` header followed by the previous reply. Weak models continue the pattern and
re-deliver it. Driven through a real AIAgent against the loopback fake provider, streaming on.
"""

import os
from pathlib import Path

from run_agent import AIAgent
from session_rules.turns import _MERGED_PRIOR_CONTEXT_HEADER
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, write_hermes_home


def test_an_echoed_prior_context_header_is_reasked_and_never_streamed():
    echo = _MERGED_PRIOR_CONTEXT_HEADER + "\nI already fixed the parser earlier."
    answer = "The parser bug is fixed."
    with FakeLLMServer([Text(echo, chunk_chars=6), Text(answer, chunk_chars=6)]) as srv:
        write_hermes_home(Path(os.environ["HERMES_HOME"]), srv.base_url)
        agent = AIAgent(base_url=srv.base_url, api_key="sk-fake-e2e", provider="custom", model="fake-model",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"])
        shown: list = []
        agent.stream_delta_callback = shown.append
        result = agent.run_conversation("is the parser fixed?")

    assert result["final_response"] == answer
    assert "".join(text for text in shown if text) == answer
    assert len(srv.main_requests()) == 2
    assert not any(_MERGED_PRIOR_CONTEXT_HEADER in str(m.get("content")) for m in result["messages"])
