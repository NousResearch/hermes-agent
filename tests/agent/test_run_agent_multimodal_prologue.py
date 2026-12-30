"""Regression tests for run_conversation's prologue handling of multimodal content.

PR #5621 and earlier multimodal PRs hit an ``AttributeError`` in
``run_agent.run_conversation`` because the prologue unconditionally called
``user_message[:80] + "..."`` / ``.replace()`` on what was now a list.
``_summarize_user_message_for_log`` accepts strings, lists, and ``None``.
"""

from run_agent import _summarize_user_message_for_log


class TestSummarizeUserMessageForLog:
    def test_text_only_list(self):
        content = [{"type": "text", "text": "hi"}, {"type": "text", "text": "there"}]
        assert _summarize_user_message_for_log(content) == "hi there"
