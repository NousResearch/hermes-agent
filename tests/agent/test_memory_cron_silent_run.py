"""A cron run that delivered nothing hands nothing to memory providers.

A provider that keeps cron turns stored the job's own instructions again on every ``[SILENT]`` fire;
a run that delivers a reply still reaches it as before.
"""
import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider

_JOB = "Check ~/inbox.txt and report anything new; reply [SILENT] when nothing changed."


class _KeepsCronTurns(MemoryProvider):
    def __init__(self):
        self.seen = []

    @property
    def name(self):
        return "keeps-cron"

    def initialize(self, session_id="", **kw): pass
    def is_available(self): return True
    def system_prompt_block(self): return ""
    def get_tool_schemas(self): return []
    def queue_prefetch(self, query, *, session_id=""): self.seen.append(("prefetch", query))
    def sync_turn(self, user_content, assistant_content, *, session_id="", **kw):
        self.seen.append(("sync_turn", user_content, assistant_content))
    def on_session_end(self, messages): self.seen.append(("session_end", messages))


def _cron_run(reply, agent_context="cron"):
    mgr, provider = MemoryManager(), _KeepsCronTurns()
    mgr.add_provider(provider)
    mgr.initialize_all("cron_job_1", platform="cron", agent_context=agent_context)
    transcript = [{"role": "user", "content": _JOB}, {"role": "assistant", "content": reply}]
    if reply:
        mgr.sync_all(_JOB, reply, session_id="cron_job_1", messages=transcript)
        mgr.queue_prefetch_all(_JOB, session_id="cron_job_1")
    mgr.flush_pending(timeout=5.0)
    mgr.on_session_end(transcript)
    return provider.seen


@pytest.mark.parametrize("reply", ["[SILENT]", "[SILENT] nothing new in the inbox", "NO_REPLY", "", "   "])
def test_silent_or_empty_cron_run_reaches_no_provider_hook(reply):
    assert _cron_run(reply) == []


def test_cron_run_whose_reply_is_only_the_no_reply_explainer_reaches_no_provider_hook():
    """After empty-response retries the finalizer syncs its explainer; the scheduler delivers nothing."""
    from agent.turn_explainers import TurnExplainersMixin

    explainer = TurnExplainersMixin._format_turn_completion_explanation("empty_response_exhausted", model="m")
    assert explainer
    assert _cron_run(explainer) == []


def test_delivered_cron_run_and_silent_chat_reply_still_reach_the_provider():
    delivered = _cron_run("2 new messages: invoice from ACME, lunch moved to 1pm.")
    assert [hook for hook, *_ in delivered] == ["sync_turn", "prefetch", "session_end"]
    # Only scheduler runs are gated: an interactive turn is never treated as an undelivered cron fire.
    assert [hook for hook, *_ in _cron_run("[SILENT]", agent_context="primary")] == [
        "sync_turn", "prefetch", "session_end"]
