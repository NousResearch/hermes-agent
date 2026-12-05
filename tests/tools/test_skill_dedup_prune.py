"""A skill_view dedup stub must never point at content that pruning removed.

Class of failure: the model is told "already loaded earlier in this conversation,
refer to the earlier result" while that earlier result has been replaced by a
summary/placeholder. The model then works from memory instead of from the skill —
the same shape of incident as "the agent deleted the database it had already
been told about".
"""

from agent.context_compressor import ContextCompressor
from tools.skills_tool_dedup import dedup_skill_view, reset_skill_view_dedup

BODY = "SKILL BODY LINE\n" * 400
PAYLOAD = {"success": True, "name": "demo", "readiness_status": "available"}
PATH = "/skills/demo/SKILL.md"


def _messages():
    return [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "c1", "function": {"name": "skill_view", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": BODY},
        {"role": "assistant", "content": "ok"},
    ]


def test_prune_invalidates_skill_view_dedup():
    reset_skill_view_dedup()
    # first view records the digest
    assert dedup_skill_view("t1", "demo", PATH, PAYLOAD, BODY) is None

    messages = _messages()
    compressor = ContextCompressor.__new__(ContextCompressor)
    out, pruned = compressor._prune_old_tool_results(
        messages, protect_tail_count=1, min_prune_chars=100,
    )

    assert pruned >= 1, "тело скилла должно быть заменено при prune"
    assert out[2]["content"] != BODY, "prune обязан заменить исходный текст"

    # the text is gone from the context, so the dedup stub would point into nothing
    again = dedup_skill_view("t1", "demo", PATH, PAYLOAD, BODY)
    assert again is None, (
        "после prune дедуп обязан отдать полный текст: заглушка 'уже читал' "
        "указывает на результат, которого в контексте больше нет"
    )


def test_dedup_still_works_without_prune():
    reset_skill_view_dedup()
    assert dedup_skill_view("t2", "demo", PATH, PAYLOAD, BODY) is None
    stub = dedup_skill_view("t2", "demo", PATH, PAYLOAD, BODY)
    assert stub is not None, "без prune повторное чтение по-прежнему дедуплицируется"
