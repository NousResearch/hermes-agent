"""``learning.delete`` receipt: lookup states, provider states and review kinds are closed sets."""

import pytest
from pydantic import ValidationError

from tui_gateway.contracts.tools_mcp_plugins import ForgetReceipt, LearningMutationResult


def _chats(status: str) -> dict:
    return {"status": status, "count": 1 if status == "found" else 0, "sessions": ["s1"] if status == "found" else []}


def _receipt(**over) -> dict:
    receipt = {
        "removed": {"file": "MEMORY.md"},
        "chats": _chats("found"),
        "origin": _chats("none"),
        "prompts": _chats("unknown"),
        "openChats": "unchanged",
        "provider": {"name": "", "status": "unknown"},
        "backup": None,
        "review": [
            {"kind": "refresh_prompt", "session": "s1", "command": "c", "effect": "e"},
            {"kind": "review_chats", "sessions": ["s1"], "command": "c", "effect": "e"},
        ],
    }
    return {**receipt, **over}


def test_every_state_the_producer_emits_validates():
    parsed = LearningMutationResult.model_validate({"ok": True, "receipt": _receipt()}).receipt
    assert [parsed.chats.status, parsed.origin.status, parsed.prompts.status] == ["found", "none", "unknown"]
    assert [r.kind for r in parsed.review] == ["refresh_prompt", "review_chats"]
    contacted = ForgetReceipt.model_validate(_receipt(provider={"name": "honcho", "status": "not_contacted"}))
    assert contacted.provider.status == "not_contacted"
    assert ForgetReceipt.model_validate(_receipt()).model_dump(mode="json")["chats"]["status"] == "found"


@pytest.mark.parametrize("over", [
    {"chats": _chats("Found")},
    {"origin": _chats("missing")},
    {"provider": {"name": "x", "status": "contacted"}},
    {"review": [{"kind": "delete_chat", "command": "c", "effect": "e"}]},
])
def test_states_outside_the_sets_are_refused(over):
    with pytest.raises(ValidationError):
        ForgetReceipt.model_validate(_receipt(**over))
