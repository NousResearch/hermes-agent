"""``MessageRepository.tool_call``: the display metadata of the newest visible tool row answering a call, over the resume lineage."""

from persistence.core.identity import SessionId
from tests.contracts.conversation.test_messages import CHILD, OTHER, SESSION, Script

FIRST = {"mcp_app": {"server": "srv", "tool": "view", "arguments": {"n": 1}}}
SECOND = {"mcp_app": {"server": "srv", "tool": "view", "arguments": {"n": 2}}}


def answer(script, sid, call_id, index, metadata=None):
    return script.msg(sid, "tool", "{}", index, tool_call_id=call_id, tool_name="mcp__srv__view",
                      **({"display_metadata": metadata} if metadata is not None else {}))


def test_tool_call_reads_the_newest_visible_row_answering_the_call(backend, scope_a, scope_b):
    store = backend.open(scope_a)
    script = answer(answer(Script().session(SESSION), SESSION, "call-1", 1, FIRST), SESSION, "plain", 2)
    ids = answer(script, SESSION, "call-1", 3, SECOND).apply(backend, scope_a)
    # Provider ids repeat: the newest row answering the id wins; a row without display metadata reads ``{}``.
    assert store.messages.tool_call(SESSION, "call-1") == SECOND
    assert store.messages.tool_call(SESSION, "plain") == {}
    assert store.messages.tool_call(SESSION, "absent") is None
    assert store.messages.tool_call(SESSION, "") is None and store.messages.tool_call(SessionId(""), "call-1") is None
    assert backend.open(scope_b).messages.tool_call(SESSION, "call-1") is None
    # A rewound row no longer answers: the older visible one does.
    store.messages.deactivate_message(SESSION, ids[2])
    assert store.messages.tool_call(SESSION, "call-1") == FIRST


def test_tool_call_reads_compression_ancestors_but_not_a_branch_parent(backend, scope_a):
    store = backend.open(scope_a)
    script = answer(answer(Script().session(SESSION), SESSION, "call-1", 1, FIRST), SESSION, "call-2", 2, FIRST)
    script.end(SESSION, "compression").session(CHILD, parent=SESSION)
    answer(script, CHILD, "call-2", 3, SECOND).session(OTHER, parent=SESSION, branch=True).apply(backend, scope_a)
    # A continuation sees its ancestors' rows; its own row answering the same id wins.
    assert store.messages.tool_call(CHILD, "call-1") == FIRST
    assert store.messages.tool_call(CHILD, "call-2") == SECOND
    assert store.messages.tool_call(SESSION, "call-2") == FIRST
    # A branch owns its copied history: the parent's rows do not answer for it.
    assert store.messages.tool_call(OTHER, "call-1") is None
