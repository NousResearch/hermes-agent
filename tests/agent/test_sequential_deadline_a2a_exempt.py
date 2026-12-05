"""``a2a_call``/``a2a_orchestrate`` block on a remote agent's reply, bounded only by that peer's own
``a2a_agents.<peer>.timeout`` (a urllib socket timeout on the HTTP request), so they must not sit
under the generic sequential-call deadline. Under the 420 s deadline they returned ``tool_timeout``
and abandoned the wait while the remote kept running (and could still finish/open a PR) — the same
orphan failure mode the ``delegate_task`` exemption already fixes."""
from agent import tool_executor as te


def test_a2a_peer_blocking_tools_are_exempt_from_the_sequential_deadline():
    assert "a2a_call" in te._SEQUENTIAL_DEADLINE_EXEMPT_TOOLS
    assert "a2a_orchestrate" in te._SEQUENTIAL_DEADLINE_EXEMPT_TOOLS
