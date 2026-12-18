"""Slack session keys round-trip: the parser must know the workspace slot the builder emits (#141356).

``build_session_key`` inserts the Slack workspace ``scope_id`` between the chat_type and the chat id
(``agent:main:slack:group:<T…>:<C…>``). The parser assumed ``parts[4]`` was always the chat id, so
every Slack key parsed to a chat id of the WORKSPACE and, for DMs and threads, to a thread slot
shifted by one — which is why async-delegation results never reached the chat that asked for them.
"""

from typing import Any

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner, _parse_session_key
from gateway.session import SessionSource, build_session_key

WORKSPACE = "T0123ABCD"
CHANNEL = "C0456EFGH"
DM = "D0789IJKL"
THREAD = "1700000000.000100"


@pytest.mark.parametrize(
    "source",
    [
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id=WORKSPACE),
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="thread", scope_id=WORKSPACE,
                      thread_id=THREAD),
        SessionSource(platform=Platform.SLACK, chat_id=DM, chat_type="dm", scope_id=WORKSPACE, thread_id=THREAD),
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id=WORKSPACE,
                      user_id="U0123ABCD"),
        # A relay connector's tenant id need not look like a Slack workspace id.
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", scope_id="acme-tenant"),
        SessionSource(platform=Platform.SLACK, chat_id=CHANNEL, chat_type="group", user_id="U0123ABCD"),
        SessionSource(platform=Platform.SLACK, chat_id=DM, chat_type="dm", thread_id=THREAD),
        SessionSource(platform=Platform.TELEGRAM, chat_id="123", chat_type="dm", thread_id="42"),
    ],
)
def test_parse_is_the_inverse_of_build(source):
    parsed = _parse_session_key(build_session_key(source))
    assert parsed is not None
    assert parsed["platform"] == source.platform.value
    assert parsed["chat_id"] == source.chat_id
    assert parsed.get("scope_id") == source.scope_id
    if source.chat_type in {"dm", "thread"}:
        assert parsed.get("thread_id") == source.thread_id


class _EventRunner:
    """Enough of a runner for the key-only fallback: no stored origin, nothing cached."""

    class session_store:
        @staticmethod
        def _ensure_loaded():
            raise RuntimeError("store unavailable in this test")

    @staticmethod
    def _get_cached_session_source(session_key):
        return None


def test_async_delegation_completion_routes_to_the_slack_dm_thread_that_asked():
    """The reported case: a Slack DM thread whose completion carries only its session key."""
    runner: Any = _EventRunner()
    evt = {"session_key": f"agent:main:slack:dm:{WORKSPACE}:{DM}:{THREAD}"}
    GatewayRunner._enrich_async_delegation_routing(runner, evt)
    assert (evt["chat_id"], evt["scope_id"], evt["thread_id"]) == (DM, WORKSPACE, THREAD)
    # The delivery source when only the key survives (enrichment skipped) reads the same slots.
    source = GatewayRunner._build_process_event_source(runner, {"session_key": evt["session_key"]})
    assert source is not None and source.platform is Platform.SLACK
    assert (source.chat_type, source.chat_id, source.scope_id, source.thread_id) == ("dm", DM, WORKSPACE, THREAD)
