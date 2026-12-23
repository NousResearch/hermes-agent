"""Messaging-adapter contract, Slack leg: the REAL gateway + REAL ``plugins/platforms/slack`` adapter.

The child is ``hermes gateway run`` on a throwaway HOME; the adapter's own SDK (slack_bolt Socket Mode + slack_sdk via the ``slack_shim`` sitecustomize) talks to
``tests/fakes/platforms/slack_standin.py``, a local stand-in shaped per the platform's published
API. Shared scenarios live in ``_contract.py``. This file also checks Slack-specific payloads
and lists the scenarios that are red on main (``KNOWN``: scenario -> (the bug's failure-message
pattern, reason); see ``_suite.py``: xfail only on that message, pass once the fix lands).
"""

from __future__ import annotations

import sys

import pytest

from tests.e2e.core.platforms import _contract as contract
from tests.e2e.core.platforms._drv_slack import SlackDriver
from tests.e2e.core.platforms._suite import rig_fixtures, run_scenario, scenario_params

pytestmark = [
    pytest.mark.spawns_gateway_lookalike,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group gateway harness"),
]

KNOWN: dict[str, tuple[str, str]] = {
    "planned_restart_notice": (
        r"a redelivered /restart restarted the gateway again|a second restart ack means the replayed /restart was obeyed",
        "#121325 a replayed /restart restarts the gateway again (guard needs Telegram update ids)"),
}
SKIP: dict[str, str] = {
    "heic_as_image": "the adapter only downloads https://*.slack.com file URLs (SSRF guard); a loopback "
                     "stand-in cannot serve one",
}

rig, rig_stream = rig_fixtures(SlackDriver)


@pytest.mark.parametrize("scenario", scenario_params(SKIP))
def test_contract(scenario: str, request: pytest.FixtureRequest, tmp_path) -> None:
    run_scenario(scenario, request, tmp_path, KNOWN)


def test_streamed_45k_posts_two_block_messages(rig_stream):
    """Exercise the SDK's actual JSON payloads and wait for preview cleanup."""
    rig = rig_stream
    user = rig.fresh_user()
    body = " ".join(f"w{i:04d}" for i in range(7500))
    rig.director.script("blockparts", contract.answer("parts", body, chunk_chars=1000, delay_per_chunk=0.03))
    inbound = rig.drv.dm("stream a long reply [in:blockparts]", user_id=user)
    contract.wait_reply(rig, inbound.chat_id, "parts")
    contract.barrier(rig, "partsbarrier", user_id=user, attempts=3)
    parts = [v for v in rig.drv.visible(inbound.chat_id) if v.extra.get("thread_ts") == inbound.message_id]
    assert len(parts) == 2, rig.ctx()
    words = [word for part in parts for word in part.text.split() if word.startswith("w")]
    assert words == body.split()
    posts = [call.params for call in rig.drv.sends(inbound.chat_id)
             if call.params.get("thread_ts") == inbound.message_id and call.params.get("blocks")]
    assert len(posts) == 2 and all("text" not in post for post in posts)
