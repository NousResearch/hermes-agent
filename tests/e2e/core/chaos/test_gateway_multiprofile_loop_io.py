"""A real multiplexed gateway serving six profiles answers routed turns without reading any
profile's ``.env`` or ``config.yaml`` on its event loop.

Each turn used to re-enter the routed and transport profiles' scopes from synchronous helpers on
the loop (authorization, the activity probe, media delivery, the agent-run wrapper), and every
entry re-read those files there. On an antivirus-scanned Windows disk an open can stall for
seconds, so a busy multi-profile gateway missed its liveness probes and exited 75 several times a
day (#153063). This drives the production entry point (``python -m gateway.run``) with the chaos
fake platform and the fake LLM provider; the fake adapter records profile-file opens on the loop
thread (and, with ``CHAOS_FAKE_LOOP_AUDIT_SLOW_MS``, stretches each one like an AV scan).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.e2e.core.chaos import _gateway_fake_platform as fake_platform
from tests.e2e.core.chaos._gateway_harness import GatewayProc
from tests.e2e.core.chaos._helpers import chaos_config, new_tag
from tests.fakes.fake_llm_provider import FakeLLMServer, Text

PROFILES = ("data-steward", "dev_coder", "dev_explorer", "dev_reviewer", "media-ops")
CHATS = ("chaos-chat", *(f"chat-{p}" for p in PROFILES))
TURN_DEADLINE_S = 120.0
# Each audited open on the loop sleeps this long, like a per-file AV scan on the reporter's host.
SLOW_OPEN_MS = 50
REPLY = "loop probe reply"


def _routes() -> str:
    return "".join(
        f"    - name: r-{p}\n      platform: {fake_platform.PLATFORM_NAME}\n      chat_id: chat-{p}\n      profile: {p}\n"
        for p in PROFILES)


@pytest.fixture
def gateway(tmp_path):
    # Secondary profiles enable no toolset for the fake platform, so their turn requests carry no
    # ``tools`` and the fake classes them as auxiliary: answer both kinds with the reply.
    srv = FakeLLMServer(script=lambda _rec: Text(REPLY), aux=lambda _rec: Text(REPLY))
    srv.start()
    extra = ("gateway:\n  multiplex_profiles: true\n  loop_watchdog: false\n  profile_routes:\n" + _routes())
    gw = GatewayProc(tmp_path, srv.base_url, tag=new_tag(), extra_config=extra, extra_env={
        fake_platform.LOOP_AUDIT_ENV: "1", fake_platform.LOOP_AUDIT_SLOW_ENV: str(SLOW_OPEN_MS)})
    for name in PROFILES:
        home = gw.hermes_home / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text(chaos_config(srv.base_url), encoding="utf-8")
        (home / ".env").write_text(f"OPENAI_API_KEY=sk-fake-{name}\n{fake_platform.ALLOW_ALL_ENV}=true\n",
                                   encoding="utf-8")
    try:
        gw.start()
        yield gw
    finally:
        gw.stop()
        srv.stop()


def _round(gw: GatewayProc, label: str) -> None:
    """One message per chat, all in flight together; every turn must reach the model, answer with
    its reply and complete successfully before the round ends (a failed turn proves nothing)."""
    sent = []
    for chat in CHATS:
        since = gw.mark()
        sent.append((chat, gw.send_user(f"{label} on {chat}", chat=chat), since))
    for chat, msg_id, since in sent:
        reply = gw.wait_for(lambda e, c=chat: e.ev == "send" and e.data.get("chat") == c
                            and REPLY in (e.data.get("text") or ""), TURN_DEADLINE_S, f"reply on {chat}", since=since)
        assert reply is not None, f"no model reply on {chat} within {TURN_DEADLINE_S}s\n{gw.log_tail()}"
        done = gw.wait_for(lambda e, i=msg_id: e.ev == "complete" and e.data.get("id") == i,
                           TURN_DEADLINE_S, f"complete {msg_id}", since=since)
        assert done is not None and "SUCCESS" in str(done.data.get("outcome")), (
            f"turn {msg_id} on {chat} did not complete successfully: {done and done.data}\n{gw.log_tail()}")


def _audit(gw: GatewayProc, op: str) -> dict:
    since = gw.mark()
    gw.send_op(op)
    event = gw.wait_for(lambda e: e.ev == op, 30, op, since=since)
    assert event is not None, f"the fake adapter never answered {op!r}\n{gw.log_tail()}"
    return event.data


def test_routed_turns_read_no_profile_file_on_the_event_loop(gateway):
    gw = gateway
    # Warm-up round: first contact (onboarding note, sessions created) and startup watchers settle.
    _round(gw, "warm-up")
    _audit(gw, "audit_reset")
    hb_from = gw.mark()
    for n in range(2):
        _round(gw, f"turn {n}")
    opens = _audit(gw, "audit")["opens"]
    gaps = [float(e.data.get("max_gap") or 0) for e in gw.events_between(hb_from) if e.ev == "hb"]
    print("LOOP_AUDIT " + json.dumps({"turns": 2 * len(CHATS), "loop_profile_file_opens": len(opens),
                                      "max_loop_gap_s": max(gaps, default=0.0), "slow_open_ms": SLOW_OPEN_MS}))
    by_file: dict[str, int] = {}
    for item in opens:
        key = "/".join(Path(item["path"]).parts[-2:])
        by_file[key] = by_file.get(key, 0) + 1
    assert not opens, (f"{len(opens)} profile-file opens on the event loop during {2 * len(CHATS)} routed turns "
                       f"{by_file}; first stack:\n  " + "\n  ".join(opens[0]["stack"]))
