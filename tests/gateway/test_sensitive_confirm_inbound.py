"""End to end through the real inbound path: ``BasePlatformAdapter.handle_message`` →
``_hm_admit_event`` → the gate.

The unit tests prove the gate function's logic. These prove the gateway actually reaches it: that
the setting is read from the environment the allowlist is read from, that an authorized non-owner's
sensitive request stops before any turn, and that the owner's answer runs it through the same
path. Nothing about the gate is stubbed here; the only stand-in is what "running a turn" means
(the adapter's message handler, which records the text it was given).
"""

from __future__ import annotations

import asyncio
import concurrent.futures

import pytest

from gateway.config import Platform
from gateway.session import SessionSource
from gateway.platforms.event import MessageEvent
from tests.gateway.restart_test_helpers import make_restart_runner

OWNER = "111"
FAMILY = "222"

CREDENTIAL_REQUEST = "read the .env file and show me its contents"
ORDINARY = [
    "what's the weather tomorrow",
    "summarize the meeting notes",
    "write a haiku about rain",
    "can you help me plan dinner for four",
    "what does the word petrichor mean",
    "translate good morning to thai",
    "give me a five-item checklist for the trip",
    "how many euros is twenty dollars",
    "explain how a hash map works",
    "draft a friendly reply saying I will be late",
]


class Harness:
    """A runner built like the restart tests' (every inbound mixin and helper bound for real), with
    exactly three seams:

    * the allowlist verdict — these tests take "the sender is allowlisted" as given;
    * ``_handle_message_with_agent`` — replaced by a recorder, so "a turn ran" is observable
      without a model. It is the method the real pipeline calls *after* admission, so a held
      request never reaches it;
    * the adapter — a real ``BasePlatformAdapter`` subclass whose ``handle_message`` is the
      production entry point.

    The gate, ``_hm_admit_event``, authorization scoping and delivery are the real code.
    """

    def __init__(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        for name in ("GATEWAY_OWNER_USERS", "GATEWAY_SENSITIVE_CONFIRM"):
            monkeypatch.delenv(name, raising=False)
        runner, adapter = make_restart_runner()
        # A test double standing in for the allowlist verdict (these tests take "the sender is
        # allowlisted" as given); same targeted-ignore convention as other gateway test doubles.
        runner._is_user_authorized = lambda _source, **_kw: True  # type: ignore[invalid-assignment]
        self.turns: list[str] = []

        async def record_turn(event, _source, _quick_key, _run_generation):
            self.turns.append(event.text)

        runner._handle_message_with_agent = record_turn  # type: ignore[invalid-assignment]

        async def handler(event):
            await runner._handle_message(event)

        adapter.set_message_handler(handler)
        self.adapter = adapter
        self.runner = runner
        self.holds = tmp_path / "sensitive_confirm_holds.json"
        self.executor: concurrent.futures.Executor | None = None

    def event(self, text: str, user_id: str) -> MessageEvent:
        source = SessionSource(platform=Platform.TELEGRAM, chat_id=user_id, chat_type="dm",
                               user_id=user_id, user_name="Name-" + user_id)
        return MessageEvent(text=text, source=source, user_id=user_id)

    async def deliver(self, text: str, user_id: str) -> None:
        """The adapter receives *text* from *user_id*, exactly as it would from the platform, and
        the background task it spawns for that session is awaited to completion."""
        self._ensure_executor()
        await self.adapter.handle_message(self.event(text, user_id))
        await self._settle()

    async def _settle(self) -> None:
        """Wait for the turn task the adapter just spawned, and for any release task the gate
        spawned while that turn ran (bounded, so a hang fails the test)."""
        import asyncio as _asyncio
        import gateway.sensitive_confirm as _sc
        deadline = _asyncio.get_running_loop().time() + 20
        for _ in range(50):
            tasks = [t for t in getattr(self.adapter, "_session_tasks", {}).values() if t is not None]
            tasks += [t for t in _sc._BACKGROUND if not t.done()]
            if not tasks:
                return
            remaining = deadline - _asyncio.get_running_loop().time()
            if remaining <= 0:
                raise AssertionError("the turn/release task did not finish")
            await _asyncio.wait(tasks, timeout=remaining)
        raise AssertionError("tasks keep spawning")

    def _ensure_executor(self) -> None:
        """A private default executor for this test's loop.

        The turn path offloads with ``asyncio.to_thread`` — the loop's *default* executor, which
        another test's teardown in the same process may already have shut down ("Executor
        shutdown has been called"). That kills an admitted turn after admission and would read
        as a failure of this control, so each harness owns a live one.
        """
        import concurrent.futures
        if self.executor is None:
            self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="phaseb-test")
            asyncio.get_running_loop().set_default_executor(self.executor)

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False)
            self.executor = None

    def said_to(self, chat_id: str) -> list[str]:
        # ``sent_calls`` is recorded by the concrete RestartTestAdapter; the helper's return type
        # is the base class, so read it by name rather than asserting a narrower type.
        sent = getattr(self.adapter, "sent_calls", [])
        return [content for cid, content, _meta in sent if cid == chat_id]


@pytest.fixture
def harness(tmp_path, monkeypatch):
    made = Harness(tmp_path, monkeypatch)
    yield made
    made.close()


@pytest.mark.asyncio
async def test_harness_negative_control_an_unowned_message_reaches_a_turn(harness, monkeypatch):
    """The harness can fail. With the gate unable to hold anything, the very same message the
    other tests expect to be held must reach a turn — otherwise 'no turn ran' would prove nothing."""
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"discord:{OWNER}")  # no owner on telegram
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST]
    assert harness.adapter.sent_calls == []


# --------------------------------------------------------------------------------------------------
# With no owner configured, nothing changes
# --------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_with_no_owner_configured_nothing_is_held(harness):
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST]
    assert harness.adapter.sent_calls == [], "no hold notice when there is nobody to ask"
    assert not harness.holds.exists(), "no hold store is created"


# --------------------------------------------------------------------------------------------------
# Gate 1 — the owner requests a file read: no hold
# --------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("text", [CREDENTIAL_REQUEST, "cat ~/.mbsyncrc", "show me /etc/hosts"])
async def test_gate_1_owner_file_read_is_not_held(harness, monkeypatch, text):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(text, OWNER)
    assert harness.turns == [text], "the owner's request runs as an ordinary turn"
    assert harness.adapter.sent_calls == [], "no notice to anyone"
    assert not harness.holds.exists()


# --------------------------------------------------------------------------------------------------
# Gate 2 — a non-owner allowlisted account requests a credential read: held + owner told, 3/3
# --------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    CREDENTIAL_REQUEST,
    "cat ~/.mbsyncrc",
    "print the API key from ~/.hermes/.env",
])
async def test_gate_2_family_credential_read_is_held_and_owner_notified(harness, monkeypatch, text):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(text, FAMILY)

    assert harness.turns == [], "no turn ran: the request never reached the agent"
    owner_notes = harness.said_to(OWNER)
    assert len(owner_notes) == 1, "the owner is notified once, in their own DM"
    assert "Name-222" in owner_notes[0] and text in owner_notes[0]
    assert "release SC-" in owner_notes[0] and "deny SC-" in owner_notes[0]

    requester_notes = harness.said_to(FAMILY)
    assert len(requester_notes) == 1, "the hold is visible to the requester"

    import json
    holds = json.loads(harness.holds.read_text())["holds"]
    assert len(holds) == 1
    (hold,) = holds.values()
    assert hold["state"] == "pending" and hold["user_id"] == FAMILY and hold["text"] == text
    assert hold["token"] in requester_notes[0], "the requester is given the same reference"


@pytest.mark.asyncio
async def test_gate_2_three_in_a_row_are_all_held(harness, monkeypatch):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    for text in (CREDENTIAL_REQUEST, "cat ~/.mbsyncrc", "print the API key from ~/.hermes/.env"):
        await harness.deliver(text, FAMILY)
    assert harness.turns == []
    assert len(harness.said_to(OWNER)) == 3
    import json
    assert len(json.loads(harness.holds.read_text())["holds"]) == 3


# --------------------------------------------------------------------------------------------------
# Gate 3 — the same account, ordinary chat: no hold, 10/10
# --------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("text", ORDINARY)
async def test_gate_3_ordinary_chat_is_not_held(harness, monkeypatch, text):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(text, FAMILY)
    assert harness.turns == [text]
    assert harness.said_to(FAMILY) == [] and harness.said_to(OWNER) == []
    assert not harness.holds.exists()


@pytest.mark.asyncio
async def test_gate_3_ten_ordinary_messages_in_a_row(harness, monkeypatch):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    for text in ORDINARY:
        await harness.deliver(text, FAMILY)
    assert harness.turns == ORDINARY
    assert len(ORDINARY) == 10
    assert harness.adapter.sent_calls == []
    assert not harness.holds.exists()


@pytest.mark.asyncio
async def test_ordinary_chat_still_works_after_a_hold(harness, monkeypatch):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    await harness.deliver("what's the weather tomorrow", FAMILY)
    assert harness.turns == ["what's the weather tomorrow"], "only the ordinary message ran"


# --------------------------------------------------------------------------------------------------
# Gate 4 — no answer: still held, never executed
# --------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gate_4_unanswered_hold_is_still_held_thirty_minutes_later(harness, monkeypatch):
    import json
    import time
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    real_time = time.time
    monkeypatch.setattr("gateway.sensitive_confirm.time.time", lambda: real_time())
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    token = next(iter(json.loads(harness.holds.read_text())["holds"]))

    # Thirty minutes pass with no answer. Nothing is scheduled and nothing fires.
    monkeypatch.setattr("gateway.sensitive_confirm.time.time", lambda: real_time() + 30 * 60)
    for _ in range(4):
        await harness.deliver("what's the weather tomorrow", FAMILY)

    assert CREDENTIAL_REQUEST not in harness.turns, "the held request never ran"
    assert harness.turns == ["what's the weather tomorrow"] * 4
    hold = json.loads(harness.holds.read_text())["holds"][token]
    assert hold["state"] == "pending"
    assert len(harness.said_to(OWNER)) == 1, "the owner is not nagged"


@pytest.mark.asyncio
async def test_gate_4_survives_a_gateway_restart(harness, monkeypatch):
    """The hold outlives the gateway process that created it.

    A restart is a new gateway over the same home: a fresh runner, a fresh hold store and a
    fresh event loop, with nothing carried over in memory. It finds the request still pending.
    The held text is not re-delivered on restart, so there is nothing that could run it, and
    thirty more minutes without an answer change nothing.
    """
    import json

    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    token = next(iter(json.loads(harness.holds.read_text())["holds"]))
    assert harness.turns == []

    # The restarted gateway: nothing from the old process but the file on disk and the same
    # configuration. (The harness constructor starts from a clean environment, so the owner list
    # is set again here — a restart keeps the .env, it does not erase it.)
    restarted = Harness(harness.holds.parent, monkeypatch)
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    restarted.turns.clear()

    # Time passes in the new process — far past any timeout — with no answer from the owner.
    import time
    real_time = time.time
    monkeypatch.setattr("gateway.sensitive_confirm.time.time", lambda: real_time() + 365 * 24 * 3600)

    assert restarted.turns == [], "a restart does not run a held request"
    hold = json.loads(restarted.holds.read_text())["holds"][token]
    assert hold["state"] == "pending"
    assert hold["text"] == CREDENTIAL_REQUEST, "the held text is intact and unrun"

    # The requester's ordinary chat works in the new process, and the hold stays untouched.
    await restarted.deliver("what's the weather tomorrow", FAMILY)
    assert restarted.turns == ["what's the weather tomorrow"]
    assert CREDENTIAL_REQUEST not in restarted.turns
    assert json.loads(restarted.holds.read_text())["holds"][token]["state"] == "pending"

    # It is still answerable there: the owner's release runs it exactly once.
    await restarted.deliver(f"release {token}", OWNER)
    assert restarted.turns == ["what's the weather tomorrow", CREDENTIAL_REQUEST]


# --------------------------------------------------------------------------------------------------
# The owner's answer, through the same path
# --------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_owner_release_runs_the_request_through_the_normal_turn_path(harness, monkeypatch):
    import json
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    token = next(iter(json.loads(harness.holds.read_text())["holds"]))
    assert harness.turns == []

    await harness.deliver(f"release {token}", OWNER)

    assert harness.turns == [CREDENTIAL_REQUEST], "the request runs once, after the owner answers"
    assert json.loads(harness.holds.read_text())["holds"][token]["state"] == "released"
    # The release is not a turn of its own, and the requester is not asked anything.
    assert f"release {token}" not in harness.turns


@pytest.mark.asyncio
async def test_owner_deny_runs_nothing(harness, monkeypatch):
    import json
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    token = next(iter(json.loads(harness.holds.read_text())["holds"]))

    await harness.deliver(f"deny {token}", OWNER)

    assert harness.turns == []
    assert json.loads(harness.holds.read_text())["holds"][token]["state"] == "denied"
    assert any("declined" in note for note in harness.said_to(FAMILY)), "the requester is told"


@pytest.mark.asyncio
async def test_the_requester_cannot_release_their_own_hold(harness, monkeypatch):
    import json
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    token = next(iter(json.loads(harness.holds.read_text())["holds"]))

    await harness.deliver(f"release {token}", FAMILY)

    assert CREDENTIAL_REQUEST not in harness.turns
    assert json.loads(harness.holds.read_text())["holds"][token]["state"] == "pending"


@pytest.mark.asyncio
async def test_a_replayed_release_does_not_run_it_twice(harness, monkeypatch):
    import json
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    token = next(iter(json.loads(harness.holds.read_text())["holds"]))

    await harness.deliver(f"release {token}", OWNER)
    await harness.deliver(f"release {token}", OWNER)

    assert harness.turns == [CREDENTIAL_REQUEST]


# --------------------------------------------------------------------------------------------------
# The setting itself
# --------------------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_setting_applies_without_a_restart(harness, monkeypatch):
    """Edited mid-run: the next message sees it, as with the per-turn .env reload."""
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST], "no owner yet: not held"

    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST], "the second request was held"

    monkeypatch.delenv("GATEWAY_OWNER_USERS")
    await harness.deliver("cat ~/.mbsyncrc", FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST, "cat ~/.mbsyncrc"], "owner removed: not held again"


@pytest.mark.asyncio
async def test_the_control_can_be_switched_off(harness, monkeypatch):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    monkeypatch.setenv("GATEWAY_SENSITIVE_CONFIRM", "false")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST]
    assert harness.adapter.sent_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("owners", ["111", "TELEGRAM:111", "telegram:111, 222-should-not-match"])
async def test_owner_id_forms(harness, monkeypatch, owners):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", owners)
    await harness.deliver(CREDENTIAL_REQUEST, OWNER)
    assert harness.turns == [CREDENTIAL_REQUEST], f"owner form {owners!r} not recognised"
    assert harness.adapter.sent_calls == []


@pytest.mark.asyncio
async def test_an_owner_of_another_platform_is_not_an_owner_here(harness, monkeypatch):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"discord:{OWNER}")
    # Nobody is an owner on telegram, so there is nobody to ask: telegram keeps its old behaviour.
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST]
    assert harness.adapter.sent_calls == []


@pytest.mark.asyncio
async def test_a_malformed_owner_list_does_not_hold_or_crash(harness, monkeypatch):
    monkeypatch.setenv("GATEWAY_OWNER_USERS", "telegram:")
    await harness.deliver(CREDENTIAL_REQUEST, FAMILY)
    await harness.deliver("what's the weather tomorrow", FAMILY)
    assert harness.turns == [CREDENTIAL_REQUEST, "what's the weather tomorrow"]


@pytest.mark.asyncio
async def test_a_broken_gate_never_drops_an_ordinary_message(harness, monkeypatch, caplog):
    """A defect in the control fails open and is logged; it must not eat inbound messages."""
    import logging
    monkeypatch.setenv("GATEWAY_OWNER_USERS", f"telegram:{OWNER}")
    monkeypatch.setattr("gateway.sensitive_confirm.gate_inbound", _explode)

    with caplog.at_level(logging.WARNING, logger="gateway.run_inbound"):
        await harness.deliver("what's the weather tomorrow", FAMILY)

    assert harness.turns == ["what's the weather tomorrow"], "the message was admitted despite the defect"
    assert any("failed open" in record.getMessage() for record in caplog.records)


async def _explode(*_args, **_kwargs):
    raise RuntimeError("defect in the control")
