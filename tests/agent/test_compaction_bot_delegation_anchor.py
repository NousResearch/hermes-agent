"""Bot-to-bot delegation tasks must survive context compression (#161347).

During Bot Mode delegation (``message_agent``), the inbound delivery is
persisted as a ``role="user"`` row typed ``display_kind="internal_notification"``
— the same typing as Kanban/daemon-heartbeat machine traffic. The compressor's
in-flight scan rejected every such row as non-actionable, so it skipped the
live delegated task and re-activated the older, already-finished human task
as ``[STILL IN PROGRESS]``.

A delegation delivery is a live instruction, not machine noise: the sender
stamps it ``Message from 🤖 <name> (@<handle>): ...`` (``tools/bot_mode_dm.py``).
These are behavior contracts against the real compressor functions: a
delegation row must anchor as the in-flight task while an operational
notification still must not.
"""

from agent.compaction.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER,
    _SUMMARY_END_MARKER,
    COMPRESSED_SUMMARY_METADATA_KEY,
    SUMMARY_PREFIX,
    ContextCompressor,
)


def _compressor() -> ContextCompressor:
    cc = ContextCompressor(
        model="test-model",
        threshold_percent=0.75,
        protect_first_n=5,
        protect_last_n=20,
        quiet_mode=True,
        config_context_length=40960,
        provider="test",
    )
    cc._generate_summary = lambda *a, **k: "Summary of earlier turns."
    return cc


def _delegation(task: str) -> dict:
    """A bot-to-bot delivery row, as persisted by the wake path."""
    return {
        "role": "user",
        "content": f"Message from 🤖 alice (@alice): {task}",
        "display_kind": "internal_notification",
    }


def _ops_notice(text: str) -> dict:
    """A Kanban/background completion wake, as persisted by the wake path."""
    return {
        "role": "user",
        "content": text,
        "display_kind": "internal_notification",
    }


def _human(text: str) -> dict:
    return {"role": "user", "content": text}


def _assistant(text: str, tool_calls=None) -> dict:
    msg: dict = {"role": "assistant", "content": text}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return msg


def test_delegation_delivery_is_actionable_but_ops_notice_is_not():
    cc = _compressor()
    # The live delegated task is user input worth anchoring.
    assert cc._is_actionable_user_turn(_delegation("Investigate topic Y")) is True
    # Routine machine traffic still must not anchor anything.
    assert cc._is_actionable_user_turn(_ops_notice("✔ Kanban T-1 done")) is False
    # A real human turn still is.
    assert cc._is_actionable_user_turn(_human("deploy the fix")) is True


def test_delegation_task_survives_compaction_instead_of_stale_task():
    """The issue's scenario: Task 1 finished, Task 2 arrived via delegation,
    compression fired mid-task. The restated task must be Task 2, not Task 1."""
    cc = _compressor()
    messages = [
        {"role": "system", "content": "sys"},
        _human("Investigate topic X"),
        _assistant("Task 1 done."),
        _delegation("Investigate topic Y"),
        _assistant(
            "",
            tool_calls=[
                {"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}
            ],
        ),
        {"role": "tool", "tool_call_id": "c1", "content": "tool output"},
    ]

    inflight = cc._find_inflight_user_task(messages)
    assert inflight is not None, "expected the delegated task to be in flight"
    assert "Investigate topic Y" in str(inflight.get("content")), (
        "in-flight scan skipped the delegation delivery and fell back to the "
        "finished human task"
    )

    carrier = {
        "role": "assistant",
        "content": SUMMARY_PREFIX
        + "\n## Summary\nran steps.\n\n"
        + _SUMMARY_END_MARKER,
        COMPRESSED_SUMMARY_METADATA_KEY: True,
    }
    compressed = [
        {"role": "system", "content": "sys"},
        carrier,
        _assistant(
            "step 0",
            tool_calls=[
                {"id": "c0", "function": {"name": "terminal", "arguments": "{}"}}
            ],
        ),
        {"role": "tool", "tool_call_id": "c0", "content": "tool output 0"},
    ]
    out = cc._reappend_inflight_user_task(compressed, inflight)
    restated = [m for m in out if _INFLIGHT_TASK_REPLAY_HEADER in str(m.get("content"))]
    assert len(restated) == 1, "expected exactly one restated in-flight task"
    assert "Investigate topic Y" in str(restated[0].get("content"))
    assert "Investigate topic X" not in str(restated[0].get("content")), (
        "compression re-activated the stale finished task instead of the "
        "delegated one (#161347)"
    )


def test_delegation_delivery_sets_auto_focus_topic_to_delegated_task():
    """Review follow-up on #162372: ``_derive_auto_focus_topic`` skipped every
    ``display_kind`` row, so a compressed summary's focus named only the
    finished human task (Task X) while the replay block carried the delegated
    Task Y. The delegated task must be the focus's most recent item."""
    cc = _compressor()
    messages = [
        {"role": "system", "content": "sys"},
        _human("Investigate topic X"),
        _assistant("Task 1 done."),
        _delegation("Investigate topic Y"),
        _ops_notice("✔ Kanban T-1 done"),
        _assistant("working on it"),
    ]
    focus = cc._derive_auto_focus_topic(messages)
    assert focus is not None, "expected a focus topic from the delegated task"
    assert "Investigate topic Y" in focus, (
        f"auto-focus skipped the delegation delivery: {focus!r}"
    )
    assert "Kanban T-1" not in focus, (
        f"auto-focus leaked an operational notification: {focus!r}"
    )
    last_item = [line for line in focus.splitlines() if line.startswith("- ")][-1]
    assert "Investigate topic Y" in last_item, (
        "the most recent focus item must be the delegated task, not the "
        f"finished human task: {focus!r}"
    )


def _tool_group(index: int) -> list[dict]:
    call_id = f"call_{index}"
    return [
        _assistant("", tool_calls=[{"id": call_id, "function": {"name": "inspect", "arguments": "x" * 440}}]),
        {"role": "tool", "tool_call_id": call_id, "content": f"result-{index}:" + "r" * 110},
    ]


def test_relay_qualified_delegation_survives_repeated_compression():
    """Review on #172303: the relay qualifies the stamp handle
    (``@alice@mini``), and the first compression's standalone restatement
    puts the replay frame before the stamp. Both forms must stay actionable,
    or the second compression falls back to the finished human task."""
    messages = [
        {"role": "system", "content": "sys"},
        _human("Investigate topic X"),
        _assistant("Task 1 done."),
        {
            "role": "user",
            "content": "Message from 🤖 alice (@alice@mini): Investigate topic Y",
            "display_kind": "internal_notification",
        },
    ]
    for index in range(30):
        messages.extend(_tool_group(index))
    for cycle in range(2):
        if cycle:
            for index in range(30, 60):
                messages.extend(_tool_group(index))
        cc = _compressor()
        inflight = cc._find_inflight_user_task(messages)
        assert inflight is not None and "Investigate topic Y" in str(inflight.get("content")), (
            f"cycle {cycle}: in-flight scan lost the delegated task"
        )
        assert "Investigate topic X" not in str(inflight.get("content"))
        focus = cc._derive_auto_focus_topic(messages)
        assert focus is not None and "Investigate topic Y" in focus, (
            f"cycle {cycle}: auto-focus lost the delegated task: {focus!r}"
        )
        messages = cc.compress(messages, current_tokens=90_000, force=True)
    restated = [m for m in messages if _INFLIGHT_TASK_REPLAY_HEADER in str(m.get("content"))]
    assert len(restated) == 1
    assert "Investigate topic Y" in str(restated[0].get("content"))
    assert "Investigate topic X" not in str(restated[0].get("content"))
