"""Local viewers (Ink, Desktop, ``hermes tern``) get ``status.update {kind: "compacting"}`` only for a
real compaction. A warning that mentions compression drew a "Compacting context" divider for a
compaction that never ran."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from gateway.config import Platform


def _local_turn(published):
    from gateway.run_turn_runner import TurnRunner
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(
        source=SimpleNamespace(platform=Platform.LOCAL, chat_id='chat', chat_type='dm'),
        mute_notification_reply=False, _status_adapter=object(), _run_still_current=lambda: True,
        session_key='agent:main:local:dm:chat', run_generation=1, user_config={},
    )
    turn._runner = SimpleNamespace()
    turn._approval_owner = (SimpleNamespace(sessions={'s': SimpleNamespace()}), 's', 1)
    turn._publish_execution = lambda kind, payload: published.append((kind, payload)) or True
    return turn


def test_only_a_real_compaction_reaches_local_viewers_as_compacting():
    from agent.compaction.conversation_compression import COMPACTION_STATUS
    from gateway.warning_notifications import DiagnosticText

    published = []
    turn = _local_turn(published)
    notice = DiagnosticText("⚠ Configured auxiliary compression provider 'nous' is unavailable, so older "
                            "messages in long chats will be cut without a summary.")
    turn._status_callback_sync('lifecycle', notice)
    turn._status_callback_sync('lifecycle', COMPACTION_STATUS)

    assert [(kind, payload['kind']) for kind, payload in published] == [
        ('status.update', 'lifecycle'), ('status.update', 'compacting')]
    assert published[1][1]['text'] == COMPACTION_STATUS.strip()


def test_native_compaction_cancel_reset_is_local_viewer_only():
    published = []
    turn = _local_turn(published)
    turn._status_callback_sync("ready", "ready")
    assert published == [("status.update", {"kind": "ready", "text": "ready"})]

    from gateway.run_turn_runner import TurnRunner
    from gateway.session import SessionSource
    from gateway.turn_context import TurnContext

    delivered = []

    class Adapter:
        async def send(self, chat_id, text, metadata=None):
            delivered.append(text)

    async def exercise():
        loop = asyncio.get_running_loop()
        ctx = TurnContext(
            source=SessionSource(platform=Platform.TELEGRAM, chat_id="chat", chat_type="dm"),
            user_config={}, _run_still_current=lambda: True, _loop_for_step=loop,
        )
        ctx._status_adapter = Adapter()
        ctx._status_chat_id = "chat"
        ctx._status_thread_metadata = {}
        runner = TurnRunner(None, ctx)

        def emit():
            runner._status_callback_sync("ready", "ready")
            runner._status_callback_sync("lifecycle", "Ordinary status")
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=5)

        await asyncio.to_thread(emit)

    asyncio.run(exercise())
    assert delivered == ["Ordinary status"]
