"""Full progress leaves Slack status and the native answer stream owned by the answer."""
from unittest.mock import AsyncMock
import pytest
from gateway.config import Platform
from tests.gateway.test_slack_native_streaming import _make_adapter
from tests.gateway.test_run_progress_topics import _run_with_agent, DuplicateNativeToolsAgent, NativeTaskCardAdapter


@pytest.mark.asyncio
async def test_literal_progress_preserves_assistant_status_until_final():
    adapter, client = _make_adapter()
    adapter.stop_typing = type(adapter).stop_typing.__get__(adapter)
    client.chat_postMessage.return_value = {"ok": True, "ts": "progress"}
    client.assistant_threads_setStatus = AsyncMock()
    key = ("", "C123", "parent")
    adapter._active_status_threads[key] = {"thread_ts": "parent", "team_id": ""}
    metadata = {"thread_id": "parent", "_interim_send": True, "_literal_text": True}
    assert (await adapter.send("C123", "tool arguments", metadata=metadata)).success
    assert key in adapter._active_status_threads
    client.assistant_threads_setStatus.assert_not_awaited()
    await adapter.send("C123", "final answer", metadata={"thread_id": "parent"})
    assert key not in adapter._active_status_threads
    client.assistant_threads_setStatus.assert_awaited_once()


class ProgressAndNativeAgent(DuplicateNativeToolsAgent):
    def run_conversation(self, *args, **kwargs):
        self.tool_progress_callback("tool.started", "web_search", "alpha", {"query": "alpha"})
        return super().run_conversation(*args, **kwargs)


@pytest.mark.asyncio
async def test_explicit_full_bypasses_native_task_cards(monkeypatch, tmp_path):
    adapter, result = await _run_with_agent(
        monkeypatch, tmp_path, ProgressAndNativeAgent, session_id="full-native-bypass",
        config_data={"display": {"tool_progress": "full"}}, platform=Platform.SLACK,
        chat_id="C1", thread_id="thread-1", adapter_cls=NativeTaskCardAdapter,
        user_id="U1", scope_id="T1")
    assert result["final_response"] == "done"
    assert not adapter.native_updates and not adapter.native_stops
    assert adapter.sent
    assert all(item["metadata"]["_literal_text"] for item in adapter.sent)
