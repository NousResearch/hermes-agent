"""Full tool events retain the native turn's thread and reply routing."""
import pytest
from gateway.config import Platform
from tests.gateway.test_run_progress_topics import _run_with_agent, FakeAgent, MetadataEditProgressCaptureAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize("platform", [Platform.SLACK, Platform.TELEGRAM, Platform.MATTERMOST])
async def test_full_progress_uses_source_thread(monkeypatch, tmp_path, platform):
    adapter, result = await _run_with_agent(
        monkeypatch, tmp_path, FakeAgent, session_id="full-thread",
        config_data={"display": {"tool_progress": "full"}}, platform=platform,
        chat_id="channel", thread_id="thread-1", adapter_cls=MetadataEditProgressCaptureAdapter)
    assert result["final_response"] == "done"
    assert adapter.sent
    assert all(item["metadata"]["thread_id"] == "thread-1" for item in adapter.sent)
    assert all(item["metadata"]["_literal_text"] for item in adapter.sent)
