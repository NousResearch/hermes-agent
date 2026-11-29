"""Pull-only servers must get the same diagnostics budget as push-only servers."""
import sys
from pathlib import Path

import pytest

from agent.lsp.client import LSPClient


@pytest.mark.asyncio
async def test_pull_uses_configured_wait_budget(tmp_path, monkeypatch):
    path = tmp_path / "slow.py"
    path.write_text("x: int = 'bad'\n")
    mock = Path(__file__).with_name("_mock_lsp_server.py")
    client = LSPClient(
        server_id="pull-budget-test", workspace_root=str(tmp_path),
        command=[sys.executable, str(mock)], cwd=str(tmp_path), env={"MOCK_LSP_SCRIPT": "silent"},
    )
    diagnostic = {"message": "synthetic type mismatch", "severity": 1}
    budgets = []

    async def slow_pull(method, params, *, timeout):
        # Model a pull-only response that needs 4s, without a timing-dependent sleep.
        assert method == "textDocument/diagnostic"
        budgets.append(timeout)
        if timeout < 4.0:
            raise TimeoutError
        return {"kind": "full", "items": [diagnostic]}

    await client.start()
    try:
        monkeypatch.setattr(client, "_send_request_with_retry", slow_pull)
        version = await client.open_file(str(path), language_id="python")
        assert await client.wait_for_diagnostics(str(path), version, timeout=5.0), budgets
        assert client.diagnostics_for(str(path), fresh_only=True) == [diagnostic]
        assert budgets == [5.0]
    finally:
        await client.shutdown()
