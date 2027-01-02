"""The server's document mirror must match disk after each incremental replacement."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from agent.lsp.client import LSPClient, file_uri


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "original",
    [
        'const face = "😀";',
        '// header\nconst letter = "𐐀";',
        'const word = "中文";',
        'const face = "😀";\n',
        "",
    ],
)
async def test_incremental_replacements_preserve_server_document(tmp_path, original):
    path = tmp_path / "sample.ts"
    client = LSPClient(
        server_id="incremental",
        workspace_root=str(tmp_path),
        command=[sys.executable, str(Path(__file__).with_name("_mock_lsp_server.py"))],
        env={"MOCK_LSP_SCRIPT": "incremental"},
    )
    await client.start()
    try:
        for text in (original, 'const next = "🚀";', "const done = true;"):
            path.write_text(text, encoding="utf-8")
            await client.open_file(str(path), language_id="typescript")
            hover = await asyncio.wait_for(
                client._send_request(
                    "textDocument/hover",
                    {
                        "textDocument": {"uri": file_uri(str(path))},
                        "position": {"line": 0, "character": 0},
                    },
                ),
                timeout=5,
            )
            assert hover["contents"]["value"] == path.read_text(encoding="utf-8")
    finally:
        await client.shutdown()


@pytest.mark.asyncio
async def test_incremental_mirror_survives_a_growing_edit_and_a_snapshot(tmp_path):
    path = tmp_path / "watched.ts"
    original = 'const face = "😀";\n'
    grown = original + 'const next = "🚀";\n'
    client = LSPClient(
        server_id="incremental",
        workspace_root=str(tmp_path),
        command=[sys.executable, str(Path(__file__).with_name("_mock_lsp_server.py"))],
        env={"MOCK_LSP_SCRIPT": "incremental", "MOCK_LSP_WATCH_PATH": str(path)},
    )

    async def mirror():
        hover = await asyncio.wait_for(
            client._send_request(
                "textDocument/hover",
                {"textDocument": {"uri": file_uri(str(path))}, "position": {"line": 0, "character": 0}},
            ),
            timeout=5,
        )
        return hover["contents"]["value"]

    path.write_text(original, encoding="utf-8")
    await client.start()
    try:
        await client.open_file(str(path), language_id="typescript")
        path.write_text(grown, encoding="utf-8")
        await client.open_file(str(path), language_id="typescript")
        assert await mirror() == grown

        # The pre-edit check's snapshot is not what's on disk. Diagnose that text, then restore.
        await client.open_file(str(path), language_id="typescript", text=original)
        assert await mirror() == original
        assert path.read_text(encoding="utf-8") == grown
        await client.open_file(str(path), language_id="typescript", text=grown)
        assert await mirror() == grown
    finally:
        await client.shutdown()
