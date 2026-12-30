"""Desktop discovery only surfaces live, same-user MCP listener hints."""
import json
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.mcp import running


def process(*ports, name="python", owner="me", args=None, ip="127.0.0.1"):
    proc = Mock()
    proc.name.return_value = name
    proc.username.return_value = owner
    proc.cmdline.return_value = args or [name, "-m", "demo_mcp", "--token", "private"]
    proc.net_connections.return_value = [
        SimpleNamespace(status="LISTEN", laddr=SimpleNamespace(ip=ip, port=port))
        for port in ports
    ]
    return proc


def collect(monkeypatch, *processes):
    monkeypatch.setattr(running.psutil, "Process", lambda: process())
    monkeypatch.setattr(running.psutil, "process_iter", lambda: iter(processes))
    return running.preview()


def test_listener_ownership_and_redaction(monkeypatch):
    other = process(9999, owner="other")
    gone = process(8811)
    gone.is_running.return_value = False
    denied = process(8812)
    denied.cmdline.side_effect = running.psutil.AccessDenied()
    result = collect(monkeypatch, other, gone, denied, process(8813, ip="0.0.0.0"),
                     process(5555, args=["python", "other.py", "--name", "mcp"]),
                     process(8787), process(8788, 8789))
    other.cmdline.assert_not_called()
    assert result == {"mcpServers": {"mcp-8787": {"url": "http://127.0.0.1:8787/mcp"}}, "skipped": 1}
    assert "private" not in json.dumps(result)


def test_select_listener_and_infer_sse(monkeypatch):
    proc = process(8000, 9000, ip="::1", args=["python", "fastmcp.py", "--port=9000", "--transport", "sse"])
    assert collect(monkeypatch, proc)["mcpServers"] == {
        "mcp-v6-9000": {"url": "http://[::1]:9000/sse", "transport": "sse"}}


@pytest.mark.parametrize("option", ["--transport=stdio", "--path=/private", "--ssl-keyfile=x"])
def test_unsupported_descriptors(monkeypatch, option):
    assert not collect(monkeypatch, process(8000, args=["python", "mcp.py", option]))["mcpServers"]


def test_real_listener_without_connecting(monkeypatch):
    proc = running.psutil.Process()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        monkeypatch.setattr(running.psutil, "process_iter", lambda: iter([proc]))
        monkeypatch.setattr(proc, "name", lambda: "demo-mcp")
        monkeypatch.setattr(proc, "cmdline", lambda: ["demo-mcp", "--port", str(port)])
        assert running.preview()["mcpServers"][f"mcp-{port}"]["url"] == f"http://127.0.0.1:{port}/mcp"
        listener.setblocking(False)
        with pytest.raises(BlockingIOError):
            listener.accept()
