"""An Email turn must not deliver its typed memory recall indicator as a second email (#179173)."""

import asyncio
import socketserver
import threading

from contextlib import contextmanager
from email import policy
from email.parser import BytesParser

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider, RecallStatus
from agent.status_output import StatusOutputMixin
from gateway import run as gateway_run
from gateway.config import Platform, PlatformConfig
from gateway.run import _prepare_gateway_status_message
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from plugins.platforms.email.adapter import EmailAdapter


class _RecallProvider(MemoryProvider):
    @property
    def name(self):
        return "hindsight"

    def is_available(self):
        return True

    def initialize(self, session_id="", **kwargs):
        pass

    def get_tool_schemas(self):
        return []

    def handle_tool_call(self, tool_name, args, **kwargs):
        return ""

    def recall_status(self):
        return RecallStatus("Hindsight", 2)


def _recall_line():
    manager = MemoryManager()
    manager.add_provider(_RecallProvider())
    return manager.describe_recall()


class _SMTPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self):
        self.messages = []
        super().__init__(("127.0.0.1", 0), _SMTPHandler)


class _SMTPHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self._reply(b"220 loopback SMTP fixture\r\n")
        in_data = False
        data = []
        while line := self.rfile.readline():
            command = line.decode("ascii", "replace").strip()
            upper = command.upper()
            if in_data:
                if command == ".":
                    self.server.messages.append(b"".join(data))
                    data = []
                    in_data = False
                    self._reply(b"250 queued\r\n")
                else:
                    data.append(line[1:] if line.startswith(b"..") else line)
            elif upper.startswith(("EHLO", "HELO")):
                self._reply(b"250-loopback\r\n250-AUTH PLAIN LOGIN\r\n250 SIZE 5000000\r\n")
            elif upper.startswith("AUTH "):
                self._reply(b"235 2.7.0 accepted\r\n")
            elif upper.startswith(("MAIL FROM", "RCPT TO")):
                self._reply(b"250 accepted\r\n")
            elif upper == "DATA":
                in_data = True
                self._reply(b"354 send message\r\n")
            elif upper == "RSET":
                self._reply(b"250 reset\r\n")
            elif upper == "NOOP":
                self._reply(b"250 ok\r\n")
            elif upper == "QUIT":
                self._reply(b"221 bye\r\n")
                return
            else:
                self._reply(b"500 unsupported\r\n")

    def _reply(self, response):
        self.wfile.write(response)
        self.wfile.flush()


@contextmanager
def _smtp_server():
    with _SMTPServer() as smtp:
        thread = threading.Thread(target=smtp.serve_forever, daemon=True)
        thread.start()
        try:
            yield smtp
        finally:
            smtp.shutdown()
            smtp.server_close()
            thread.join(timeout=5)


def test_recall_status_does_not_become_a_standalone_email(tmp_path, monkeypatch):
    """Exercise the real status callback and EmailAdapter SMTP send against loopback."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))

    with _smtp_server() as smtp:
        monkeypatch.setenv("EMAIL_ADDRESS", "hermes@loopback.test")
        monkeypatch.setenv("EMAIL_PASSWORD", "fixture-only")
        monkeypatch.setenv("EMAIL_SMTP_HOST", "127.0.0.1")
        monkeypatch.setenv("EMAIL_SMTP_PORT", str(smtp.server_address[1]))
        monkeypatch.setenv("EMAIL_SMTP_SECURITY", "plain")

        adapter = EmailAdapter(PlatformConfig(enabled=True))
        source = SessionSource(platform=Platform.EMAIL, chat_id="sender@loopback.test", user_id="sender@loopback.test")
        ctx = TurnContext(
            source=source, user_config={}, _run_still_current=lambda: True,
            _status_adapter_pinned=adapter, _status_chat_id=source.chat_id, _status_thread_metadata={},
        )
        turn = TurnRunner(None, ctx)
        monkeypatch.setattr(gateway_run, "safe_schedule_threadsafe", lambda coro, *args, **kwargs: asyncio.run(coro))
        agent = StatusOutputMixin()
        agent.suppress_status_output = True
        agent.status_callback = turn._status_callback_sync

        recall = _recall_line()
        agent._emit_status(recall)
        asyncio.run(adapter.send(source.chat_id, "The assistant's actual reply."))

    sent = [BytesParser(policy=policy.default).parsebytes(raw) for raw in smtp.messages]
    assert [message.get_body(preferencelist=("plain",)).get_content().strip() for message in sent] == [
        "The assistant's actual reply."
    ]
    assert _prepare_gateway_status_message(Platform.EMAIL, "lifecycle", recall) == str(recall)
    assert _prepare_gateway_status_message(Platform.SLACK, "lifecycle", recall) == str(recall)


def test_recall_status_still_uses_edit_capable_adapter(monkeypatch):
    sent = []

    class EditableAdapter:
        async def send_or_update_status(self, chat_id, status_key, content, metadata=None):
            sent.append((chat_id, status_key, content, metadata))

    source = SessionSource(platform=Platform.SLACK, chat_id="D1", user_id="U1")
    ctx = TurnContext(
        source=source, user_config={}, _run_still_current=lambda: True,
        _status_adapter_pinned=EditableAdapter(), _status_chat_id=source.chat_id, _status_thread_metadata={},
    )
    turn = TurnRunner(None, ctx)
    monkeypatch.setattr(gateway_run, "safe_schedule_threadsafe", lambda coro, *args, **kwargs: asyncio.run(coro))
    agent = StatusOutputMixin()
    agent.suppress_status_output = True
    agent.status_callback = turn._status_callback_sync

    recall = _recall_line()
    agent._emit_status(recall)

    assert sent == [("D1", "lifecycle", str(recall), {})]
