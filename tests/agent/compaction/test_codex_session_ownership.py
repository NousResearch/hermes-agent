"""Codex app-server compaction acts only on the session it started with (review of #180936).

Zero-mock: a real ``AIAgent``, real ``CodexAppServerSession`` objects and the real JSON-RPC client over stdio. The only
stand-in is the ``codex`` executable, a script that logs each request with its pid, so a restarted session shows up as
one more process. Teardown is the agent's own ``_close_codex_session`` (eviction, /new and agent close run it).
"""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from pathlib import Path

import pytest

from agent.compaction.conversation_compression import COMPACTION_STATUS
from agent.transports.codex_app_server_session import CodexAppServerSession
from tests.fakes.fake_llm_provider import FakeLLMServer, write_hermes_home

pytestmark = pytest.mark.platforms("posix")  # the stand-in codex is a shebang script

_CODEX = """#!{python}
import json, os, sys

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

thread = "thread-%d" % os.getpid()
for line in sys.stdin:
    msg = json.loads(line)
    with open({log!r}, "a", encoding="utf-8") as log:
        log.write(json.dumps([os.getpid(), msg["method"]]) + "\\n")
    if msg["method"] == "thread/compact/start" and os.path.exists({exit_flag!r}):
        sys.exit(0)
    if "id" not in msg:
        continue
    send({{"id": msg["id"], "result": {{"thread": {{"id": thread}}}} if msg["method"] == "thread/start" else {{}}}})
    if msg["method"] == "thread/compact/start":
        turn = {{"threadId": thread, "turn": {{"id": "compact-1", "status": "inProgress"}}}}
        send({{"method": "turn/started", "params": turn}})
        if not os.path.exists({hold!r}):
            turn["turn"]["status"] = "completed"
            send({{"method": "turn/completed", "params": turn}})
"""


class _Codex:
    """The stand-in executable and what its processes were asked."""

    def __init__(self, root: Path) -> None:
        self.bin, self.log, self.hold = root / "codex", root / "requests.jsonl", root / "hold"
        self.exit_flag = root / "exit-on-compact"
        script = _CODEX.format(python=sys.executable, log=str(self.log), hold=str(self.hold), exit_flag=str(self.exit_flag))
        self.bin.write_text(script, encoding="utf-8")
        self.bin.chmod(0o755)
        self.root, self.sessions = root, []

    def started_session(self) -> CodexAppServerSession:
        session = CodexAppServerSession(cwd=str(self.root), codex_bin=str(self.bin))
        self.sessions.append(session)
        session.ensure_started()
        return session

    def requests(self, method: str) -> list[int]:
        """The pid behind every *method* request so far."""
        rows = [json.loads(line) for line in self.log.read_text(encoding="utf-8").splitlines()]
        return [pid for pid, name in rows if name == method]


class _Attempts(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.rows: list[dict] = []

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        if text.startswith("context compression attempt telemetry: "):
            self.rows.append(json.loads(text.split(": ", 1)[1]))

    def outcomes(self) -> list[tuple]:
        return [(row["commit_status"], row["failure_class"]) for row in self.rows]


@pytest.fixture
def codex(tmp_path):
    stand_in = _Codex(tmp_path)
    yield stand_in
    for session in stand_in.sessions:
        session.close()


@pytest.fixture
def attempts():
    handler, logger = _Attempts(), logging.getLogger("agent.compaction")
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(level)


@pytest.fixture
def agent(tmp_path, monkeypatch):
    from run_agent import AIAgent

    with FakeLLMServer() as llm:
        monkeypatch.setenv("HERMES_HOME", str(write_hermes_home(tmp_path / "home", llm.base_url)))
        built = AIAgent(
            base_url=llm.base_url, api_key="sk-fake", provider="custom", model="fake-model", api_mode="codex_app_server",
            quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["todo"],
        )
        yield built
        built.close()


def _compact(agent) -> None:
    messages = [{"role": "user", "content": "hi"}]
    assert agent._compress_context(messages, "system", force=True)[0] is messages


def _swap(agent, replacement: CodexAppServerSession | None) -> None:
    agent._close_codex_session()
    agent._codex_session = replacement


def _assert_untouched(agent, replacement: CodexAppServerSession | None) -> None:
    assert agent._codex_session is replacement
    assert replacement is None or (replacement._client is not None and replacement._client.is_alive())
    assert agent.context_compressor.compression_count == 0
    assert agent.context_compressor.get_active_compression_failure_cooldown() is None


@pytest.mark.parametrize("replaced", [False, True], ids=["closed", "replaced"])
def test_a_session_closed_before_dispatch_is_not_restarted(codex, attempts, agent, replaced):
    agent._codex_session = codex.started_session()
    replacement = codex.started_session() if replaced else None
    before = codex.requests("thread/start")
    agent.status_callback = lambda _kind, text: _swap(agent, replacement) if text == COMPACTION_STATUS else None

    _compact(agent)

    assert codex.requests("thread/start") == before
    assert codex.requests("thread/compact/start") == []
    _assert_untouched(agent, replacement)
    assert attempts.outcomes() == [("aborted", "codex_session_changed")]


def test_a_retired_result_does_not_close_the_replacement(codex, attempts, agent):
    codex.hold.touch()  # the compact turn never completes, so only the teardown ends it
    agent._codex_session = codex.started_session()
    replacement = codex.started_session()

    def swap_in_flight() -> None:
        deadline = time.monotonic() + 20
        while not codex.requests("thread/compact/start") and time.monotonic() < deadline:
            time.sleep(0.01)
        _swap(agent, replacement)

    teardown = threading.Thread(target=swap_in_flight)
    teardown.start()
    _compact(agent)
    teardown.join()

    assert len(codex.requests("thread/compact/start")) == 1
    _assert_untouched(agent, replacement)
    assert attempts.outcomes() == [("aborted", "codex_session_changed")]


@pytest.mark.parametrize("retire", [False, True], ids=["completed", "retiring"])
def test_swap_during_final_heartbeat_drops_the_old_result(codex, attempts, agent, monkeypatch, retire):
    if retire:
        codex.exit_flag.touch()
    agent._codex_session = codex.started_session()
    replacement = codex.started_session()
    touch = agent._touch_activity

    def swap_on_final_touch(desc, **kwargs):
        touch(desc, **kwargs)
        if kwargs.get("force_persist"):
            _swap(agent, replacement)

    monkeypatch.setattr(agent, "_touch_activity", swap_on_final_touch)
    _compact(agent)

    assert len(codex.requests("thread/compact/start")) == 1
    _assert_untouched(agent, replacement)
    assert attempts.outcomes() == [("aborted", "codex_session_changed")]


def test_an_attached_session_still_compacts_once_on_its_own_process(codex, attempts, agent):
    agent._codex_session = session = codex.started_session()

    _compact(agent)

    assert codex.requests("thread/compact/start") == codex.requests("thread/start")
    assert agent._codex_session is session
    assert agent.context_compressor.compression_count == 1
    assert attempts.outcomes() == [("committed", None)]
