"""The Desktop/TUI turn bounds ``@file:`` inlining by the live agent's room before compaction.

A file under half the context window used to be inlined in full even when it pushed the
conversation past its compaction threshold, so the turn carrying it compacted at once.
"""

from __future__ import annotations

import threading
import types

from tui_gateway import server


class _InlineThread:
    def __init__(self, target=None, daemon=None, args=(), kwargs=None, name=None):
        self._target = target
        self._args = args
        self._kwargs = kwargs or {}

    def start(self):
        if self._target is not None:
            self._target(*self._args, **self._kwargs)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        return None


class _Agent:
    model = "test/model"
    base_url = ""
    api_key = ""
    compression_enabled = True

    def __init__(self, used: int):
        self.context_compressor = types.SimpleNamespace(threshold_tokens=100_000, last_prompt_tokens=used)
        self.prompts: list[str] = []

    def run_conversation(self, prompt, conversation_history=None, stream_callback=None, **_kwargs):
        self.prompts.append(prompt)
        return {"final_response": "ok", "messages": [{"role": "assistant", "content": "ok"}]}


def _submit(monkeypatch, tmp_path, agent: _Agent, text: str) -> str:
    import agent.model_metadata as model_meta_mod

    server._sessions["sid"] = {
        "agent": agent, "session_key": "session-key", "history": [], "history_lock": threading.Lock(),
        "history_version": 0, "running": False, "attached_images": [], "image_counter": 0, "cols": 80,
        "slash_worker": None, "show_reasoning": False, "tool_progress_mode": "all", "cwd": str(tmp_path),
    }
    monkeypatch.setattr(server.threading, "Thread", _InlineThread)
    monkeypatch.setattr(server, "_emit", lambda *args, **kwargs: None)
    monkeypatch.setattr(server, "make_stream_renderer", lambda cols: None)
    monkeypatch.setattr(server, "render_message", lambda raw, cols: None)
    monkeypatch.setattr(model_meta_mod, "get_model_context_length", lambda *args, **kwargs: 128_000)
    try:
        server.handle_request({"id": "1", "method": "prompt.submit", "params": {"session_id": "sid", "text": text}})
    finally:
        server._sessions.pop("sid", None)
    return agent.prompts[-1]


def test_file_that_would_cross_the_compaction_threshold_stays_on_disk(monkeypatch, tmp_path):
    payload = tmp_path / "device.log"
    payload.write_text("FULL-CONTENT-MARKER\n" + "x" * 160_000, encoding="utf-8")  # ~40K tokens

    prompt = _submit(monkeypatch, tmp_path, _Agent(used=80_000), f"read @file:{payload}")

    assert "too large to inline safely" in prompt
    assert "FULL-CONTENT-MARKER" not in prompt


def test_same_file_inlines_while_the_conversation_has_room(monkeypatch, tmp_path):
    payload = tmp_path / "device.log"
    payload.write_text("FULL-CONTENT-MARKER\n" + "x" * 160_000, encoding="utf-8")

    prompt = _submit(monkeypatch, tmp_path, _Agent(used=10_000), f"read @file:{payload}")

    assert "FULL-CONTENT-MARKER" in prompt
