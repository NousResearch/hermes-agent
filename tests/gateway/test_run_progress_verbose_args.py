"""Verbose tool-progress args on markdown platforms: a code block unless args embed fences."""

from queue import SimpleQueue
from types import SimpleNamespace

import pytest

from agent.display import build_tool_preview, verbose_tool_args_text
from gateway.run_turn_progress import _chat_safe_args
from gateway.run_turn_runner import TurnRunner
from tests.gateway.test_run_progress_topics import ProgressCaptureAdapter, _run_with_agent
from tests.waiting import wait_until

CODE = "x = a_b\nprint(**kw)"


class _CodeBlockAdapter(ProgressCaptureAdapter):
    supports_code_blocks = True
    current = None


class _ArgsAgent:
    """Emits one non-terminal tool call whose args look like markdown and span lines."""

    adapter = None

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        self.tool_progress_callback("tool.started", "execute_code", None, {"code": CODE})
        wait_until(lambda: _ArgsAgent.adapter.sent, what="the progress bubble was sent")
        return {"final_response": "done", "messages": [], "api_calls": 1}


async def _progress_text(monkeypatch, tmp_path, adapter_cls) -> str:
    class Capture(adapter_cls):
        def __init__(self, **kw):
            super().__init__(**kw)
            _ArgsAgent.adapter = self

    adapter, _ = await _run_with_agent(monkeypatch, tmp_path, _ArgsAgent, session_id=f"sess-{adapter_cls.__name__}",
                                       config_data={"display": {"tool_progress": "verbose"}}, adapter_cls=Capture)
    return " ".join(c["content"] for c in adapter.sent + adapter.edits)


@pytest.mark.asyncio
async def test_verbose_args_render_in_a_code_block_on_markdown_platforms(monkeypatch, tmp_path):
    """Markdown platforms get a code block with real line breaks (else a_b / **kw** render as
    markup and JSON newlines show as a literal \\n); plain platforms keep the JSON line."""
    md_text = await _progress_text(monkeypatch, tmp_path, _CodeBlockAdapter)
    plain_text = await _progress_text(monkeypatch, tmp_path, ProgressCaptureAdapter)
    assert '```\n{"code": "x = a_b\nprint(**kw)"}\n```' in md_text, md_text
    assert '{"code": "x = a_b\\nprint(**kw)"}' in plain_text and "```" not in plain_text, plain_text


KEY = "sk-" + "proj-" + "Ab3dE6fG9h" * 4
OPAQUE = "blue-lantern-7731"


class _SecretArgsAgent:
    """Emits one tool call (``call``) through both callbacks, and a line of scratch text with a key in it."""

    call = ("terminal", {"command": f"tool --login {KEY}"})

    def __init__(self, **kwargs):
        self.tool_progress_callback = kwargs.get("tool_progress_callback")
        self.tools = []

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        name, args, *preview = self.call
        sent = _CodeBlockAdapter.current.sent
        self.tool_progress_callback("tool.started", name, *(preview or [build_tool_preview(name, args)]), args)
        if callable(start := getattr(self, "tool_start_callback", None)):
            start("call-1", name, args)
        self.tool_progress_callback("_thinking", f"trying {KEY} next")
        wait_until(lambda: sent, what="the progress bubble was sent")
        return {"final_response": "done", "messages": [], "api_calls": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["all", "verbose"])
@pytest.mark.parametrize("call, visible", [
    (("terminal", {"command": f"tool --login {KEY}"}), "tool --login"),
    (("web_search", {"query": f"what is {KEY}"}), "what is"),
    (("mcp__vault__open", {"query": "open it", "password": OPAQUE}), "open it"),
    (("custom_tool", {}, f"using {KEY}"), "using"),  # a runtime that sends only its own preview
    # In JSON a line break or tab puts a letter in front of what follows it.
    (("web_search", {"query": f"what is\n{KEY}"}), "what is"),
    (("web_search", {"query": f"what is\t{KEY}"}), "what is"),
    (("web_search", {"query": f"x\ndb --password={OPAQUE} -v"}), "db --password=***"),
    (("web_search", {"query": f"what is Bearer {OPAQUE}-{OPAQUE}"}), "what is Bearer [redacted]"),
    (("terminal", {"command": f"export PASSWORD={OPAQUE}-{OPAQUE}"}), "export PASSWORD=***"),  # the rest stays readable
    (("terminal", {"command": f"tool --token {OPAQUE}"}), "tool --token ***"),
])
async def test_progress_masks_secrets_in_tool_arguments(monkeypatch, tmp_path, mode, call, visible):
    """Chat progress shows what the tool does, never a credential among its arguments, also with
    ``security.redact_secrets`` off (a chat is a remote reader)."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)

    class Capture(_CodeBlockAdapter):
        def __init__(self, **kw):
            super().__init__(**kw)
            _CodeBlockAdapter.current = self
            self.phrases = []

        supports_status_text = True

        def set_status_text(self, chat_id, text):
            self.phrases.append(text or "")

    agent = type("Agent", (_SecretArgsAgent,), {"call": call})
    adapter, _ = await _run_with_agent(
        monkeypatch, tmp_path, agent, session_id=f"sess-{mode}-{call[0]}", adapter_cls=Capture,
        config_data={"display": {"tool_progress": mode, "live_status": "full", "thinking_progress": True}})
    bubbles = " ".join(c["content"] for c in adapter.sent + adapter.edits)
    assert visible in " ".join(bubbles.split()), bubbles
    assert any(adapter.phrases)
    for text in (bubbles, " ".join(adapter.phrases)):
        assert KEY[:16] not in text and OPAQUE not in text, text


def test_label_arguments_keep_a_long_link_and_clip_a_written_file():
    url = "https://example.test/" + "path/" * 1000 + "end.html"
    safe = _chat_safe_args({"url": url, "files": [{"content": "words " * 100_000}]})
    assert safe["url"] == url and len(safe["files"][0]["content"]) < 20_000
    assert len(_chat_safe_args({"content": "words " * 3000}, whole=True)["content"]) == 18_000
    odd = {"a": "end\u2003", "b": "two words\u2003", "c": " x = 1\n", "d": "", "e": None, "f": ("x y", 1.5, True), 7: "n"}
    assert _chat_safe_args(odd, whole=True) == _chat_safe_args(odd) == odd  # ordinary text stays as it is


def test_secrets_in_argument_names_are_masked_and_every_entry_stays():
    names = [f"a\n{KEY}", f"Bearer {OPAQUE}-{OPAQUE}", f"Bearer {OPAQUE}-{OPAQUE}2", "plain"]
    safe = _chat_safe_args({"map": {name: i for i, name in enumerate(names)}, "rows": (f"x\n{KEY}", ["keep it"])})
    assert list(safe["map"].values()) == [0, 1, 2, 3] and safe["map"]["plain"] == 3
    assert safe["rows"][1] == ["keep it"]
    assert KEY[:16] not in str(safe) and OPAQUE not in str(safe), safe


PEM_BODY = ("MIIEpAIBAAKCAQEA7Yx" + "b" * 44 + "\n") * 200


@pytest.mark.parametrize("text, secret", [
    ("echo" + " " * 9986 + KEY, "sk-"),
    ("https://example.test/" + "p/" * 4985 + KEY, KEY[:10]),
    ("note\n-----BEGIN RSA PRIVATE KEY-----\n" + PEM_BODY + "-----END RSA PRIVATE KEY-----\n", "MIIE"),
    ("note\n-----BEGIN PGP PRIVATE KEY BLOCK-----\n\n" + PEM_BODY + "-----END PGP PRIVATE KEY BLOCK-----\n", "MIIE"),
    ("note\n-----BEGIN RSA PRIVATE KEY-----\n" + PEM_BODY[:195], "MIIE"),  # only the start of a key file
])
def test_a_label_argument_is_never_cut_through_a_secret(text, secret):
    safe = _chat_safe_args({"content": text})["content"]
    assert safe[:4] == text[:4] and len(safe) <= 10_000
    assert secret not in safe, safe[-80:]


@pytest.mark.parametrize("keep", [True, False])
def test_progress_follows_the_phone_number_setting(monkeypatch, keep):
    for module in ("gateway.run_turn_progress", "agent.redact_phone_policy"):
        monkeypatch.setattr(f"{module}.chat_keeps_phone_numbers", lambda: keep, raising=False)
    phone = "+1415555" + "2671"
    for whole in (True, False):
        safe = _chat_safe_args({"message": f"call {phone}", "to": [phone], "password": OPAQUE}, whole=whole)
        assert (phone in safe["message"], safe["to"] == [phone]) == (keep, keep), safe
        assert safe["password"] == "***"


def test_native_task_card_masks_secrets_before_the_preview_is_cut():
    queue = SimpleQueue()
    runner = SimpleNamespace(_native_card_gate=lambda: True, _ctx=SimpleNamespace(progress_queue=queue))
    TurnRunner.native_tool_start_callback(runner, "call-1", "web_search", {"query": f"{'x' * 40} {KEY}"})
    preview = queue.get_nowait()["preview"]
    assert preview.startswith("xxxx") and KEY[:16] not in preview, preview


def test_verbose_args_text_wraps_in_code_block_and_skips_it_for_embedded_fences():
    """verbose_tool_args_text wraps in a code block when supported; args holding ``` anywhere
    stay plain JSON, since Slack/Discord would end the block there and render the rest as markup."""
    out = verbose_tool_args_text({"code": "a\nb"}, 40, code_block=True)
    assert out == '```\n{"code": "a\nb"}\n```', out
    nested = verbose_tool_args_text({"code": "see ```**k**``` x"}, 40, code_block=True)
    assert nested == '{"code": "see ```**k**``` x"}', nested
