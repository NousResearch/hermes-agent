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
    # What follows a masked value stays, and so does a command around a quoted header.
    (("web_search", {"query": f"PASSWORD={OPAQUE}\nmake clean"}), "PASSWORD=*** make clean"),
    (("terminal", {"command": 'curl -H "Authorization: Bearer $API_TOKEN" x.test'}), 'curl -H "Authorization: Bearer'),
    (("mcp__vault__open", {"query": "open it", "argv": ["db", "--password", f"{OPAQUE}="]}), "open it"),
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


@pytest.mark.parametrize("space", ["\n", "\t", "\r\n"])
@pytest.mark.parametrize("setting", ["PASSWORD=V", 'PASSWORD="V"', "--password=V", "--password V", "--password 'V'"])
def test_masking_a_value_keeps_the_text_after_it(setting, space):
    command = f"tool {setting}{space}rm -rf build{space}echo ok"
    for whole in (True, False):
        safe = _chat_safe_args({"command": command.replace("V", OPAQUE), "cwd": "/x"}, whole=whole)
        assert OPAQUE not in safe["command"] and safe["cwd"] == "/x"
        assert safe["command"].startswith("tool ") and safe["command"].endswith(f"{space}rm -rf build{space}echo ok"), safe


@pytest.mark.parametrize("command, shown", [
    ('curl -H "Authorization: Bearer KEY" https://x.test', None),
    ('curl -H "Authorization: Bearer $API_TOKEN" https://x.test', 'curl -H "Authorization: Bearer $API_TOKEN" https://x.test'),
    ("""make PASSWORD='OPAQUE' all && echo "ok" """, """make PASSWORD='***' all && echo "ok" """),
    ("mysql --password", "mysql --password"),
])
def test_a_quoted_command_keeps_its_words_and_quotes(command, shown):
    safe = _chat_safe_args({"command": command.replace("KEY", KEY).replace("OPAQUE", OPAQUE), "cwd": "/x"})
    assert safe["cwd"] == "/x" and KEY[:16] not in safe["command"] and OPAQUE not in safe["command"]
    assert safe["command"] == shown if shown else safe["command"].endswith('" https://x.test'), safe


@pytest.mark.parametrize("value", [OPAQUE, f"{OPAQUE}=", f'{OPAQUE}"x', f"{OPAQUE}\n", f"a\\{OPAQUE}", "admin:secret", 'blue"moon'])
def test_the_value_of_a_credential_flag_in_a_list_is_masked_alone(value):
    safe = _chat_safe_args({"argv": ["tool", "--password", value, "-v"], "login": ("docker", "login", "-p", value),
                            "script": ["bash", "-c", f"tool {KEY} now"]})
    script = safe.pop("script")
    assert safe == {"argv": ["tool", "--password", "***", "-v"], "login": ("docker", "login", "-p", "***")}
    assert script[:2] == ["bash", "-c"] and script[2].startswith("tool sk-") and script[2].endswith(" now")
    assert KEY[:16] not in script[2]


def test_values_that_are_no_credential_stay():
    args = {"build": ["docker", "build", "--secret", "id=npmrc,src=/w/.npmrc"], "row": ["--token", "API key used for login"],
            "pattern": "-----BEGIN RSA " + "PRIVATE KEY-----", "path": "/home/user/project",
            "grep": ["grep", "-r", "-----BEGIN RSA " + "PRIVATE KEY-----", "/home/user/project"],
            "edits": [{"op": "find", "text": "-----BEGIN RSA " + "PRIVATE KEY-----"}, {"op": "find", "text": "done"}],
            "ports": ["docker", "run", "-p", "8080:80"], "env": ["--token", "$API_TOKEN", "-v"]}
    assert _chat_safe_args(args) == args


@pytest.mark.parametrize("lines", [
    ["-----BEGIN RSA " + "PRIVATE KEY-----", *["MIIEpAIBAAKCAQEA7Yx" + c * 44 for c in "abc"], "MIIEshort=", "-----END RSA " + "PRIVATE KEY-----"],
    ["-----BEGIN PGP " + "PRIVATE KEY BLOCK-----", "", "MIIElQdGBGVx", "-----END PGP " + "PRIVATE KEY BLOCK-----"],
    ["-----BEGIN PGP " + "PRIVATE KEY BLOCK-----\n\nMIIElQdGBGVx", "MIIEabc=\n-----END PGP " + "PRIVATE KEY BLOCK-----"],
    ["-----BEGIN RSA " + "PRIVATE KEY-----", "MIIEpAIBAAKCAQEA7Yx" + "a" * 44],  # only the start of a key file
])
@pytest.mark.parametrize("whole", [True, False])
def test_a_private_key_given_line_by_line_is_masked(lines, whole):
    for end in ("", "\n"):
        rows = [{"line": i, "text": line + end} for i, line in enumerate(lines)]
        safe = _chat_safe_args({"path": "a.txt", "lines": [line + end for line in lines] + ["make"], "rows": rows, "note": "ok"}, whole=whole)
        assert "MIIE" not in str(safe), safe
        assert (safe["path"], safe["lines"][-1], safe["note"], len(safe["rows"])) == ("a.txt", "make", "ok", len(rows))


@pytest.mark.parametrize("password", [OPAQUE, f"{OPAQUE} PASSWORD={OPAQUE}", f'"{OPAQUE}"', f"{OPAQUE}\n"])
def test_a_credential_name_masks_its_whole_value(password):
    args = {"password": password, "cookie": "sid=abc", "api_keys": [918273645546372819],
            "token": "$API_TOKEN", "token_count": 12}
    assert _chat_safe_args(args) == {"password": "***", "cookie": "***", "api_keys": ["***"],
                                     "token": "$API_TOKEN", "token_count": 12}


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


def test_a_failed_subagent_notice_masks_its_goal_and_error(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    notices = []
    ctx = SimpleNamespace(_run_still_current=lambda: True, source=SimpleNamespace(platform=None), user_config={})
    runner = SimpleNamespace(_ctx=ctx, _schedule=lambda *a: None, _runner=SimpleNamespace(
        _deliver_platform_notice=lambda source, line: notices.append(line)))
    TurnRunner._progress_subagent_notice(runner, None, {
        "status": "failed", "goal": f"{'x ' * 20}{KEY}", "summary": f"login with {KEY} was refused"})
    [line] = notices
    assert "login with" in line and "was refused" in line and KEY[:8] not in line, line


def test_verbose_args_text_wraps_in_code_block_and_skips_it_for_embedded_fences():
    """verbose_tool_args_text wraps in a code block when supported; args holding ``` anywhere
    stay plain JSON, since Slack/Discord would end the block there and render the rest as markup."""
    out = verbose_tool_args_text({"code": "a\nb"}, 40, code_block=True)
    assert out == '```\n{"code": "a\nb"}\n```', out
    nested = verbose_tool_args_text({"code": "see ```**k**``` x"}, 40, code_block=True)
    assert nested == '{"code": "see ```**k**``` x"}', nested
