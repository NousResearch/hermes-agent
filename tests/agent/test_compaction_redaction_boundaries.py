"""Strict redaction at every compaction text boundary (issue #43666 item 2).

Compaction summaries persist across sessions and re-enter every subsequent
summarizer prompt, so ``_redact_compaction_text()`` applies strict mode
(``force=True, redact_url_credentials=True``) at each boundary:

- serializer input (``_serialize_for_summary``: message content + tool args)
- quoted user messages (``_build_verbatim_user_section``)
- anchor index (``_build_anchor_index``)
- deterministic fallback summary (``_build_static_fallback_summary``)
- summarizer LLM output (``_generate_summary`` return / ``_previous_summary``)
- focus text (manual ``/compress <focus>`` and ``_derive_auto_focus_topic``)
- previous-summary re-entry into the iterative-update prompt

Every test disables the global redaction flag (simulating
``security.redact_secrets: false``) to prove ``force=True`` still redacts at
the persistence boundary, and uses an OAuth-callback-style URL to prove
``redact_url_credentials=True`` strips opaque URL tokens that default-mode
redaction deliberately passes through.
"""

from unittest.mock import MagicMock, patch

import pytest

from agent.compaction.context_compressor import (
    ContextCompressor,
    SUMMARY_PREFIX,
    _build_anchor_index,
    _build_verbatim_user_section,
    _redact_compaction_text,
)

SECRET = "sk-proj-" + ("a" * 40)
OAUTH_URL = (
    "https://localhost/callback?code=opaque-code-123"
    "&access_token=opaque-token-456&state=keep"
)

ARRAY_OAUTH_URLS = (
    ("https://localhost/callback?access_token[]=array-token-123", "array-token-123"),
    (
        "https://localhost/callback?access_token%5B%5D=encoded-array-token-456",
        "encoded-array-token-456",
    ),
)


@pytest.fixture(autouse=True)
def _redaction_globally_disabled(monkeypatch):
    """Simulate security.redact_secrets: false — force=True must still win."""
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)


def _compressor() -> ContextCompressor:
    with patch(
        "agent.compaction.context_compressor.get_model_context_length",
        return_value=100000,
    ):
        return ContextCompressor(model="test/model", quiet_mode=True)


def _response(content: str):
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = content
    return mock_response


def _assert_clean(text: str):
    assert SECRET not in text
    assert "sk-proj-" not in text
    assert "code=opaque-code-123" not in text
    assert "access_token=opaque-token-456" not in text
    assert "code=***" in text
    assert "access_token=***" in text
    assert "state=keep" in text


def test_helper_is_strict_even_when_redaction_disabled():
    result = _redact_compaction_text(f"key {SECRET} url {OAUTH_URL}")
    _assert_clean(result)
    # None-safety: helper is used on optional fields.
    assert _redact_compaction_text(None) == ""


@pytest.mark.parametrize(("url", "secret"), ARRAY_OAUTH_URLS)
def test_helper_redacts_array_style_url_credentials(url, secret):
    result = _redact_compaction_text(url)

    assert secret not in result
    assert "access_token" in result
    assert "=***" in result


def test_serializer_input_redacts_content_and_tool_args():
    c = _compressor()
    messages = [
        {"role": "user", "content": f"token {SECRET} url {OAUTH_URL}"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-1",
                    "function": {
                        "name": "terminal",
                        "arguments": (
                            f'{{"command": "curl {OAUTH_URL}",'
                            f' "note": "{SECRET}"}}'
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-1", "content": f"got {SECRET}"},
    ]

    serialized = c._serialize_for_summary(messages)

    _assert_clean(serialized)


def test_fallback_summary_redacts_secrets():
    c = _compressor()
    turns = [
        {"role": "user", "content": f"deploy with {SECRET} via {OAUTH_URL}"},
        {"role": "assistant", "content": f"ran curl {OAUTH_URL}"},
    ]

    summary = c._build_static_fallback_summary(turns, reason="test outage")

    _assert_clean(summary)


def test_summary_output_redacts_llm_echoed_secrets():
    c = _compressor()
    leaked = f"Summary leaked OPENAI_API_KEY {SECRET} and {OAUTH_URL}"

    with patch(
        "agent.compaction.context_compressor.call_llm", return_value=_response(leaked)
    ):
        summary = c._generate_summary([{"role": "user", "content": "hi"}])

    assert summary is not None
    _assert_clean(summary)
    # The stored iterative-update seed must be clean too.
    _assert_clean(c._previous_summary)


def test_manual_focus_topic_redacted_before_summary_prompt():
    c = _compressor()
    turns = [
        {"role": "user", "content": "Summarize safely"},
        {"role": "assistant", "content": "OK"},
    ]

    with patch(
        "agent.compaction.context_compressor.call_llm",
        return_value=_response("## Goal\nSafe summary."),
    ) as mock_call:
        result = c._generate_summary(
            turns, focus_topic=f"manual focus {SECRET} {OAUTH_URL}"
        )

    assert result is not None
    prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
    _assert_clean(prompt)


def test_auto_focus_topic_redacted():
    c = _compressor()

    focus = c._derive_auto_focus_topic(
        [
            {"role": "assistant", "content": "older assistant turn"},
            {"role": "user", "content": f"focus has {SECRET} and {OAUTH_URL}"},
        ]
    )

    assert focus is not None
    _assert_clean(focus)


def test_previous_summary_redacted_before_iterative_prompt_reentry():
    """Legacy persisted summaries may predate compaction redaction."""
    c = _compressor()
    c._previous_summary = f"Old summary leaked {SECRET} and {OAUTH_URL}"

    with patch(
        "agent.compaction.context_compressor.call_llm",
        return_value=_response("updated summary"),
    ) as mock_call:
        result = c._generate_summary(
            [
                {"role": "user", "content": "new turn"},
                {"role": "assistant", "content": "new work"},
            ]
        )

    assert result is not None
    prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
    assert "PREVIOUS SUMMARY:" in prompt
    _assert_clean(prompt)
    # After generation, _previous_summary holds the new (clean) LLM output —
    # the leaked secret must not have survived anywhere in it.
    assert SECRET not in c._previous_summary
    assert "access_token=opaque-token-456" not in c._previous_summary


def test_resumed_handoff_summary_redacted_before_iterative_prompt():
    """Persisted handoff messages may contain pre-fix secrets after resume."""
    with patch(
        "agent.compaction.context_compressor.get_model_context_length",
        return_value=100000,
    ):
        c = ContextCompressor(
            model="test/model",
            threshold_percent=0.85,
            protect_first_n=1,
            protect_last_n=1,
            quiet_mode=True,
        )
    old_summary = f"RESUMED-SUMMARY leaked {SECRET} and {OAUTH_URL}"
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": f"{SUMMARY_PREFIX}\n{old_summary}"},
        {"role": "assistant", "content": "handoff acknowledged after resume"},
        {"role": "user", "content": "new user turn after resume"},
        {"role": "assistant", "content": "new assistant work after resume"},
        {"role": "user", "content": "more new work after resume"},
        {"role": "assistant", "content": "latest tail response"},
        {"role": "user", "content": "final active request stays in tail"},
    ]

    with patch(
        "agent.compaction.context_compressor.call_llm",
        return_value=_response("updated summary"),
    ) as mock_call:
        c.compress(messages)

    prompt = "\n".join(m["content"] for m in mock_call.call_args.kwargs["messages"])
    assert "PREVIOUS SUMMARY:" in prompt
    _assert_clean(prompt)


_KEY_LINES = [f"{i:02d}" + "Qk9HVVMx" * 7 + "Zm9v" for i in range(90)]  # made up: 90 lines of base64
_PRIVATE = "PRIVATE " + "KEY"  # in two parts, so that no secret scanner takes this file for a key
_PUTTY_HEAD = "PuTTY-User-Key-File-3: ssh-rsa\nEncryption: none\nComment: k\nPublic-Lines: 1\nAAAA\n"


@pytest.mark.parametrize("before", ["", "Some context first. " * 150], ids=["key first", "key behind text"])
@pytest.mark.parametrize("head, lines, tail", [
    (f"-----BEGIN OPENSSH {_PRIVATE}-----\n", 50, f"-----END OPENSSH {_PRIVATE}-----"),
    (f"-----BEGIN PGP {_PRIVATE} BLOCK-----\n\n", 90, f"-----END PGP {_PRIVATE} BLOCK-----"),
    (_PUTTY_HEAD + "Private-Lines: 30\n", 30, "Private-MAC: " + "0f" * 32),
], ids=["OpenSSH", "PGP", "PuTTY"])
def test_a_private_key_in_a_quoted_user_message_is_redacted(head, lines, tail, before):
    """The section cuts a message to 4,000 chars and puts "> " in front of each line: the key has to go first."""
    key = head + "\n".join(_KEY_LINES[:lines]) + "\n" + tail
    section = _redact_compaction_text(
        _build_verbatim_user_section([{"role": "user", "content": f"{before}Use this key:\n{key}\nThen deploy."}])
    )
    assert not [line for line in _KEY_LINES if line in section]
    assert "Use this key:" in section and "Then deploy." in section


def test_a_long_pasted_key_leaves_no_line_in_the_built_summary():
    """The same through the summary the compressor builds when no summarizer model answers."""
    key = f"-----BEGIN PGP {_PRIVATE} BLOCK-----\n\n" + "\n".join(_KEY_LINES) + f"\n-----END PGP {_PRIVATE} BLOCK-----"
    turns = [{"role": "user", "content": f"Use this key:\n{key}\nThen deploy."}, {"role": "assistant", "content": "ok"}]
    summary = _compressor()._build_static_fallback_summary(turns, reason="test outage")
    assert "## User Messages" in summary and "> Then deploy." in summary
    assert not [line for line in _KEY_LINES if line in summary]


_FOOTER = "Resolve any relative paths against that directory, then run them with the terminal tool using the absolute path."
_AUTO_LOADED = (
    '[IMPORTANT: The "deploy" skill is auto-loaded. Follow its instructions for this session.]\n\n'
    f"BODY-LINE api_key={SECRET}\n\n{_FOOTER}"
)
_SKILL_TURNS = {
    "skill": (
        '[IMPORTANT: The user has invoked the "deploy" skill, indicating they want you to follow its instructions. '
        "The full skill content is loaded below.]\n\nBODY-LINE\n\n"
        "The user has provided the following instruction alongside the skill invocation: {typed}"
    ),
    "bundle": (
        '[IMPORTANT: The user has invoked the "/deploy /check" skill bundle, loading 2 skills.]\n\n'
        "Skills loaded: deploy, check\nUser instruction: {typed}\n\n[Loaded as part of the bundle]\nBODY-LINE"
    ),
    "auto-load": _AUTO_LOADED + "\n\n{typed}",
}


@pytest.mark.parametrize("scaffold", list(_SKILL_TURNS))
@pytest.mark.parametrize("count", [6, 30])
@pytest.mark.parametrize("head", [
    _PUTTY_HEAD + "Private-Lines: 30\n", f"-----BEGIN OPENSSH {_PRIVATE}-----\n",
], ids=["PuTTY", "no END line"])
def test_a_private_key_typed_with_a_skill_reaches_no_part_of_the_summary(head, count, scaffold):
    """A skill turn is reduced to what the user typed; that text keeps its line breaks until the key is redacted."""
    from session_rules.turns import register_auto_load_scaffold

    register_auto_load_scaffold(_AUTO_LOADED)  # as the gateway does: the skill text has to be found unredacted
    typed = "Use this key:\n" + head + "\n".join(_KEY_LINES[:count]) + "\n\nThen deploy."
    turns = [{"role": "user", "content": _SKILL_TURNS[scaffold].replace("{typed}", typed)}, {"role": "assistant", "content": "ok"}]
    c = _compressor()
    outputs = {
        "quote": _build_verbatim_user_section(turns),
        "fallback": c._build_static_fallback_summary(turns, reason="test outage"),
        "focus": c._derive_auto_focus_topic(turns),
        "task": c._latest_user_task_snapshot(turns),
        "language": c._user_language_reference(turns),
    }
    for name, text in outputs.items():
        assert "Use this key:" in text, name
        assert not [line for line in _KEY_LINES if line[:24] in text], name
        assert "BODY-LINE" not in text, name
    assert "> Then deploy." in outputs["quote"] and "Then deploy." in outputs["task"]


def test_a_long_request_typed_with_a_skill_is_the_task_not_the_skill_body():
    """Line breaks count towards the task cap; past it the snapshot still shows the request."""
    typed = "Check these hosts:\n" + "\n\n\n\n".join(f"host-{i}" for i in range(400))
    snapshot = _compressor()._latest_user_task_snapshot([{"role": "user", "content": _SKILL_TURNS["skill"].replace("{typed}", typed)}])
    assert "Check these hosts:" in snapshot and "BODY-LINE" not in snapshot


@pytest.mark.parametrize("role", ["user", "assistant", "tool"])
def test_the_anchor_index_holds_no_part_of_a_long_password(role):
    """The index cuts URLs and error lines; the message has to be redacted before that."""
    password = "sEcReT123456" * 10
    index = _build_anchor_index([{"role": role, "content": (
        f"clone https://user:{password}@host.example/x for #12345\n"
        f"ConnectionError: {'could not fetch ' * 4}https://user:{password}@host.example/x"
    )}])
    assert "#12345" in index and "@host.example/x" in index and "ConnectionError" in index
    assert "sEcReT" not in index
