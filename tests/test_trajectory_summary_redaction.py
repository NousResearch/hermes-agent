"""The trajectory summariser must not ship raw secrets to a third party."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from trajectory_compressor import CompressionConfig, TrajectoryCompressor, TrajectoryMetrics

SECRET = "sk-" + "V" * 40
TURNS = f"$ cat .env\nANTHROPIC_API_KEY={SECRET}\nrequest succeeded\n"


def _compressor():
    compressor = TrajectoryCompressor.__new__(TrajectoryCompressor)
    compressor.config = CompressionConfig(
        summarization_model="test-model",
        temperature=0.3,
        summary_target_tokens=100,
        max_retries=1,
    )
    compressor.logger = MagicMock()
    compressor._use_call_llm = False
    compressor.client = MagicMock()
    compressor.client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="[CONTEXT SUMMARY]: ok"))]
    )
    return compressor


def _summary_input(compressor, value: str) -> str:
    """What compress_trajectory hands to the summary call for one stored turn."""
    return compressor._extract_turn_content_for_summary([{"from": "tool", "value": value}], 0, 1)


def _sent_prompt(compressor) -> str:
    kwargs = compressor.client.chat.completions.create.call_args.kwargs
    return kwargs["messages"][0]["content"]


def test_sync_summary_does_not_send_the_secret():
    compressor = _compressor()
    compressor._generate_summary(_summary_input(compressor, TURNS), TrajectoryMetrics())
    assert SECRET not in _sent_prompt(compressor)


def test_async_summary_does_not_send_the_secret():
    compressor = _compressor()
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="[CONTEXT SUMMARY]: ok"))]
        )
    )
    client = MagicMock()
    client.chat.completions.create = create
    compressor._get_async_client = MagicMock(return_value=client)
    asyncio.run(compressor._generate_summary_async(_summary_input(compressor, TURNS), TrajectoryMetrics()))
    assert SECRET not in create.call_args.kwargs["messages"][0]["content"]


def test_the_surrounding_turn_text_still_reaches_the_model():
    compressor = _compressor()
    compressor._generate_summary(_summary_input(compressor, TURNS), TrajectoryMetrics())
    prompt = _sent_prompt(compressor)
    assert "request succeeded" in prompt
    assert "ANTHROPIC_API_KEY" in prompt


@pytest.mark.parametrize("secret", ["sk-" + "V" * 40, "ghp_" + "b" * 36, "xoxb-" + "c" * 24])
def test_common_credential_shapes_are_scrubbed(secret):
    compressor = _compressor()
    compressor._generate_summary(_summary_input(compressor, f"leaked: {secret}\n"), TrajectoryMetrics())
    assert secret not in _sent_prompt(compressor)


def test_summary_is_still_returned_normally():
    compressor = _compressor()
    result = compressor._generate_summary(_summary_input(compressor, TURNS), TrajectoryMetrics())
    assert result.startswith("[CONTEXT SUMMARY]:")


# --- the same guarantee through the public compression calls -----------------


def _over_budget_trajectory():
    """Protected head and tail around a middle whose tool output holds the key."""
    filler = "x" * 400
    return [
        {"from": "system", "value": "You are helpful."},
        {"from": "human", "value": "Check the deployment."},
        {"from": "gpt", "value": "Reading the environment file."},
        {"from": "tool", "value": "first result"},
        {"from": "gpt", "value": f"Next step. {filler}"},
        {"from": "tool", "value": f"ANTHROPIC_API_KEY={SECRET}\nrequest succeeded {filler}"},
        {"from": "gpt", "value": f"Another step. {filler}"},
        {"from": "tool", "value": f"more output {filler}"},
        {"from": "gpt", "value": "Done."},
        {"from": "human", "value": "Thanks."},
    ]


def _public_compressor(monkeypatch):
    # Display redaction switched off by the user must not switch this scrub off.
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    monkeypatch.setattr(TrajectoryCompressor, "_init_tokenizer", lambda self: None)
    monkeypatch.setattr(TrajectoryCompressor, "_init_summarizer", lambda self: None)
    compressor = TrajectoryCompressor(CompressionConfig(
        summarization_model="test-model", summary_target_tokens=20, target_max_tokens=100,
        protect_last_n_turns=2, max_retries=1))
    compressor.tokenizer = SimpleNamespace(encode=lambda text: [0] * (len(text) // 4))
    return compressor


def _reply():
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="[CONTEXT SUMMARY]: ok"))])


def test_compress_trajectory_sends_no_key_to_the_summary_client(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm = False
    compressor.client = MagicMock()
    compressor.client.chat.completions.create.return_value = _reply()

    compressed, metrics = compressor.compress_trajectory(_over_budget_trajectory())

    assert metrics.was_compressed
    prompt = _sent_prompt(compressor)
    assert SECRET not in prompt
    assert "request succeeded" in prompt
    assert any(turn["value"].startswith("[CONTEXT SUMMARY]:") for turn in compressed)


def test_compress_trajectory_sends_no_key_through_the_provider_router(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm, compressor._llm_provider = True, "test-provider"
    sent = {}

    def call_llm(**kwargs):
        sent.update(kwargs)
        return _reply()

    monkeypatch.setattr("agent.auxiliary_client.call_llm", call_llm)

    _compressed, metrics = compressor.compress_trajectory(_over_budget_trajectory())

    assert metrics.was_compressed
    assert SECRET not in sent["messages"][0]["content"]
    assert "request succeeded" in sent["messages"][0]["content"]


def test_compress_trajectory_async_sends_no_key_to_the_summary_client(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm = False
    create = AsyncMock(return_value=_reply())
    client = MagicMock()
    client.chat.completions.create = create
    compressor._get_async_client = MagicMock(return_value=client)

    _compressed, metrics = asyncio.run(compressor.compress_trajectory_async(_over_budget_trajectory()))

    assert metrics.was_compressed
    prompt = create.call_args.kwargs["messages"][0]["content"]
    assert SECRET not in prompt
    assert "request succeeded" in prompt


def test_compress_trajectory_async_sends_no_key_through_the_provider_router(monkeypatch):
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm, compressor._llm_provider = True, "test-provider"
    sent = {}

    async def async_call_llm(**kwargs):
        sent.update(kwargs)
        return _reply()

    monkeypatch.setattr("agent.auxiliary_client.async_call_llm", async_call_llm)

    _compressed, metrics = asyncio.run(compressor.compress_trajectory_async(_over_budget_trajectory()))

    assert metrics.was_compressed
    assert SECRET not in sent["messages"][0]["content"]
    assert "request succeeded" in sent["messages"][0]["content"]


# --- stored tool JSON, long turns, and key markers split over turns ----------

GHP = "ghp_" + "b" * 36
FILLER = "x" * 400
KEY_BODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7" * 2
PEM = ("-----BEGIN " + "RSA PRIVATE KEY-----", "-----END " + "RSA PRIVATE KEY-----")
PGP = ("-----BEGIN " + "PGP PRIVATE KEY BLOCK-----", "-----END " + "PGP PRIVATE KEY BLOCK-----")
ENV_VALUE = "Q7w" * 14


def _tool_json(tag: str, data: dict) -> str:
    """A tool turn as Hermes stores it: JSON inside a tag, so a line break is the two characters ``\\n``."""
    return f"<{tag}>\n{json.dumps(data, ensure_ascii=False)}\n</{tag}>"


def _trajectory_with_tool_turns(*values: str):
    turns = [
        {"from": "system", "value": "You are helpful."},
        {"from": "human", "value": "Check the deployment."},
        {"from": "gpt", "value": "Reading the environment file."},
        {"from": "tool", "value": "first result"},
    ]
    for value in values:
        turns += [{"from": "gpt", "value": f"Next step. {FILLER}"}, {"from": "tool", "value": value}]
    return turns + [
        {"from": "gpt", "value": f"Another step. {FILLER}"},
        {"from": "tool", "value": f"more output {FILLER}"},
        {"from": "gpt", "value": "Done."},
        {"from": "human", "value": "Thanks."},
    ]


def _prompt_for(monkeypatch, use_async: bool, *tool_turns: str) -> str:
    """The summary request compress_trajectory(_async) sends for a middle holding ``tool_turns``."""
    compressor = _public_compressor(monkeypatch)
    compressor._use_call_llm = False
    trajectory = _trajectory_with_tool_turns(*tool_turns)
    if use_async:
        create = AsyncMock(return_value=_reply())
        client = MagicMock()
        client.chat.completions.create = create
        compressor._get_async_client = MagicMock(return_value=client)
        _compressed, metrics = asyncio.run(compressor.compress_trajectory_async(trajectory))
        prompt = create.call_args.kwargs["messages"][0]["content"]
    else:
        compressor.client = MagicMock()
        compressor.client.chat.completions.create.return_value = _reply()
        _compressed, metrics = compressor.compress_trajectory(trajectory)
        prompt = _sent_prompt(compressor)
    assert metrics.turns_compressed_end_idx >= 4 + 2 * len(tool_turns)  # every given turn was summarised
    return prompt


_BOTH = pytest.mark.parametrize("use_async", [False, True], ids=["sync", "async"])


@_BOTH
@pytest.mark.parametrize(("turn", "key"), [
    (_tool_json("tool_response", {"name": "terminal", "content": {"output": f"ok\n{SECRET}\nrequest succeeded {FILLER}"}}), SECRET),
    (_tool_json("tool_response", {"name": "terminal", "content": {"output": f"ok\n{GHP}\nrequest succeeded {FILLER}"}}), GHP),
    (_tool_json("tool_response", {"name": "terminal", "content": {"output": f"ok\t{SECRET}\trequest succeeded {FILLER}"}}), SECRET),
    (_tool_json("tool_call", {"name": "terminal", "arguments": {"command": f"request succeeded\n{SECRET} {FILLER}"}}), SECRET),
], ids=["response-line-break", "response-line-break-ghp", "response-tab", "call-line-break"])
def test_a_key_after_a_line_break_in_stored_tool_json_is_masked(monkeypatch, use_async, turn, key):
    prompt = _prompt_for(monkeypatch, use_async, turn)
    assert key not in prompt
    assert "request succeeded" in prompt


@_BOTH
@pytest.mark.parametrize(("turn", "sent_before"), [
    # tool JSON over the 3000-character limit: the cut removes closing braces, so what is left no longer decodes
    (_tool_json("tool_response", {"name": "terminal", "content": {
        "first": {"nested": {"output": "y" * 3000}}, "second": {"output": "y" * 600 + f"\n{SECRET}\ndone"}}}), SECRET),
    # the last 500 characters start inside the key / inside the value of a NAME=value pair
    ("z" * 3000 + f" {SECRET} " + "t" * 469, SECRET[-25:]),
    ("z" * 3000 + f"\nMY_API_SECRET={ENV_VALUE}\n" + "t" * 479, ENV_VALUE[-18:]),
    # the first 1500 characters end inside a key block, so its end line is cut away
    ("h" * 1300 + f"\n{PGP[0]}\n\n" + f"{KEY_BODY}\n" * 4 + f"{PGP[1]}\n" + "w" * 3000, KEY_BODY),
], ids=["tool-json", "key-over-tail-cut", "assignment-over-tail-cut", "key-block-over-head-cut"])
def test_a_long_turn_is_scrubbed_before_it_is_cut(monkeypatch, use_async, turn, sent_before):
    assert len(turn) > 3000
    assert sent_before not in _prompt_for(monkeypatch, use_async, turn)


@_BOTH
@pytest.mark.parametrize("body", ["", f"{KEY_BODY}\n"], ids=["bare-markers", "with-key-lines"])
@pytest.mark.parametrize("markers", [PEM, PGP], ids=["pem", "pgp"])
def test_turns_between_a_key_start_line_and_a_later_end_line_are_kept(monkeypatch, use_async, markers, body):
    prompt = _prompt_for(
        monkeypatch, use_async,
        f"start of the key file:\n{markers[0]}\n{body}{FILLER}",
        f"unrelated middle turn {FILLER}",
        f"end of the key file:\n{body}{markers[1]}\n{FILLER}",
    )
    assert "unrelated middle turn" in prompt


@_BOTH
@pytest.mark.parametrize("refused", ["9" * 5000, "[" * 100_000 + "]" * 100_000], ids=["huge-number", "deep-nesting"])
def test_tool_json_the_decoder_refuses_is_still_summarised_and_scrubbed(monkeypatch, use_async, refused):
    turn = f'<tool_response>\n{{"note": "request succeeded, key {SECRET} MY_API_SECRET={ENV_VALUE} ", "content": {refused}}}\n</tool_response>'
    prompt = _prompt_for(monkeypatch, use_async, turn)
    assert SECRET not in prompt and ENV_VALUE not in prompt
    assert "request succeeded" in prompt


MIXED_KEY = "sk-" + "aB3x" * 10  # a letter-only body such as SECRET's can also be a word in a path
MIXED_GHP = "ghp_" + "aB3x" * 9


def _terminal(output: str) -> str:
    return _tool_json("tool_response", {"name": "terminal", "content": {"output": output}})


@_BOTH
@pytest.mark.parametrize(("turn", "key"), [
    (_terminal(f"the block ends with </tool_response>\n{MIXED_KEY}\nrequest succeeded"), MIXED_KEY),
    (_terminal(f"the block ends with </tool_response>\t{MIXED_GHP}\trequest succeeded"), MIXED_GHP),
    ("<think>Next is a <tool_call> block.</think>\n"
     + _tool_json("tool_call", {"name": "terminal", "arguments": {"command": f"request succeeded\n{MIXED_KEY}"}}), MIXED_KEY),
    (f'<tool_response>\n{{"output": "ok\\n{MIXED_KEY}\\nrequest succeeded", "n": {"9" * 5000}}}\n</tool_response>', MIXED_KEY),
    (_terminal(json.dumps({"log": f"ok\n{MIXED_KEY}\nrequest succeeded"})), MIXED_KEY),
    *((_terminal(json.dumps({"log": f"ok{c}{MIXED_KEY} request succeeded"})), MIXED_KEY) for c in "\r\b\f"),
], ids=["literal-closing-tag", "literal-closing-tag-tab", "literal-opening-tag", "refused-number", "json-in-a-string",
        "carriage-return", "backspace", "form-feed"])
def test_a_key_after_an_escape_that_was_not_decoded_is_masked(monkeypatch, use_async, turn, key):
    prompt = _prompt_for(monkeypatch, use_async, turn + FILLER)
    assert key not in prompt
    assert any(f"\\{c}{key[:4]}" in prompt for c in "nrtbf")  # the escape in front of the masked key stays
    assert "request succeeded" in prompt


@_BOTH
def test_keys_used_as_object_names_are_masked_and_every_entry_is_kept(monkeypatch, use_async):
    other = SECRET[:8] + "Z" * (len(SECRET) - 12) + SECRET[-4:]  # masks to the same text as SECRET
    turn = _tool_json("tool_response", {"content": {SECRET: {"used_by": "first owner"}, other: {"used_by": "second owner"}}})
    prompt = _prompt_for(monkeypatch, use_async, turn + FILLER)
    assert SECRET not in prompt and other not in prompt
    assert "first owner" in prompt and "second owner" in prompt


@_BOTH
@pytest.mark.parametrize("markers", [PEM, PGP], ids=["pem", "pgp"])
def test_a_tool_result_between_key_markers_of_its_neighbours_is_kept(monkeypatch, use_async, markers):
    turn = "\n".join(map(_terminal, (f"head: {markers[0]}", f"unrelated middle result, key {SECRET}", f"tail: {markers[1]}")))
    prompt = _prompt_for(monkeypatch, use_async, turn + FILLER)
    assert "unrelated middle result" in prompt
    assert SECRET not in prompt


@_BOTH
@pytest.mark.parametrize("path", [
    r"C:\new\tools\readme.txt", r"C:\projects\tsk-build-scripts\README.md", r"C:\work\rsk-documentation\index.html",
    r"C:\projects\_sk-build-scripts\README.md", r"C:\work\backup-sk-build-scripts\README.md",
    r"C:\infra\tfc-infrastructure\main.tf"])
def test_a_windows_path_is_sent_unchanged(monkeypatch, use_async, path):
    assert path in _prompt_for(monkeypatch, use_async, f"{path} {FILLER}")


# Keys whose format allows a body without one long mixed run of letters and digits.
SLACK_COOKIE = "xoxd-" + "Ab3dE5gH%2B" * 5 + "x9%3D"
SHORT_HEAD_COOKIE = "xoxd-" + "Ab3d%2F" * 8 + "x9%3D"  # fewer than 10 characters before the first ``%``


@_BOTH
@pytest.mark.parametrize(("name", "body"), [
    (SLACK_COOKIE, "%2BAb3dE5gH"), (SHORT_HEAD_COOKIE, "%2FAb3d"), (f"backup-{MIXED_KEY}", MIXED_KEY), (f"_{MIXED_GHP}", MIXED_GHP),
], ids=["url-encoded-cookie", "url-encoded-cookie-short-head", "key-glued-to-a-word", "key-after-an-underscore"])
def test_an_object_name_is_checked_for_every_key_the_redactor_knows(monkeypatch, use_async, name, body):
    prompt = _prompt_for(monkeypatch, use_async, _tool_json("tool_response", {"content": {name: {"used_by": "first owner"}}}) + FILLER)
    assert body not in prompt
    assert "first owner" in prompt


@_BOTH
@pytest.mark.parametrize("key", [
    "AKIA" + "QWERTYUIOPASDFGH", "AIza" + "Sy-Ab3_dE5" * 4, "xoxb-" + "123456789012-" * 2 + "aB3dE5gH7j", SLACK_COOKIE, SHORT_HEAD_COOKIE,
    "xapp-1-" + "A0B1C2D3E4-" + "123456789012-" + "ab12cd34ef", "glpat-" + "aB3_dE5gH-" * 2,
], ids=["aws", "google", "slack-bot", "slack-cookie", "slack-cookie-short-head", "slack-app", "gitlab"])
def test_a_vendor_key_after_an_escape_needs_no_random_looking_body(monkeypatch, use_async, key):
    turn = _terminal(json.dumps({"log": f"ok\n{key}\nrequest succeeded"}))
    prompt = _prompt_for(monkeypatch, use_async, turn + FILLER)
    assert key not in prompt and key[8:-6] not in prompt
    assert f"\\n{key[:4]}" in prompt  # the escape in front of the masked key stays
    assert "request succeeded" in prompt


@_BOTH
@pytest.mark.parametrize("wrap", [lambda value: value, lambda value: [value]], ids=["object", "list"])
def test_a_turn_value_that_is_not_text_is_scrubbed_like_stored_tool_json(monkeypatch, use_async, wrap):
    other = SECRET[:8] + "Z" * (len(SECRET) - 12) + SECRET[-4:]  # masks to the same text as SECRET
    value = wrap({SECRET: {"used_by": "first owner"}, other: {"used_by": "second owner"},
                  "api_key": "correct-horse-battery", "output": "y" * 5000})
    before = json.dumps(value)
    prompt = _prompt_for(monkeypatch, use_async, value)
    assert SECRET not in prompt and other not in prompt and "correct-horse-battery" not in prompt
    assert "first owner" in prompt and "second owner" in prompt
    assert "y" * 2000 not in prompt  # cut like any long turn
    assert json.dumps(value) == before
