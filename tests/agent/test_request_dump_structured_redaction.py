"""Real request-dump path preserves JSON while redacting corrupting values."""

import json

import pytest


def test_request_dump_corrupting_secret_is_parseable_and_preserves_safe_fields(
    monkeypatch, tmp_path
):
    import run_agent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    agent = run_agent.AIAgent(
        model="gpt-4o",
        base_url="http://127.0.0.1:9208/v1",
        api_key="test-key",
        quiet_mode=True,
        max_iterations=1,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.logs_dir = tmp_path
    secret = "DB_PASSWORD=pw1longer" + "value99"

    path = agent._dump_api_request_debug(
        {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": secret}],
            "metadata": {"safe": "keep", "note": f"export {secret}"},
        },
        reason="preflight",
    )

    assert path is not None and path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["request"]["body"]["metadata"]["safe"] == "keep"
    assert "pw1longervalue99" not in path.read_text(encoding="utf-8")


def test_request_dump_list_held_env_secret_keeps_sibling_fields(monkeypatch, tmp_path):
    import run_agent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    agent = run_agent.AIAgent(
        model="gpt-4o",
        base_url="http://127.0.0.1:9208/v1",
        api_key="test-key",
        quiet_mode=True,
        max_iterations=1,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.logs_dir = tmp_path
    secret = "DB_PASSWORD=pw1longer" + "value99"

    path = agent._dump_api_request_debug(
        {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"safe": "keep", "env": [secret]},
        },
        reason="preflight",
    )

    assert path is not None and path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    body = payload["request"]["body"]
    assert body["metadata"]["safe"] == "keep"
    assert body["messages"][0]["content"] == "hi"
    assert "pw1longervalue99" not in path.read_text(encoding="utf-8")


def test_request_dump_keeps_no_attached_media(monkeypatch, tmp_path):
    import base64
    import os

    import run_agent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    agent = run_agent.AIAgent(model="gpt-4o", base_url="http://127.0.0.1:9208/v1", api_key="test-key", quiet_mode=True,
                              max_iterations=1, skip_context_files=True, skip_memory=True)
    agent.logs_dir = tmp_path
    media = base64.b64encode(os.urandom(9000)).decode()
    parts = [{"type": "text", "text": "what is this?"},
             {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{media}"}},
             {"type": "input_audio", "input_audio": {"data": media, "format": "wav"}}]

    path = agent._dump_api_request_debug({"model": "gpt-4o", "messages": [{"role": "user", "content": parts}]},
                                         reason="non_retryable_client_error", error=ValueError(f"bad part: {media}"))

    text = path.read_text(encoding="utf-8")
    assert media[100:400] not in text
    kept = json.loads(text)["request"]["body"]["messages"][0]["content"]
    assert kept[0] == parts[0] and [p["type"] for p in kept] == ["text", "video_url", "input_audio"]
    assert kept[1]["video_url"]["url"] == "data:video/mp4;base64,[12000 base64 characters omitted]"


def test_request_dump_masks_credential_fields_without_a_known_key_format(monkeypatch, tmp_path, capsys):
    import run_agent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    monkeypatch.setenv("HERMES_DUMP_REQUEST_STDOUT", "1")
    agent = run_agent.AIAgent(model="gpt-4o", base_url="http://127.0.0.1:9208/v1", api_key="test-key", quiet_mode=True,
                              max_iterations=1, skip_context_files=True, skip_memory=True)
    agent.logs_dir = tmp_path
    fields = {
        "extra_headers": {"Authorization": "Bearer {}", "X-Authorization": "{}", "Proxy-Authorization": "Basic {}",
                          "X-Api-Token": "{}", "x-api-key": "{}", "x-functions-key": "{}", "Cookie": "{}"},
        "extra_body": {"accessToken": "{}", "privateKey": "{}", "session_cookie": "{}", "jwt": "{}", "agent_key": "{}",
                       "api_key": ["{}"], "api_keys": ["{}"], "token": ["{}"]},
    }
    values = []

    def fill(template):
        values.append(f"opaque{len(values)}Value7x9Q3zz")
        return template.format(values[-1])

    filled = {group: {name: [fill(v[0])] if isinstance(v, list) else fill(v) for name, v in names.items()}
              for group, names in fields.items()}
    schema = {"type": "object", "properties": {"password": {"type": "string", "description": "the new password"}},
              "required": ["password"], "dependentRequired": {"password": ["username"]}}
    request = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4096,
               "stop_tokens": ["END"], "tools": [{"type": "function", "function": {"name": "f", "parameters": schema}}],
               **filled}
    before = json.dumps(request)
    error = RuntimeError("refused")
    error.body = {"error": {"message": "refused", "agent_key": fill("{}")}}

    path = agent._dump_api_request_debug(request, reason="non_retryable_client_error", error=error)

    raw = path.read_text(encoding="utf-8")
    printed = capsys.readouterr().out
    assert [v for v in values if v in raw or v in printed] == []
    dump = json.loads(raw)
    body = dump["request"]["body"]
    assert body["tools"][0]["function"]["parameters"] == schema
    assert (body["max_tokens"], body["stop_tokens"]) == (4096, ["END"])
    assert dump["error"]["body"]["error"]["message"] == "refused"
    assert json.dumps(request) == before


def _dump(monkeypatch, tmp_path, request, error, api_key="test-key", anthropic_client=None):
    import run_agent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    monkeypatch.setenv("HERMES_DUMP_REQUEST_STDOUT", "1")
    agent = run_agent.AIAgent(model="gpt-4o", base_url="http://127.0.0.1:9208/v1", api_key=api_key, quiet_mode=True,
                              max_iterations=1, skip_context_files=True, skip_memory=True)
    agent.logs_dir = tmp_path
    if anthropic_client is not None:
        agent.api_mode, agent._anthropic_client = "anthropic_messages", anthropic_client
    path = agent._dump_api_request_debug({"model": "gpt-4o", "messages": [], **request},
                                         reason="non_retryable_client_error", error=error)
    return path.read_text(encoding="utf-8")


def _refusal(text, headers=None):
    """The error the OpenAI SDK raises for a 400 reply with this body."""
    import httpx
    import openai

    client = openai.OpenAI(api_key="test-key", base_url="http://127.0.0.1:9208/v1")
    response = httpx.Response(400, text=text, request=httpx.Request(
        "POST", "http://127.0.0.1:9208/v1/chat/completions", headers=headers))
    return client._make_status_error_from_response(response)


_ECHOED = {
    "agent_key": "opaque1é\\Val\nue\"7x'9Q3zz", "jwt": "opaque2\\Value7x9Q3zz", "api_key": ["opaque3Value7x9Q3zz"],
    "x-functions-key": "opaque4Value7x9Q3zz", "Authorization": "Bearer opaque5Value7x9Q3zz",
    "session_cookie": "opaque6Value7x9Q3zz",
}
_ECHOED_PARTS = [f"opaque{n}" for n in range(1, 7)]


def test_request_dump_masks_credentials_repeated_in_the_error_text(monkeypatch, tmp_path, capsys):
    # ``error`` and ``"`` are values and ordinary text at once; ``jwt`` beside ``error`` is not in the SDK's ``body``.
    reply = {"error": {"message": "bad request for opaque5Value7x9Q3zz", "code": "error", "clientSecret": "error",
                       "password": '"', **_ECHOED}, "jwt": "pin42"}

    raw = _dump(monkeypatch, tmp_path, {}, _refusal(json.dumps(reply)))

    printed = capsys.readouterr().out
    assert [v for v in [*_ECHOED_PARTS, "pin42"] if v in raw or v in printed] == []
    error = json.loads(raw)["error"]
    text = json.loads(error["response_text"])
    assert text["error"] == error["body"]
    assert (text["error"]["message"], text["error"]["code"]) == ("bad request for ***", "error")
    assert error["message"].startswith("Error code: 400 - {'error': {'message': 'bad request for ***', 'code': 'error', ")


def test_request_dump_masks_request_credentials_in_an_unparseable_reply(monkeypatch, tmp_path, capsys):
    cut = json.dumps({"detail": "bad request", "input": _ECHOED})[:-2]
    unicode_kept = json.dumps(_ECHOED, ensure_ascii=False)[:-1]

    raw = _dump(monkeypatch, tmp_path, {"extra_body": _ECHOED}, _refusal(f"{cut}\n{unicode_kept}\n{_ECHOED!r}"))

    printed = capsys.readouterr().out
    assert [v for v in _ECHOED_PARTS if v in raw or v in printed] == []
    error = json.loads(raw)["error"]
    assert all(error[k].startswith('{"detail": "bad request"') for k in ("message", "body", "response_text"))


_KEY = "zzOpaqueKey9Q3xx7788"


@pytest.mark.parametrize("held_by", ["openai", "anthropic_api_key", "anthropic_auth_token", "sent_header"])
def test_request_dump_masks_the_client_key_the_reply_repeats(monkeypatch, tmp_path, capsys, held_by):
    import anthropic

    key, client, headers = "test-key", None, None
    if held_by == "openai":
        key = _KEY
    elif held_by == "sent_header":  # an ``extra_headers`` entry or a bearer hook: the client does not hold it as its key
        headers = {"Authorization": f"Bearer {_KEY}"}
    else:
        client = anthropic.Anthropic(base_url="http://127.0.0.1:9208", **{held_by.removeprefix("anthropic_"): _KEY})
    reply = {"error": {"message": f"Invalid API key: {_KEY}", "details": {_KEY: "rejected", f"{_KEY}\n": "x", "***": "kept"}}}

    raw = _dump(monkeypatch, tmp_path, {}, _refusal(json.dumps(reply), headers), key, client)

    assert _KEY not in raw and _KEY not in capsys.readouterr().out
    error = json.loads(raw)["error"]
    assert error["body"]["message"] == "Invalid API key: ***"
    assert sorted(error["body"]["details"].values()) == ["kept", "rejected", "x"]
    assert json.loads(error["response_text"])["error"] == error["body"]
    assert "Invalid API key: ***" in error["message"]


def test_request_dump_masks_the_client_key_in_an_error_without_a_request(monkeypatch, tmp_path):
    import httpx

    for error in (RuntimeError(f"bad key {_KEY}"), httpx.ReadError(f"bad key {_KEY}")):
        assert json.loads(_dump(monkeypatch, tmp_path, {}, error, _KEY))["error"]["message"] == "bad key ***"


def test_request_dump_keeps_an_error_reply_without_credentials_as_sent(monkeypatch, tmp_path):
    text = '{"error":  {"message": "max_tokens is too large: 9", "code": "invalid"}}'

    error = json.loads(_dump(monkeypatch, tmp_path, {"extra_body": {"jwt": "invalid"}}, _refusal(text)))["error"]

    assert error["response_text"] == text
    assert error["body"] == {"message": "max_tokens is too large: 9", "code": "invalid"}


def test_plural_token_names_are_credentials_and_token_settings_are_not():
    from agent.redact_structured import mask_credential_fields

    held = ["tokens", "access_tokens", "refresh_tokens", "auth_tokens", "api_tokens", "accessTokens", "X-Api-Tokens"]
    settings = {"max_tokens": "9", "stop_tokens": ["END"], "input_tokens": "3", "maxTokens": "9", "subtokens": ["a"],
                "xaccesstokens": ["a"], "tokens": [1, 2]}

    assert mask_credential_fields({k: ["v"] for k in held}) == {k: ["***"] for k in held}
    assert mask_credential_fields(settings) == settings


def test_only_schema_name_lists_skip_masking_under_the_dependency_keys():
    from agent.redact_structured import mask_credential_fields

    for key in ("dependencies", "dependentRequired"):
        schema = {key: {"password": ["username"], "token": {"properties": {"jwt": {"type": "string"}}}}}
        assert mask_credential_fields(schema) == schema
        assert mask_credential_fields({key: {"jwt": "v", "db": {"agent_key": "v"}, "all": [{"jwt": "v"}]}}) == {
            key: {"jwt": "***", "db": {"agent_key": "***"}, "all": [{"jwt": "***"}]}}
        assert mask_credential_fields({key: [{"name": "db", "agent_key": "v"}]}) == {key: [{"name": "db", "agent_key": "***"}]}
