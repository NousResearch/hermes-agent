"""Real request-dump path preserves JSON while redacting corrupting values."""

import json
from types import SimpleNamespace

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


@pytest.mark.parametrize("name, value", [
    ("Authorization", "ApiKey {}"), ("Authorization", "Key {}"), ("Authorization", "Api-Key {}"),
    ("Authorization", "Token token={}"), ("Authorization", 'Token token="{}", nonce="n1"'),
    ("Cookie", "theme=dark; session={}"), ("Cookie", 'session="{}"; theme=dark'), ("Cookie", "session={}; note=a,b"),
    ("X-Api-Key", '"{}"'), ("Ocp-Apim-Subscription-Key", "{}"), ("openai-api-key", "{}"), ("anthropic-api-key", "{}"),
])
def test_request_dump_masks_the_bare_key_of_every_credential_header(monkeypatch, tmp_path, capsys, name, value):
    key = "zzOpaque,Key9Q3xx7788" if "a,b" in value else _KEY
    reply = json.dumps({"error": {"message": f"Invalid API key: {key}", "code": "dark"}})

    for headers, request in (([(name, value.format(key))], {}), (None, {"extra_headers": {name: value.format(key)}})):
        raw = _dump(monkeypatch, tmp_path, request, _refusal(reply, headers))

        assert key not in raw and key not in capsys.readouterr().out
        error = json.loads(raw)["error"]
        assert error["body"] == {"message": "Invalid API key: ***", "code": "dark"}
        assert json.loads(error["response_text"])["error"] == error["body"]


def test_request_dump_masks_each_value_of_a_repeated_header(monkeypatch, tmp_path):
    keys = [_KEY, "zzSecondKey9Q3xx7788"]
    reply = json.dumps({"error": {"message": f"Invalid API keys: {keys[1]} {keys[0]}"}})

    raw = _dump(monkeypatch, tmp_path, {}, _refusal(reply, [("X-Api-Key", k) for k in keys]))

    assert json.loads(raw)["error"]["body"] == {"message": "Invalid API keys: *** ***"}


def test_request_dump_keeps_words_of_a_validation_message_under_a_credential_name(monkeypatch, tmp_path):
    reply = json.dumps({"error": {"message": "credentials required", "api_key": "missing credentials"}})

    error = json.loads(_dump(monkeypatch, tmp_path, {}, _refusal(reply)))["error"]

    assert error["body"] == {"message": "credentials required", "api_key": "***"}


def test_request_dump_masks_the_bare_key_of_a_header_only_the_reply_shows(monkeypatch, tmp_path):
    reply = json.dumps({"error": {"message": f"upstream refused {_KEY}", "sent": {"Authorization": f"ApiKey {_KEY}"}}})

    error = json.loads(_dump(monkeypatch, tmp_path, {}, _refusal(reply)))["error"]

    assert error["body"] == {"message": "upstream refused ***", "sent": {"Authorization": "***"}}


@pytest.mark.parametrize("held_by", ["client", "default_headers", "auth_token_beside_api_key", "agent"])
def test_request_dump_masks_a_key_held_only_by_the_client_when_the_error_has_no_request(monkeypatch, tmp_path, held_by):
    import anthropic

    kwargs = {"default_headers": {"default_headers": {"X-Gateway-Token": _KEY}}, "auth_token_beside_api_key": {"auth_token": _KEY}}
    plain = {"agent": object(), "client": SimpleNamespace(api_key=_KEY)}
    client = plain.get(held_by) or anthropic.Anthropic(base_url="http://127.0.0.1:9208", api_key="other-key-1", **kwargs[held_by])

    raw = _dump(monkeypatch, tmp_path, {}, RuntimeError(f"bad key {_KEY}"), _KEY if held_by == "agent" else "test-key", client)

    assert json.loads(raw)["error"]["message"] == "bad key ***"


def test_request_dump_masks_the_sent_key_in_an_sdk_error_without_a_response(monkeypatch, tmp_path):
    import httpx
    import openai

    sent = httpx.Request("POST", "http://127.0.0.1:9208/v1/chat/completions", headers={"X-Gateway-Token": _KEY})
    raw = _dump(monkeypatch, tmp_path, {}, openai.APIError(f"bad key {_KEY}", sent, body={"message": f"bad key {_KEY}"}))

    assert _KEY not in raw and json.loads(raw)["error"]["message"] == "bad key ***"


def test_request_dump_is_written_for_a_client_whose_key_cannot_be_read(monkeypatch, tmp_path):
    class Client:
        @property
        def api_key(self):
            raise RuntimeError("no key yet")

        default_headers = api_key

    assert json.loads(_dump(monkeypatch, tmp_path, {}, RuntimeError(f"bad key {_KEY}"), _KEY, Client()))["error"]["message"] == "bad key ***"


@pytest.mark.parametrize("frame", [
    f"event: error\ndata: bad key {_KEY}\n\n",
    'data: {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": null, '
    f'"error_type": "400 BadRequestError", "error_message": "bad key {_KEY}"}}\n\n',
    "data: " + json.dumps({"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [
        {"index": 0, "finish_reason": "error",
         "delta": {"content": 'event: error\ndata: {"error": {"message": "bad key ' + _KEY + '"}}\n\n'}}]}) + "\n\ndata: [DONE]\n\n",
], ids=["sse_error_event", "error_chunk", "error_finish_reason"])
def test_request_dump_masks_the_sent_key_in_an_error_from_inside_a_stream(monkeypatch, tmp_path, request, frame):
    """The key is not on the agent's client, only in the request that was sent."""
    import httpx
    import openai

    import run_agent
    from agent.chat_completion_helpers import ProviderStreamError

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    agent = run_agent.AIAgent(model="gpt-4o", base_url="http://127.0.0.1:9208/v1", api_key="test-key", quiet_mode=True,
                              max_iterations=1, skip_context_files=True, skip_memory=True)
    agent.stream_delta_callback = lambda *args, **kwargs: None
    reply = httpx.MockTransport(lambda _: httpx.Response(
        200, headers={"content-type": "text/event-stream", "x-ratelimit-reset": "30"}, text=frame))
    sender = openai.OpenAI(api_key=_KEY, base_url="http://127.0.0.1:9208/v1", max_retries=0,
                           http_client=httpx.Client(transport=reply))
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **kwargs: sender)

    with pytest.raises(ProviderStreamError) as failed:
        agent._interruptible_streaming_api_call({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]})

    assert _KEY in str(failed.value.body)
    if "sse_error_event" not in request.node.name:  # the retry and billing checks read these headers
        assert not failed.value.response.headers
    raw = _dump(monkeypatch, tmp_path, {}, failed.value)
    assert _KEY not in raw and "bad key ***" in raw


def test_request_dump_masks_the_key_of_the_moa_aggregator_in_an_error_from_inside_its_stream(monkeypatch, tmp_path):
    import http.server
    import threading

    import run_agent
    from agent import moa_loop
    from agent.chat_completion_helpers import ProviderStreamError

    class Provider(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            sent = self.headers["Authorization"].removeprefix("Bearer ")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"event: error\ndata: bad key {sent}\n\n".encode())

        def log_message(self, *args):
            pass

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setenv("HERMES_STREAM_RETRIES", "0")
    agent = run_agent.AIAgent(model="gpt-4o", base_url="http://127.0.0.1:9208/v1", api_key="test-key", quiet_mode=True,
                              max_iterations=1, skip_context_files=True, skip_memory=True)
    agent.stream_delta_callback = lambda *args, **kwargs: None
    moa_loop.bind_moa_runtime(agent, "default")
    server = http.server.HTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        slot = {"provider": "custom", "model": "m", "base_url": f"http://127.0.0.1:{server.server_port}/v1", "api_key": _KEY}
        monkeypatch.setattr(moa_loop, "_slot_runtime", lambda aggregator: dict(slot))
        monkeypatch.setattr(moa_loop.MoAChatCompletions, "create", lambda self, **kwargs: self._call_prepared_aggregator(
            {"aggregator": {"provider": "custom", "model": "m"}, "messages": kwargs["messages"], "aggregator_temperature": None}, kwargs))
        with pytest.raises(ProviderStreamError) as failed:
            agent._interruptible_streaming_api_call({"model": "default", "messages": [{"role": "user", "content": "hi"}]})
    finally:
        server.shutdown()
        server.server_close()

    assert _KEY in str(failed.value.body)
    raw = _dump(monkeypatch, tmp_path, {}, failed.value)
    assert _KEY not in raw and "bad key ***" in raw


def test_request_dump_keeps_an_error_reply_without_credentials_as_sent(monkeypatch, tmp_path):
    text = '{"error":  {"message": "max_tokens is too large: 9", "code": "invalid"}}'

    error = json.loads(_dump(monkeypatch, tmp_path, {"extra_body": {"jwt": "invalid"}}, _refusal(text)))["error"]

    assert error["response_text"] == text
    assert error["body"] == {"message": "max_tokens is too large: 9", "code": "invalid"}


def test_plural_token_names_are_credentials_and_token_settings_are_not():
    from agent.redact_structured import mask_credential_fields

    held = ["tokens", "access_tokens", "refresh_tokens", "auth_tokens", "api_tokens", "accessTokens", "X-Api-Tokens",
            "id_tokens", "oauth_tokens"]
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
