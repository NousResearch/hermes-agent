"""Real request-dump path preserves JSON while redacting corrupting values."""

import json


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
