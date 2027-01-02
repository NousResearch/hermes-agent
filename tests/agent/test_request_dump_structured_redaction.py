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


def test_request_dump_preserves_schema_metadata_and_disk_stdout_parity(monkeypatch, tmp_path, capsys):
    """The shared redactor must keep benign structure while producing one payload for both sinks."""
    import run_agent

    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setenv("HERMES_DUMP_REQUEST_STDOUT", "1")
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

    schema = {
        "type": "object",
        "properties": {
            "password": {"type": "string", "description": "the value to set"},
            "username": {"type": "string"},
        },
        "required": ["password"],
        "dependentRequired": {"password": ["username"]},
    }
    request = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4096,
        "stop_tokens": ["END"],
        "metadata": {
            "password_policy": "strict",
            "diagnostics": {
                "request_id": "trace-123",
                "attempt": 2,
            },
        },
        "tools": [{"type": "function", "function": {"name": "set_value", "parameters": schema}}],
    }
    request_before = json.loads(json.dumps(request))
    error_body = {
        "error": {
            "message": "invalid request",
            "diagnostics": {"password_policy": "strict", "request_id": "trace-123"},
        }
    }
    error = ValueError("provider rejected request")
    error.body = error_body

    path = agent._dump_api_request_debug(request, reason="non_retryable_client_error", error=error)

    assert path is not None and path.exists()
    disk = json.loads(path.read_text(encoding="utf-8"))
    stdout = capsys.readouterr().out
    assert json.loads(stdout[stdout.index("{"):]) == disk
    body = disk["request"]["body"]
    assert body["metadata"] == request_before["metadata"]
    assert body["tools"][0]["function"]["parameters"] == schema
    assert (body["max_tokens"], body["stop_tokens"]) == (4096, ["END"])
    assert disk["error"]["body"] == error_body
    assert request == request_before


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
