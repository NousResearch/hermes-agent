"""Reject flat-string a2a_agents entries with an explicit nested-object error."""

from plugins.platforms.a2a import protocol, tools


def test_flat_string_entry_is_rejected():
    err = tools._a2a_agents_entry_error("diego", "https://diego.example")
    assert err is not None
    assert "flat URL string" in err
    assert "url: https://diego.example" in err


def test_non_object_entry_is_rejected():
    err = tools._a2a_agents_entry_error("diego", ["https://diego.example"])
    assert err is not None
    assert "nested object" in err
    assert "list" in err


def test_nested_object_entry_is_accepted():
    assert tools._a2a_agents_entry_error("diego", {"url": "https://diego.example"}) is None


def test_call_returns_explicit_error_for_flat_string(monkeypatch):
    monkeypatch.setattr(
        tools, "_load_config", lambda: {"a2a_agents": {"diego": "https://diego.example"}}
    )
    out = tools.a2a_call({"agent": "diego", "message": "ping"})
    assert "flat URL string" in out
    assert "nested object" in out
    assert "AttributeError" not in out


def test_call_returns_explicit_error_for_non_object_entry(monkeypatch):
    monkeypatch.setattr(
        tools, "_load_config", lambda: {"a2a_agents": {"diego": 12}}
    )
    out = tools.a2a_call({"agent": "diego", "message": "ping"})
    assert "nested object" in out
    assert "int" in out


def test_direct_url_call_ignores_unrelated_flat_entry(monkeypatch):
    monkeypatch.setattr(
        tools, "_load_config", lambda: {"a2a_agents": {"diego": "https://diego.example"}}
    )
    monkeypatch.setattr(tools, "_http_get_json", lambda url, h, t: None)

    def fake_post(url, body, headers, timeout):
        return protocol.jsonrpc_result(
            body["id"],
            protocol.build_task("t", "c1", protocol.STATE_COMPLETED, "PONG"),
        )

    monkeypatch.setattr(tools, "_http_post_json", fake_post)
    out = tools.a2a_call({"agent": "https://peer.example", "message": "ping"})
    assert "PONG" in out
    assert "flat URL string" not in out


def test_nested_call_still_reaches_peer(monkeypatch):
    monkeypatch.setattr(
        tools, "_load_config", lambda: {"a2a_agents": {"diego": {"url": "http://localhost:9999"}}}
    )
    monkeypatch.setattr(tools, "_http_get_json", lambda url, h, t: None)

    def fake_post(url, body, headers, timeout):
        return protocol.jsonrpc_result(
            body["id"],
            protocol.build_task("t", "c1", protocol.STATE_COMPLETED, "PONG"),
        )

    monkeypatch.setattr(tools, "_http_post_json", fake_post)
    out = tools.a2a_call({"agent": "diego", "message": "ping"})
    assert "PONG" in out


def test_list_reports_flat_string_without_crashing(monkeypatch):
    monkeypatch.setattr(
        tools,
        "_load_config",
        lambda: {
            "a2a_agents": {
                "diego": "https://diego.example",
                "lemuel": {"url": "https://lemuel.example"},
            }
        },
    )
    out = tools.a2a_list({})
    assert "flat URL string" in out
    assert "lemuel" in out
    assert "https://lemuel.example" in out
    assert "AttributeError" not in out


def test_orchestrate_rejects_flat_string(monkeypatch):
    monkeypatch.setattr(
        tools, "_load_config", lambda: {"a2a_agents": {"diego": "https://diego.example"}}
    )
    out = tools.a2a_orchestrate({"capability": "*", "message": "ping"})
    assert "flat URL string" in out
    assert "AttributeError" not in out


def test_mapping_error_when_a2a_agents_is_not_a_dict(monkeypatch):
    monkeypatch.setattr(tools, "_load_config", lambda: {"a2a_agents": "https://diego.example"})
    out = tools.a2a_call({"agent": "diego", "message": "ping"})
    assert "mapping of peer names" in out
