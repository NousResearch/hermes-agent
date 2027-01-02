"""The config schema names the keys a save would skip, so a client can show them locked."""

import pytest


@pytest.fixture()
def client(_isolate_hermes_home):
    testclient = pytest.importorskip("starlette.testclient")
    from hermes_cli import web_server

    with testclient.TestClient(web_server.app) as c:
        c.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN
        yield c


def test_schema_lists_exactly_the_keys_an_administrator_pinned(client, tmp_path, monkeypatch):
    assert client.get("/api/config/schema").json()["locked_keys"] == []

    from hermes_cli import managed_scope

    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("display:\n  show_reasoning: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()

    assert client.get("/api/config/schema").json()["locked_keys"] == ["display.show_reasoning"]
