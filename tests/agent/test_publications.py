"""Preview publication lifecycle against a real loopback host that enforces audiences over HTTP."""

from __future__ import annotations

import pytest

from agent import publications
from agent.publications import PublicationError
from agent.publish_host_registry import _registry
from tests.agent.loopback_publish_host import OWNER, LoopbackHost, LoopbackServer, fetch


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    srv = LoopbackServer()
    _registry.reset_for_tests()
    yield srv
    _registry.reset_for_tests()
    srv.close()


def _app(tmp_path, body: str = "<h1>v1</h1>"):
    folder = tmp_path / "app"
    folder.mkdir(exist_ok=True)
    (folder / "index.html").write_text(body, encoding="utf-8")
    return folder


def test_public_only_host_never_substitutes_a_public_link(server, tmp_path):
    _registry.register(LoopbackHost(server, name="pubonly", enforces=["public"]))
    app = _app(tmp_path)
    view = publications.view("s1", app)
    assert view["hosts"][0]["audiences"] == ["public"]
    with pytest.raises(PublicationError, match="cannot restrict"):
        publications.publish("s1", app, host_name="pubonly", audience="named_people", viewers=["mate@example.test"])
    assert server.uploads == 0 and server.sites == {}
    assert publications.view("s1", app)["record"] is None

    # A host that accepts a restricted release but serves it publicly is caught by the readback.
    _registry.register(LoopbackHost(server, name="liar", enforces=["named_people"]))
    server.serve_public_regardless = True
    with pytest.raises(PublicationError, match="different audience"):
        publications.publish("s1", app, host_name="liar", audience="named_people", viewers=["mate@example.test"])
    assert server.sites == {}  # withdrawn at once
    assert publications.view("s1", app)["record"] is None


def test_release_update_failed_release_and_withdraw_read_back(server, tmp_path):
    _registry.register(LoopbackHost(server))
    app = _app(tmp_path)
    record = publications.publish("s1", app, host_name="loopback", audience="named_people",
                                  viewers=["mate@example.test"])
    url = record["url"]
    assert fetch(url, "mate@example.test") == (200, b"<h1>v1</h1>")
    assert fetch(url, "stranger@example.test")[0] == 403
    assert fetch(url, OWNER)[0] == 403  # only the named viewer list, as asked

    (app / "index.html").write_text("<h1>v2</h1>", encoding="utf-8")
    view = publications.view("s1", app)
    assert view["changed"] and view["record"]["state"] == "live" and view["record"]["revision"] == "1"

    server.fail_next_release = True
    with pytest.raises(PublicationError, match="previous link is unchanged"):
        publications.publish("s1", app, host_name="loopback", audience="named_people", viewers=["mate@example.test"])
    kept = publications.view("s1", app)["record"]
    assert (kept["url"], kept["revision"], kept["state"]) == (url, "1", "live") and kept["last_error"]
    assert fetch(url, "mate@example.test") == (200, b"<h1>v1</h1>")

    updated = publications.publish("s1", app, host_name="loopback", audience="named_people",
                                   viewers=["mate@example.test"])
    assert (updated["url"], updated["revision"]) == (url, "2")
    assert fetch(url, "mate@example.test") == (200, b"<h1>v2</h1>")
    assert not publications.view("s1", app)["changed"]

    server.ignore_withdraw = True
    with pytest.raises(PublicationError, match="still serves"):
        publications.withdraw("s1", app)
    assert publications.view("s1", app)["record"]["state"] == "live"

    server.ignore_withdraw = False
    gone = publications.withdraw("s1", app)
    assert gone["state"] == "absent" and fetch(url, "mate@example.test")[0] == 404
    assert (app / "index.html").read_text(encoding="utf-8-sig") == "<h1>v2</h1>"  # source kept
