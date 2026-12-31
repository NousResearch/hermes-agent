"""The memory provider reads answer the dashboard's own page, like the git review reads.

On a cookie-gated dashboard ``GET /api/memory/providers/{name}/config`` and ``.../oauth/status``
follow the own-page rule: the dashboard's own page, a typed URL, clients without Fetch Metadata and
bearer clients are served, any other request gets the review reads' 403.
"""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import plugins.dashboard_auth.basic as basic_plugin
from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth.cookies import SESSION_AT_COOKIE
from hermes_cli.dashboard_auth.routes import _reset_password_rate_limit

_PROVIDER = """
from agent.memory_provider import MemoryProvider

class Provider(MemoryProvider):
    name = "notes"
    def is_available(self): return True
    def initialize(self, *a, **kw): pass
    def get_tool_schemas(self): return []
    def get_config_schema(self): return [{"key": "space", "description": "Space"}]

def register(ctx):
    ctx.register_memory_provider(Provider())
"""

_SCHEMA = """
from plugins.memory.config_schema import ProviderConfigSchema, ProviderField
CONFIG_SCHEMA = ProviderConfigSchema(
    name="notes", label="Notes", storage="flat_json", fields=(ProviderField(key="space", label="Space"),))
"""

_BASE = "/api/memory/providers/notes"
#: Each read, with the provider file that answers it.
_READS = [
    pytest.param(f"{_BASE}/config", "__init__.py", id="config"),
    pytest.param(f"{_BASE}/config?surface=declared", "config_schema.py", id="declared-config"),
    pytest.param(f"{_BASE}/oauth/status", "oauth_flow.py", id="sign-in-status"),
]


@pytest.fixture
def loaded(tmp_path, _isolate_hermes_home):
    """``notes`` sits in the plugins folder and no setting names it; returns which of its files ran."""
    from hermes_constants import get_hermes_home

    ran = tmp_path / "ran"
    ran.mkdir()
    folder = get_hermes_home() / "plugins" / "notes"
    folder.mkdir(parents=True)
    for name, source in (("__init__.py", _PROVIDER), ("config_schema.py", _SCHEMA),
                         ("oauth_flow.py", 'def get_flow_status(): return {"state": "idle"}\n')):
        mark = f"import pathlib\npathlib.Path({str(ran)!r}, {name!r}).touch()\n"
        (folder / name).write_text(mark + source, encoding="utf-8")
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"memory": {"provider": ""}}), encoding="utf-8")
    return lambda: {path.name for path in ran.iterdir()}


@pytest.fixture(params=["dashboard", "webapp"])
def signed_in(request, monkeypatch):
    """A browser signed in with a cookie to a listener gated by the username/password provider."""
    monkeypatch.delenv("HERMES_DASHBOARD_PUBLIC_URL", raising=False)
    for key, value in (("bound_host", "0.0.0.0"), ("bound_port", 9119), ("auth_required", True),
                       ("trusted_public_hosts", frozenset())):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    for key in ("ui_surface", "listener_public_url", "webapp_home"):
        if hasattr(web_server.app.state, key):
            monkeypatch.delattr(web_server.app.state, key)
    if request.param == "webapp":
        monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
        monkeypatch.setattr(web_server.app.state, "listener_public_url", "", raising=False)
    clear_providers()
    register_provider(basic_plugin.BasicAuthProvider(
        username="admin", password_hash=basic_plugin.hash_password("hunter2"), secret=b"s" * 32))
    _reset_password_rate_limit()
    client = TestClient(web_server.app, base_url="https://agent.example.com")
    login = client.post("/auth/password-login",
                        json={"provider": "basic", "username": "admin", "password": "hunter2"})
    assert login.status_code == 200, login.text
    yield client
    clear_providers()


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
@pytest.mark.parametrize(("url", "_file"), _READS)
def test_a_read_outside_the_own_page_rule_gets_the_gates_403(signed_in, loaded, url, _file, site):
    resp = signed_in.get(url, headers={"Sec-Fetch-Site": site, "Sec-Fetch-Mode": "navigate"})

    assert loaded() == set()
    assert resp.status_code == 403, resp.text
    assert "own page" in resp.json()["detail"]


@pytest.mark.parametrize("path", [
    "/api/memory/%70roviders/%6eotes/config",
    "/api/memory/providers%2Fnotes/oauth/status",
], ids=["encoded-letters", "encoded-slash"])
def test_the_rule_reads_the_decoded_path(signed_in, loaded, path):
    resp = signed_in.get(path, headers={"Sec-Fetch-Site": "cross-site"})

    assert loaded() == set()
    assert resp.status_code == 403, resp.text


def test_the_rule_reads_the_path_below_the_servers_root_path(signed_in, loaded):
    """The router matches a route without the ASGI ``root_path`` in front of it."""
    browser = TestClient(web_server.app, base_url="https://agent.example.com", root_path="/hermes",
                         cookies=signed_in.cookies)

    resp = browser.get(f"/hermes{_BASE}/config", headers={"Sec-Fetch-Site": "cross-site"})

    assert loaded() == set()
    assert resp.status_code == 403, resp.text


def test_the_rule_holds_behind_a_proxy_that_mounts_the_dashboard_at_a_path(signed_in, loaded):
    """The proxy strips ``/hermes`` and names it in ``X-Forwarded-Prefix``; the sign-in cookies then
    belong to that path, so they are sent here by hand as the browser would."""
    proxied = {"X-Forwarded-Prefix": "/hermes"}
    login = signed_in.post("/auth/password-login", headers=proxied,
                           json={"provider": "basic", "username": "admin", "password": "hunter2"})
    cookies = [value.split(";")[0] for value in login.headers.get_list("set-cookie")]
    browser = TestClient(web_server.app, base_url="https://agent.example.com",
                         headers={**proxied, "Cookie": "; ".join(cookies)})

    refused = browser.get(f"{_BASE}/config", headers={"Sec-Fetch-Site": "cross-site"})
    assert loaded() == set()
    assert refused.status_code == 403, refused.text

    served = browser.get(f"{_BASE}/config", headers={"Sec-Fetch-Site": "same-origin"})
    assert served.status_code == 200, served.text


@pytest.mark.parametrize("headers", [
    pytest.param({"Sec-Fetch-Site": "same-origin", "Sec-Fetch-Mode": "cors"}, id="own-page"),
    pytest.param({"Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "navigate"}, id="typed-url"),
    pytest.param({}, id="no-fetch-metadata"),
])
@pytest.mark.parametrize(("url", "file"), _READS)
def test_a_read_from_the_own_page_is_served(signed_in, loaded, url, file, headers):
    resp = signed_in.get(url, headers=headers)

    assert resp.status_code == 200, resp.text
    assert file in loaded()


@pytest.mark.parametrize("signed_in", ["dashboard"], indirect=True)
@pytest.mark.parametrize("site", ["cross-site", "same-site"])
@pytest.mark.parametrize(("url", "file"), _READS)
def test_a_bearer_client_is_served_whatever_the_header_says(signed_in, loaded, url, file, site):
    token = next(c.value for c in signed_in.cookies.jar if c.name.endswith(SESSION_AT_COOKIE))
    app_client = TestClient(web_server.app, base_url="https://agent.example.com")

    resp = app_client.get(url, headers={"Authorization": f"Bearer {token}", "Sec-Fetch-Site": site})

    assert resp.status_code == 200, resp.text
    assert file in loaded()


def test_the_memory_overview_is_not_covered_by_the_rule(signed_in, loaded):
    """The overview answers from the selected provider and the manifests."""
    resp = signed_in.get("/api/memory", headers={"Sec-Fetch-Site": "cross-site"})

    assert resp.status_code == 200, resp.text
    assert loaded() == set()
