from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[3]
FONTS = ("brand-mona-sans.ttf", "brand-oswald.woff2")


@pytest.mark.parametrize("prefix", ["", "/hermes"])
def test_server_rendered_pages_load_local_fonts_under_the_prefix(prefix):
    from hermes_cli.dashboard_auth.login_page import (
        _apply_proxy_prefix, _render_notice_html, render_native_provider_choice_html,
        render_native_sign_in_done_html, render_private_launch_html,
    )
    from hermes_cli.dashboard_auth.registry import ProviderEntry
    from hermes_cli.oauth_callback_page import render_oauth_callback_page
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

    provider = ProviderEntry("stub", StubAuthProvider())
    pages = [
        render_native_provider_choice_html(
            providers=[provider], authorize_path="/auth/native/authorize",
            code_challenge="challenge", code_challenge_method="S256",
            redirect_uri="http://127.0.0.1:53123/cb", state="state", prefix=prefix),
        render_private_launch_html(prefix=prefix),
        render_native_sign_in_done_html(prefix=prefix),
        _apply_proxy_prefix(_render_notice_html(title="t", heading="h", body="b"), prefix),
        render_oauth_callback_page(heading="Connected.", prefix=prefix),
    ]
    for page in pages:
        for name in FONTS:
            assert f"url('{prefix}/assets/{name}')" in page
        if prefix:
            assert "url('/assets/" not in page
        assert "@font-face {{" not in page


@pytest.mark.parametrize("prefix", ["", "/hermes"])
def test_dashboard_index_serves_local_fonts_under_the_prefix(monkeypatch, tmp_path, prefix):
    from hermes_cli import web_server as server
    from hermes_cli.web_server_dashboard import mount_spa

    (tmp_path / "index.html").write_bytes((ROOT / "web" / "index.html").read_bytes())
    (tmp_path / "assets").mkdir()
    for name in FONTS:
        (tmp_path / "assets" / name).write_bytes((ROOT / "web" / "public" / "assets" / name).read_bytes())
    app = FastAPI()
    app.state.web_dist = tmp_path
    monkeypatch.setattr(server, "app", app)
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    mount_spa(app)
    client = TestClient(app)

    headers = {"X-Forwarded-Prefix": prefix} if prefix else {}
    page = client.get("/", headers=headers)
    assert page.status_code == 200
    for name in FONTS:
        assert f"url('{prefix}/assets/{name}')" in page.text
        font = client.get(f"/assets/{name}")
        assert font.status_code == 200
        assert font.content == (ROOT / "apps" / "desktop" / "public" / "assets" / name).read_bytes()


@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.parametrize(
    ("headers", "expected"),
    [({}, ""), ({"X-Forwarded-Prefix": "/hermes"}, "/hermes"), ({"X-Forwarded-Prefix": "//evil"}, "")],
)
def test_gateway_connection_callback_fonts_follow_the_prefix(monkeypatch, headers, expected, failed):
    from hermes_cli.oauth_callback_page import CALLBACK_SECURITY_HEADERS
    from hermes_cli.web_routers import gateway_connections_reach as reach

    def complete_sign_in(**kwargs):
        if failed:
            raise reach.oauth.OAuthSignInError("sign-in failed")

    monkeypatch.setattr(reach.oauth, "complete_sign_in", complete_sign_in)
    app = FastAPI()
    app.include_router(reach.router)
    response = TestClient(app).get(reach.oauth.CALLBACK_PATH, params={"code": "c", "state": "s"}, headers=headers)

    assert response.status_code == (400 if failed else 200)
    assert response.headers["Content-Security-Policy"] == CALLBACK_SECURITY_HEADERS["Content-Security-Policy"]
    for name in FONTS:
        assert f"url('{expected}/assets/{name}')" in response.text
    if expected:
        assert "url('/assets/" not in response.text
