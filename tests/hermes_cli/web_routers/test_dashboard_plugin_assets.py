"""Static asset allowlist, caching, ETag revalidation, and gzip tests for
``/dashboard-plugins/<name>/<path>`` (moved out of ``test_web_server.py``).
"""

import pytest

from tests.hermes_cli import test_web_server as web_server_tests

_install_example_plugin = web_server_tests._install_example_plugin  # the fixture


class TestDashboardPluginStaticAssetAllowlist:
    """``/dashboard-plugins/<name>/<path>`` is unauthenticated by design —
    the SPA loads plugin JS via ``<script src>`` and CSS via
    ``<link href>``, neither of which can attach a custom auth header.
    Instead the route restricts file types to the browser-asset
    allowlist (JS/CSS/JSON/images/fonts) so that user-installed
    plugins shipping a ``plugin_api.py`` backend module don't leak
    their Python source to anyone reachable on the loopback port.

    Regression test for the dashboard pentest finding filed alongside
    the ``web-pentest`` skill (PR #32265 / issue #32267), plus caching
    and gzip compression for served plugin assets.
    """

    @pytest.fixture(autouse=True)
    def _setup_test_client(self, monkeypatch, _isolate_hermes_home, _install_example_plugin):
        """Create a TestClient and install the example-dashboard fixture.

        The static-asset allowlist tests need a plugin to point at —
        they verify that ``/dashboard-plugins/example/manifest.json``
        is served while ``plugin_api.py`` and ``__pycache__/*.pyc``
        from the same directory are not. Since the example plugin is
        no longer bundled, ``_install_example_plugin`` lays it down in
        the per-test ``HERMES_HOME`` user-plugins dir.
        """
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")

        from hermes_cli.web_server import app

        self.client = TestClient(app)

    def test_python_source_is_404(self):
        """The example plugin's ``plugin_api.py`` must NOT be served as
        a static asset, even though the file exists under the plugin's
        dashboard directory. Suffix not in the allowlist → 404."""
        resp = self.client.get("/dashboard-plugins/example/plugin_api.py")
        assert resp.status_code == 404

    def test_manifest_json_still_served(self):
        """JSON files remain browser-fetchable — manifests, localized
        data, source maps, etc. all sit in this bucket."""
        resp = self.client.get("/dashboard-plugins/example/manifest.json")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("application/json")
        # And the body is actually the manifest, not the SPA fallback.
        body = resp.json()
        assert body.get("name") == "example"

    def test_path_traversal_still_blocked(self):
        """The allowlist is on top of the existing ``.resolve()`` /
        ``is_relative_to()`` check — a ``.js`` named file at an
        out-of-base path is still rejected as traversal, not served."""
        resp = self.client.get(
            "/dashboard-plugins/example/..%2Fplugin_api.py"
        )
        # 403 traversal-blocked OR 404 (depending on URL decode order)
        # — never 200.
        assert resp.status_code in (403, 404)

    @staticmethod
    def _write_asset(name: str, body: str) -> None:
        from hermes_constants import get_hermes_home
        (get_hermes_home() / "plugins" / "example-dashboard" / "dashboard" / name).write_text(
            body, encoding="utf-8"
        )

    def test_only_versioned_assets_are_immutable_the_rest_revalidate(self):
        """Every plugin asset used to be ``no-store``, so each page load re-downloaded every
        plugin file. A URL that changes with the file (``?v=`` or a content-hashed name) may be
        cached forever; any other URL is revalidated, and a matching ETag gets a 304."""
        self._write_asset("index.js", "one")
        self._write_asset("index.0123abcd.js", "one")
        self._write_asset("index.0123ABCD.js", "one")
        for url in (
            "/dashboard-plugins/example/index.js?v=1.2.0",
            "/dashboard-plugins/example/index.0123abcd.js",
            "/dashboard-plugins/example/index.0123ABCD.js",
        ):
            resp = self.client.get(url)
            assert resp.status_code == 200
            assert "immutable" in resp.headers["cache-control"]

        # A date stamp is not a content hash: the file can change under the same name.
        self._write_asset("index.20260927.js", "one")
        assert self.client.get("/dashboard-plugins/example/index.20260927.js").headers["cache-control"] == "no-cache"

        url = "/dashboard-plugins/example/index.js"
        resp = self.client.get(url)
        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "no-cache"
        etag = resp.headers["etag"]
        unchanged = self.client.get(url, headers={"If-None-Match": etag})
        assert unchanged.status_code == 304
        assert unchanged.content == b""

        self._write_asset("index.js", "two, edited")
        edited = self.client.get(url, headers={"If-None-Match": etag})
        assert edited.status_code == 200
        assert edited.text == "two, edited"

        # A version query never widens what is served.
        assert self.client.get("/dashboard-plugins/example/plugin_api.py?v=1").status_code == 404
        assert self.client.get("/dashboard-plugins/example/..%2Fplugin_api.py?v=1").status_code in (403, 404)

    def test_text_assets_are_gzipped_only_for_clients_that_accept_it(self):
        body = "export const answer = 42;\n" * 200
        self._write_asset("bundle.js", body)
        self._write_asset("tiny.js", "x")
        url = "/dashboard-plugins/example/bundle.js"

        gz = self.client.get(url, headers={"Accept-Encoding": "gzip"})
        assert gz.status_code == 200
        assert gz.headers["content-encoding"] == "gzip"
        assert "accept-encoding" in gz.headers["vary"].lower()
        assert int(gz.headers["content-length"]) < len(body)
        assert gz.text == body

        plain = self.client.get(url, headers={"Accept-Encoding": "identity"})
        assert "content-encoding" not in plain.headers
        assert plain.text == body
        assert plain.headers["etag"] != gz.headers["etag"]

        revalidated = self.client.get(url, headers={"Accept-Encoding": "gzip", "If-None-Match": gz.headers["etag"]})
        assert revalidated.status_code == 304

        tiny = self.client.get("/dashboard-plugins/example/tiny.js", headers={"Accept-Encoding": "gzip"})
        assert "content-encoding" not in tiny.headers
