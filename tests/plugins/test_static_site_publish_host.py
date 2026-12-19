"""The bundled static-site publish host, loaded through real plugin discovery and driven through core's
publication lifecycle against a disposable local static web server serving the configured folder."""

from __future__ import annotations

import functools
import json
import threading
import urllib.error
import urllib.request
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agent import publications
from agent.publications import PublicationError
from agent.publish_host_registry import _registry, get_host


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def _get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, ""


@pytest.fixture
def site(tmp_path, monkeypatch):
    """A static web server over ``site_root`` (the operator's), the plugin enabled and configured."""
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    root = tmp_path / "www"
    root.mkdir()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}/pages/"
    (root / "pages").mkdir()
    (home / "config.yaml").write_text(json.dumps({"plugins": {
        "enabled": ["publish_host/static-site"],
        "entries": {"publish_host/static-site": {"settings": {"site_root": str(root / "pages"), "site_url": url}}},
    }}), encoding="utf-8")
    _registry.reset_for_tests()
    from hermes_cli.plugins import PluginManager

    PluginManager().discover_and_load()
    yield root / "pages", url
    _registry.reset_for_tests()
    httpd.shutdown()
    httpd.server_close()


def test_public_only_lifecycle_through_real_discovery(site, tmp_path):
    root, base = site
    assert get_host("static-site") is not None, "plugin did not register through discovery"
    app = tmp_path / "app"
    app.mkdir()
    page = app / "index.html"
    page.write_text("<h1>v1</h1>", encoding="utf-8")

    menu = publications.view("s1", app)
    assert [(h["name"], h["audiences"]) for h in menu["hosts"]] == [("static-site", ["public"])]
    assert "cannot limit viewers" in menu["hosts"][0]["uploads"]

    for restricted in ("only_me", "named_people", "organization"):
        with pytest.raises(PublicationError, match="cannot restrict"):
            publications.publish("s1", app, host_name="static-site", audience=restricted, viewers=["a@b.test"])
    assert list(root.iterdir()) == [], "a refused audience must copy nothing"

    first = publications.publish("s1", app, host_name="static-site", audience="public")
    assert first["url"].startswith(base) and first["revision"] == "1"
    assert _get(first["url"]) == (200, "<h1>v1</h1>")

    page.write_text("<h1>v2</h1>", encoding="utf-8")
    assert publications.view("s1", app)["changed"] is True
    assert _get(first["url"]) == (200, "<h1>v1</h1>"), "an edit alone must not change the live site"
    second = publications.publish("s1", app, host_name="static-site", audience="public")
    assert (second["url"], second["revision"]) == (first["url"], "2")
    assert _get(first["url"]) == (200, "<h1>v2</h1>")

    # A release whose copy cannot be read back leaves revision 2 serving on the same link.
    page.write_text("<h1>v3</h1>", encoding="utf-8")
    (app / "escape").symlink_to(tmp_path)
    with pytest.raises(PublicationError, match="previous link is unchanged"):
        publications.publish("s1", app, host_name="static-site", audience="public")
    assert _get(first["url"]) == (200, "<h1>v2</h1>")
    (app / "escape").unlink()

    gone = publications.withdraw("s1", app)
    assert gone["state"] == "absent" and _get(first["url"])[0] == 404
    assert page.read_text(encoding="utf-8-sig") == "<h1>v3</h1>", "withdrawal keeps the source"


def test_wrong_site_address_undoes_the_release(site, tmp_path, monkeypatch):
    root, base = site
    host = get_host("static-site")
    app = tmp_path / "app"
    app.mkdir()
    (app / "index.html").write_text("<h1>v1</h1>", encoding="utf-8")
    live = publications.publish("s1", app, host_name="static-site", audience="public")
    (app / "index.html").write_text("<h1>v2</h1>", encoding="utf-8")
    monkeypatch.setattr(host, "_get", {"site_root": str(root), "site_url": base + "elsewhere/"}.get)
    with pytest.raises(PublicationError, match="previous link is unchanged"):
        publications.publish("s1", app, host_name="static-site", audience="public")
    assert _get(live["url"]) == (200, "<h1>v1</h1>")
