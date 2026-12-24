"""The CSS rewrite route must confine file checks to the mounted bundle."""
import asyncio
import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.requests import Request

from hermes_cli import web_server
from hermes_cli.web_server_dashboard import mount_spa


@pytest.mark.require_symlinks
def test_css_rejects_external_link_before_regular_file_check(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    outside = tmp_path / "other.css"
    outside.write_bytes(b"body{}")
    link = dist / "assets" / "theme.css"
    link.symlink_to(outside)
    monkeypatch.setattr(web_server, "WEB_DIST", dist)
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    app = FastAPI()
    mount_spa(app)
    is_file = Path.is_file

    def confined_is_file(path, *args, **kwargs):
        assert path not in (link, outside)
        return is_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", confined_is_file)
    assert TestClient(app).get("/assets/theme.css").status_code == 404


def _mounted_dist(tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "assets" / "theme.css").write_text("body{}", encoding="utf-8")
    (tmp_path / "other.css").write_text("secret{}", encoding="utf-8")
    monkeypatch.setattr(web_server, "WEB_DIST", dist)
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    app = FastAPI()
    mount_spa(app)
    return dist, app


@pytest.mark.platforms("any")
def test_css_refuses_escaping_name_before_touching_the_filesystem(tmp_path, monkeypatch):
    # Called past the router: on Windows the route itself admits ``\``, a separator there.
    dist, app = _mounted_dist(tmp_path, monkeypatch)
    endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/assets/{filename}.css")
    resolved = []
    resolve = Path.resolve

    def recording_resolve(path, *args, **kwargs):
        resolved.append(os.path.normpath(os.path.abspath(path)))
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", recording_resolve)
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    response = asyncio.run(endpoint(filename=os.path.join("..", "..", "other"), request=request))
    assert response.status_code == 404
    assert all(p == str(dist) or p.startswith(str(dist) + os.sep) for p in resolved), resolved


def test_css_still_serves_bundle_files(tmp_path, monkeypatch):
    _dist, app = _mounted_dist(tmp_path, monkeypatch)
    response = TestClient(app).get("/assets/theme.css")
    assert response.status_code == 200
    assert response.text == "body{}"
