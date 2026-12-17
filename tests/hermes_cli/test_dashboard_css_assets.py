"""The CSS rewrite route must confine file checks to the mounted bundle."""
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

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
