"""The bundle's precompressed copies are what a browser that accepts them downloads."""
import gzip

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from hermes_cli import web_server
from hermes_cli.web_server_dashboard import mount_spa

PLAIN = b"export const answer = 42;\n" * 400


@pytest.fixture
def client(tmp_path, monkeypatch):
    assets = tmp_path / "dist" / "assets"
    assets.mkdir(parents=True)
    for name in ("app.js", "app.css"):
        (assets / name).write_bytes(PLAIN)
        # Not real Brotli: the server never looks inside the copy, it only labels it.
        (assets / f"{name}.br").write_bytes(b"brotli copy")
        (assets / f"{name}.gz").write_bytes(gzip.compress(PLAIN))
    (assets / "old.js").write_bytes(PLAIN)
    monkeypatch.setattr(web_server, "WEB_DIST", tmp_path / "dist")
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    app = FastAPI()
    mount_spa(app)
    return TestClient(app)


def _raw(client, path, **headers):
    with client.stream("GET", path, headers=headers) as response:
        return response, b"".join(response.iter_raw())


@pytest.mark.parametrize("path", ["/assets/app.js", "/assets/app.css"])
@pytest.mark.parametrize("accepts, coding", [
    ("gzip, deflate, br, zstd", "br"),
    ("gzip, deflate", "gzip"),
    ("br;q=0, gzip", "gzip"),
    ("identity", None),
])
def test_an_asset_is_sent_in_the_best_coding_the_browser_accepts(client, path, accepts, coding):
    response, body = _raw(client, path, **{"accept-encoding": accepts})
    assert (response.status_code, response.headers.get("content-encoding")) == (200, coding)
    assert body == {"br": b"brotli copy", None: PLAIN}.get(coding, body)
    if coding == "gzip":
        assert gzip.decompress(body) == PLAIN
    assert int(response.headers["content-length"]) == len(body)
    assert response.headers["content-type"].startswith(("text/javascript", "application/javascript", "text/css"))
    assert "immutable" in response.headers["cache-control"]


def test_copies_never_change_what_other_requests_get(client):
    both = {"accept-encoding": "gzip, br"}
    # A shared cache must keep the copies apart.
    for headers in (both, {"accept-encoding": "identity"}):
        assert _raw(client, "/assets/app.js", **headers)[0].headers["vary"] == "Accept-Encoding"
    # A byte range addresses the plain file.
    response, body = _raw(client, "/assets/app.js", range="bytes=0-5", **both)
    assert (response.status_code, body, "content-encoding" in response.headers) == (206, PLAIN[:6], False)
    # A bundle built before copies existed is still served.
    response, body = _raw(client, "/assets/old.js", **both)
    assert (response.status_code, body, "content-encoding" in response.headers) == (200, PLAIN, False)
    # Revalidating a copy answers for that copy.
    etag = _raw(client, "/assets/app.js", **both)[0].headers["etag"]
    assert _raw(client, "/assets/app.js", **both, **{"if-none-match": etag})[0].status_code == 304
    assert _raw(client, "/assets/app.js", **{"accept-encoding": "identity", "if-none-match": etag})[0].status_code == 200
