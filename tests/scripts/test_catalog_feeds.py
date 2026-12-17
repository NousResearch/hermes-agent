"""The docs catalog feeds are mirrored to R2 whole, as JSON, under api/, or not at all."""
import json

import pytest

from scripts.releases import catalog_feeds, r2


@pytest.fixture
def uploads(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_R2_ACCOUNT_ID", "acct")
    monkeypatch.setenv("CLOUDFLARE_R2_ACCESS_KEY_ID", "id")
    monkeypatch.setenv("CLOUDFLARE_R2_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("CLOUDFLARE_R2_BUCKET", "bucket")
    monkeypatch.delenv("R2_DISPOSABLE_RUN", raising=False)
    calls = []
    monkeypatch.setattr(r2, "put_object", lambda creds, base, bucket, key, payload, now, content_type:
                        calls.append((key, open(payload, encoding="utf-8").read(), content_type)))
    return calls


def write_feeds(directory, **overrides):
    for name in catalog_feeds.FEEDS:
        (directory / name).write_text(overrides.get(name, json.dumps({"feed": name})), encoding="utf-8")


def test_both_feeds_are_uploaded_as_json_under_the_catalog_prefix(tmp_path, uploads):
    write_feeds(tmp_path)
    keys = catalog_feeds.publish(tmp_path)
    assert keys == ["api/model-catalog.json", "api/plugin-catalog.json"]
    assert [(key, json.loads(body)["feed"], kind) for key, body, kind in uploads] == [
        ("api/model-catalog.json", "model-catalog.json", "application/json"),
        ("api/plugin-catalog.json", "plugin-catalog.json", "application/json"),
    ]


@pytest.mark.parametrize("broken", ["missing", "truncated"])
def test_a_broken_feed_uploads_neither(tmp_path, uploads, broken):
    write_feeds(tmp_path, **{"plugin-catalog.json": '{"plugins": ['})
    if broken == "missing":
        (tmp_path / "plugin-catalog.json").unlink()
    with pytest.raises((FileNotFoundError, json.JSONDecodeError)):
        catalog_feeds.publish(tmp_path)
    assert uploads == []
