"""POST /api/webhooks/preview-filters dry-runs route filters through the gateway's own matcher.

A thread reply and a message with no author fail for distinct reasons, the matching root message
passes, nothing is stored, no script runs, and sample values are never echoed back. Saved filters
are validated, survive edits that omit them, and the list exposes only their count.
"""

import pytest

# "Root Slack messages by one author" as the Desktop Slack preset builds it.
ROOT_BY_AUTHOR = [
    {"field": "payload.event.type", "equals": "message"},
    {"field": "payload.event.user", "equals": "U_SAMPLE_AUTHOR"},
    {"field": "payload.event.thread_ts", "exists": False},
    {"field": "payload.event.channel", "regex": "^C"},
]


def _slack(**event):
    return {"type": "event_callback", "event": {"type": "message", "channel": "C_SAMPLE", "text": "secret-text", **event}}


@pytest.fixture
def client(_isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")
    from hermes_cli.config import load_config, save_config
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    cfg = load_config()
    cfg.setdefault("platforms", {})["webhook"] = {"enabled": True, "extra": {"host": "127.0.0.1", "port": 8644}}
    save_config(cfg)
    c = TestClient(app)
    c.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
    return c


def test_slack_root_author_preview_reasons_are_distinct_and_match_the_gateway(client):
    from gateway.platforms.webhook_filters import WebhookRouteProcessor

    samples = {
        "root": _slack(user="U_SAMPLE_AUTHOR", ts="1.0"),
        "reply": _slack(user="U_SAMPLE_AUTHOR", ts="2.0", thread_ts="1.0"),
        "no_author": _slack(ts="3.0"),
    }
    verdicts = {}
    for name, sample in samples.items():
        r = client.post("/api/webhooks/preview-filters", json={"filters": ROOT_BY_AUTHOR, "sample": sample})
        assert r.status_code == 200
        body = r.json()
        # Preview verdict equals the live route verdict for the same payload.
        assert body["matched"] is WebhookRouteProcessor().route_filters_match({"filters": ROOT_BY_AUTHOR}, sample, "", {})
        assert "secret-text" not in r.text and "C_SAMPLE" not in r.text
        verdicts[name] = {(x["field"], x["reason"]) for x in body["results"] if not x["matched"]}

    assert verdicts["root"] == set()
    assert verdicts["reply"] == {("payload.event.thread_ts", "field_present")}
    assert verdicts["no_author"] == {("payload.event.user", "missing_field")}


def test_preview_is_side_effect_free(client, tmp_path):
    from hermes_constants import get_hermes_home
    from hermes_cli.webhook import _load_subscriptions

    for malformed in ({"sample": _slack()}, {"filters": ["private-filter"], "sample": _slack()}):
        invalid = client.post("/api/webhooks/preview-filters", json=malformed)
        assert invalid.status_code == 422
        assert "secret-text" not in invalid.text and "private-filter" not in invalid.text

    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    marker = tmp_path / "ran"
    (scripts / "f.py").write_text(f"open({str(marker)!r}, 'w').write('x')\n", encoding="utf-8")
    listed = get_hermes_home() / "allow.txt"
    listed.write_text("U_SAMPLE_AUTHOR\n", encoding="utf-8")

    r = client.post(
        "/api/webhooks/preview-filters",
        json={
            "filters": [{"field": "payload.event.user", "in_file": str(listed)}, {"any": [{"field": "x", "in_file": str(listed)}]}],
            "sample": _slack(user="U_SAMPLE_AUTHOR"),
            "script": "f.py",
        },
    )
    assert r.status_code == 200
    assert [x["reason"] for x in r.json()["results"]] == ["not_previewable", "not_previewable"]
    assert not marker.exists()
    assert _load_subscriptions() == {}


def test_saved_filters_are_validated_kept_through_edits_and_listed_as_a_count(client):
    from hermes_cli.webhook import _load_subscriptions

    header_filter = [{"field": "headers.Authorization", "equals": "private-token"}]
    for bad in ([{"field": "payload.x", "regex": "a{4294967296}"}], [{"field": "payload.x", "regex": "("}], [{"field": "payload.x"}], [{"field": "", "equals": "a"}],
                [{"field": "payload.x", "equals": "a", "contains": "b"}], [{"any": []}], [{"field": "payload.x", "missing": False}]):
        r = client.post("/api/webhooks", json={"name": "bad", "filters": bad})
        assert r.status_code == 400, bad
    assert "bad" not in _load_subscriptions()

    assert client.post("/api/webhooks/filtered", json={"name": "slack", "filters": header_filter}).status_code == 200
    assert client.post("/api/webhooks", json={"name": "slack", "prompt": "edited"}).status_code == 200
    assert _load_subscriptions()["slack"]["filters"] == header_filter

    listed = client.get("/api/webhooks")
    assert listed.json()["subscriptions"][0]["filter_count"] == 1
    assert "private-token" not in listed.text and "Authorization" not in listed.text

    assert client.post("/api/webhooks", json={"name": "slack", "filters": []}).status_code == 200
    assert "filters" not in _load_subscriptions()["slack"]


def test_preview_verdict_equals_gateway_verdict_over_a_corpus(client):
    """Every valid spec x sample: preview ``matched`` is what the gateway decides, with the event type
    the gateway infers; headers-only leaves are reported not_previewable instead of a fake miss."""
    from gateway.platforms.webhook_filters import WebhookRouteProcessor, filter_spec_error, infer_event_type

    leaves = [
        {"field": "event", "equals": "event_callback"},
        {"field": "payload.event.user", "not_equals": "U_SAMPLE_AUTHOR"},
        {"field": "payload.event.channel", "contains": "SAMPLE"},
        {"field": "payload.event.user", "in": ["U_SAMPLE_AUTHOR", "U2"]},
        {"field": "payload.event.ts", "regex": "^1\\."},
        {"field": "payload.event.thread_ts", "exists": True},
        {"field": "payload.event.thread_ts", "missing": True},
    ]
    for operand in ([], {}):
        spec = {"field": "payload.x", "contains": operand}
        response = client.post("/api/webhooks/preview-filters", json={"filters": [spec], "sample": {"x": {}}})
        assert response.json()["results"][0]["reason"] == "value_mismatch"
    specs = [*([leaf] for leaf in leaves), [{"any": leaves[:2]}], [{"not": leaves[5]}], [{"all": [leaves[0], {"not": leaves[1]}]}]]
    samples = [_slack(user="U_SAMPLE_AUTHOR", ts="1.0"), _slack(user="U2", ts="2.0", thread_ts="1.0"), _slack(ts="3.0")]
    gateway = WebhookRouteProcessor()
    for filters in specs:
        assert filter_spec_error(filters[0]) is None
        for sample in samples:
            body = client.post("/api/webhooks/preview-filters", json={"filters": filters, "sample": sample}).json()
            expected = gateway.route_filters_match({"filters": filters}, sample, infer_event_type({}, sample), {})
            assert body["matched"] is expected, (filters, sample)

    for rule in ({"field": "headers.X-Team", "equals": "a"}, {"field": "..headers.X-Team", "missing": True}):
        r = client.post("/api/webhooks/preview-filters", json={"filters": [rule], "sample": samples[0]})
        assert [x["reason"] for x in r.json()["results"]] == ["not_previewable"]
