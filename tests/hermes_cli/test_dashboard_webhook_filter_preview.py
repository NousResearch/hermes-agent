"""POST /api/webhooks/preview-filters dry-runs route filters through the gateway's own matcher.

A thread reply and a message with no author fail for distinct reasons, the matching root message
passes, nothing is stored, no script runs, and sample values are never echoed back.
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
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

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
