"""JSON-array webhook bodies (e.g. Alertmanager-style lists) must not 500 on filtered or scripted routes."""

from gateway.platforms.webhook_filters import WebhookRouteProcessor

ALERTS = [
    {"status": "firing", "labels": {"alertname": "HostDown"}},
    {"status": "resolved"},
]


def test_filter_field_resolves_into_a_list_payload():
    proc = WebhookRouteProcessor()
    assert (
        proc.resolve_filter_field("payload.0.status", ALERTS, "unknown", {}) == "firing"
    )
    assert (
        proc.resolve_filter_field("payload.1.status", ALERTS, "unknown", {})
        == "resolved"
    )


def test_route_filters_on_a_list_payload_match_without_raising():
    proc = WebhookRouteProcessor()
    route = {"filters": [{"field": "payload.0.labels.alertname", "equals": "HostDown"}]}
    assert proc.route_filters_match(route, ALERTS, "unknown", {}) is True
    route = {"filters": [{"field": "payload.0.labels.alertname", "equals": "Other"}]}
    assert proc.route_filters_match(route, ALERTS, "unknown", {}) is False


def test_plain_text_script_output_on_a_list_payload_wraps_the_body():
    from hermes_constants import get_hermes_home

    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    script = scripts / "summarize.py"
    script.write_text(
        "import json, sys\nprint(f'{len(json.load(sys.stdin))} alerts')\n",
        encoding="utf-8",
    )

    accepted, transformed = WebhookRouteProcessor().run_route_script(
        str(script), ALERTS
    )

    assert accepted is True
    assert transformed == {"payload": ALERTS, "script_output": "2 alerts"}
