"""``hermes webhook subscribe --classify`` writes a gate the adapter honours and labels its cost;
criteria without a field to read is refused, so no route sends the whole payload by default."""
from argparse import Namespace

from gateway.platforms.webhook_classify import ClassifierGate, hold_event
from hermes_cli.webhook import _load_subscriptions, webhook_command


def _args(**kwargs):
    base = {"webhook_action": "subscribe", "name": "support", "prompt": "", "events": "", "description": "",
            "skills": "", "deliver": "log", "deliver_chat_id": "", "secret": "", "route_profile": None,
            "payload": "", "script": "", "classify": "", "classify_fields": [], "classify_max_chars": 2000}
    return Namespace(**{**base, **kwargs})


def test_classify_flags_round_trip_and_held_listing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("hermes_cli.webhook._is_webhook_enabled", lambda: True)

    assert webhook_command(_args(classify="The customer is complaining")) == 1
    assert "support" not in _load_subscriptions()

    webhook_command(_args(classify="The customer is complaining", classify_fields=["text"], classify_max_chars=500))
    gate = ClassifierGate.from_route(_load_subscriptions()["support"])
    assert gate == ClassifierGate(criteria="The customer is complaining", fields=("text",), max_chars=500)
    capsys.readouterr()
    webhook_command(_args(webhook_action="list"))
    assert "1 auxiliary model call per event" in capsys.readouterr().out

    hold_event(tmp_path, route_name="support", delivery_id="d-9", event_type="message", reason="provider_error",
               payload={"text": "secret body"})
    webhook_command(_args(webhook_action="held", name=""))
    out = capsys.readouterr().out
    assert "d-9" in out and "provider_error" in out and "secret body" not in out
