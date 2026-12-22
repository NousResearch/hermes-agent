"""Delivery contracts for workflow Channel nodes. No external services."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from hermes_cli.workflows import channels
from hermes_cli.workflows.graph import parse
from hermes_cli.workflows.runner import advance
from hermes_cli.workflows.store import Store
from hermes_constants import get_hermes_home


def workflow(**config):
    return {
        "id": "report",
        "name": "Report",
        "scenario": {
            "version": 1,
            "steps": [
                {"id": "start", "kind": "trigger", "config": {}},
                {"id": "notify", "kind": "channel", "config": config},
            ],
            "edges": [{"source": "start", "sourceHandle": "out", "target": "notify"}],
        },
    }


def test_profile_catalog_and_email_delivery(tmp_path, monkeypatch):
    import smtplib

    home = tmp_path / "owner"
    home.mkdir()
    (home / ".env").write_text(
        "EMAIL_ADDRESS=sender@example.org\nEMAIL_PASSWORD=fixture\n"
        "EMAIL_SMTP_HOST=smtp.example.org\nEMAIL_IMAP_HOST=imap.example.org\n"
    )
    smtp = MagicMock()
    assert {"value": "email", "label": "Email"} in channels.channel_catalog(home)
    assert not any(c["value"] == "email" for c in channels.channel_catalog(tmp_path))
    monkeypatch.setattr(smtplib, "SMTP", lambda *args, **kwargs: smtp)
    store = Store(home)
    store.save(
        workflow(
            platform="email",
            recipient="reader@example.org",
            subject={"path": "inputs.start.title"},
            body={"path": "outputs.start.text"},
        )
    )
    payload = {"title": "Today's summary", "text": "Report\nMEDIA:/private/example"}
    preview = store.admit_test("report", None, payload, None, {})
    advance(home, preview["id"])
    assert store.read(preview["id"])["nodes"]["notify"]["output"] == {
        "platform": "email",
        "sent": False,
    }
    smtp.send_message.assert_not_called()

    run, _ = store.admit("report", payload, "manual")
    advance(home, run["id"])
    advance(home, run["id"])
    node = store.read(run["id"])["nodes"]["notify"]
    assert node["status"] == "done", node
    assert node["output"] == {"platform": "email", "sent": True}
    smtp.send_message.assert_called_once()
    message = smtp.send_message.call_args.args[0]
    assert message["Subject"] == payload["title"]
    assert message["To"] == "reader@example.org"
    assert message.get_payload(decode=True).decode() == payload["text"]


def test_twilio_uses_only_the_configured_profile(tmp_path, monkeypatch):
    import aiohttp
    from urllib.parse import parse_qs

    (tmp_path / ".env").write_text(
        "TWILIO_ACCOUNT_SID=ACfixture\nTWILIO_AUTH_TOKEN=fixture\nTWILIO_PHONE_NUMBER=+12025550111\n"
    )
    session = MagicMock()
    session.__aenter__.return_value = session
    response = session.post.return_value.__aenter__.return_value
    response.status = 201
    response.json = AsyncMock(return_value={"sid": "SMfixture"})
    assert {"value": "sms", "label": "SMS (Twilio)"} in channels.channel_catalog(
        tmp_path
    )
    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kwargs: session)
    store = Store(tmp_path)
    store.save(
        workflow(platform="sms", recipient={"path": "inputs.start.phone"}, body="Ready")
    )
    run, _ = store.admit("report", {"phone": "+12025550123"}, "manual")
    advance(tmp_path, run["id"])
    result = store.read(run["id"])
    assert result["status"] == "completed", result["nodes"]["notify"]
    session.post.assert_called_once()
    form = session.post.call_args.kwargs["data"]()
    assert parse_qs(form.decode()) == {
        "To": ["+12025550123"],
        "From": ["+12025550111"],
        "Body": ["Ready"],
    }


def test_sms_resolves_live_recipient_in_owner_scope_and_rejects_missing_input(
    tmp_path, monkeypatch
):
    from gateway.outbound import send

    store = Store(tmp_path)
    store.save(
        workflow(platform="sms", recipient={"path": "inputs.start.phone"}, body="Ready")
    )
    monkeypatch.setattr(channels, "_configured", lambda: {"sms": "SMS (Twilio)"})
    calls = []

    def deliver(platform, recipient, message, *, subject):
        calls.append((get_hermes_home(), platform, recipient, message, subject))
        return False

    monkeypatch.setattr(send, "send_text", deliver)
    for data in ({}, {"phone": "bad"}, {"phone": "+12025550123"}):
        run, _ = store.admit("report", data, "manual")
        advance(tmp_path, run["id"])
        result = store.read(run["id"])
        assert result["status"] == "failed"
        assert "+12025550123" not in result["nodes"]["notify"]["error"]
    assert calls == [(tmp_path, "sms", "+12025550123", "Ready", None)]
    assert "not confirmed" in result["nodes"]["notify"]["error"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"recipient": "one@example.org,two@example.org"},
        {"subject": "hello\r\nBcc: other@example.org"},
        {"body": {"path": "environment.secret"}},
        {"platform": "sms", "recipient": "+12025550123", "subject": "stale"},
        {"recipient": {"path": "payload.phone", "fallback": "other@example.org"}},
    ],
)
def test_invalid_bindings_are_rejected_on_save(invalid):
    with pytest.raises(ValueError):
        parse(
            workflow(
                **{
                    "platform": "email",
                    "recipient": "user@example.org",
                    "body": "Hi",
                    **invalid,
                }
            )
        )
