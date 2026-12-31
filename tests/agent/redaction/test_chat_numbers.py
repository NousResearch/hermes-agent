"""The phone number in a WhatsApp or Signal session key or address is masked in every log line."""

import logging

import pytest

from agent import redact
from agent.redact import RedactingFormatter, redact_sensitive_text
from gateway.config import Platform
from gateway.session import SessionSource, build_session_key

NUMBER = "48601234567"
MASKED = "4860****4567"
ADDRESS = NUMBER + "@s.whatsapp.net"
OLD_GROUP = f"{NUMBER}-1600000000@g.us"
GROUP = "120363001234567890@g.us"
UUID = "12345678-1234-4789-abcd-123456789012"


def _logged(message, *args, exc_info=None):
    record = logging.LogRecord("gateway.run", logging.INFO, "x.py", 1, message, args, exc_info)
    return RedactingFormatter("%(message)s").format(record)


def _key(platform, chat_id, chat_type="dm", user_id=None, profile=None):
    source = SessionSource(platform=Platform(platform), chat_id=chat_id, chat_type=chat_type, user_id=user_id)
    return build_session_key(source, profile=profile)


@pytest.mark.parametrize(
    "key",
    [
        _key("whatsapp", ADDRESS),
        _key("whatsapp", NUMBER, profile="work"),
        _key("whatsapp_cloud", NUMBER),
        _key("signal", NUMBER),
        _key("signal", "+" + NUMBER),
        _key("whatsapp", GROUP, "group", ADDRESS),
        _key("whatsapp", OLD_GROUP, "group"),
        _key("signal", "group:abcDEF123+/=", "group", NUMBER),
    ],
)
def test_the_number_in_a_session_key_is_masked(key):
    assert NUMBER in key
    line = _logged("Agent cache idle-TTL evict: session=%s (idle=%.0fs), next '%s'.", key, 1234567890, key)
    assert NUMBER not in line
    assert line.count("****4567") == 2
    assert "(idle=1234567890s)" in line


def test_a_key_cut_by_the_caller_and_a_traceback_are_masked():
    key = _key("whatsapp", NUMBER)
    assert "48601234" not in _logged("busy: %s...", key[:-3])
    try:
        raise KeyError(key)
    except KeyError as exc:
        text = _logged("lookup failed", exc_info=(type(exc), exc, exc.__traceback__))
    assert "KeyError" in text and NUMBER not in text


@pytest.mark.parametrize("address", [ADDRESS, f"{NUMBER}:12@s.whatsapp.net", f"false_{ADDRESS}_3EB0A1"])
def test_a_whatsapp_address_is_masked(address):
    line = _logged("delivery status: message=3EB0A1 chat=%s status=read at=1760000000", address)
    assert line == f"delivery status: message=3EB0A1 chat={address.replace(NUMBER, MASKED)} status=read at=1760000000"


@pytest.mark.parametrize(
    "text",
    [
        "session=" + _key("telegram", "1234567890"),
        "session=" + _key("whatsapp", GROUP, "group"),
        "session=" + _key("signal", UUID),
        f"{_key('signal', UUID)},{_key('telegram', '1234567890')} took 1234567890 ns",
        "message 1760000000 to chat 1234567890",
        "chat=" + GROUP,
    ],
)
def test_other_ids_and_numbers_stay(text):
    assert _logged(text) == text


def test_only_log_lines_change():
    text = f"send to {ADDRESS} ({_key('whatsapp', NUMBER)})"
    assert redact_sensitive_text(text, force=True) == text


def test_the_redaction_setting_is_followed(monkeypatch):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", False)
    assert NUMBER in _logged("session=%s", _key("whatsapp", NUMBER))
