"""Tap-to-copy wrapping: data tokens become inline code before either send path formats them."""

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from plugins.platforms.telegram.copy_tokens import monospace_tokens
from tests.fakes.platforms.telegram_standin import mdv2_error


@pytest.fixture()
def adapter() -> TelegramAdapter:
    return TelegramAdapter(PlatformConfig(enabled=True, token="123:abc"))


@pytest.mark.parametrize(
    ("markdown", "expected"),
    [
        ("مانده: 2,787,100,000 ریال", "مانده: `2,787,100,000` ریال"),
        ("مانده 2787100000 ریال", "مانده `2787100000` ریال"),
        # The document name is one token: its year/serial halves never wrap separately.
        ("فاکتور ACC-SINV-2026-00529 ثبت شد", "فاکتور `ACC-SINV-2026-00529` ثبت شد"),
        ("پرداخت ACC-PAY-2026-00012", "پرداخت `ACC-PAY-2026-00012`"),
        ("تاریخ 2026-11-26 و 1405/09/05", "تاریخ `2026-11-26` و `1405/09/05`"),
        ("کارت 6037 9977 1234 5678", "کارت `6037 9977 1234 5678`"),
        ("موبایل +989121234567", "موبایل `+989121234567`"),
    ],
)
def test_data_tokens_become_code(markdown, expected):
    assert monospace_tokens(markdown) == expected


@pytest.mark.parametrize(
    "markdown",
    [
        "سه فاکتور و 2026 سال",  # small numbers and a bare year are prose, not data
        "مبلغ ۲,۷۸۷,۱۰۰,۰۰۰ ریال",  # Persian-Indic digits stay in prose
        "`ACC-SINV-2026-00529` از قبل کد است",
        "```\n2787100000\nACC-SINV-2026-00529\n```",
        "https://example.com/invoice/2787100000",
        '<a href="https://example.com/2787100000">لینک</a>',
        "قیمت $x=2787100000$ است",  # inside a math span
    ],
)
def test_non_data_text_is_left_alone(markdown):
    assert monospace_tokens(markdown) == markdown


def test_wrap_is_idempotent():
    once = monospace_tokens("مانده 2787100000 ریال")
    assert monospace_tokens(once) == once


def test_env_switch_disables_the_pass(monkeypatch):
    monkeypatch.setenv("TELEGRAM_COPY_TOKENS", "0")
    assert monospace_tokens("مانده 2787100000 ریال") == "مانده 2787100000 ریال"


def test_markdown_v2_keeps_the_span_unescaped(adapter):
    """The wrap has to happen before MarkdownV2 conversion, or the backticks escape to literal text."""
    out = adapter.format_message("مانده: 2,787,100,000 ریال")
    assert "`2,787,100,000`" in out
    assert "\\`" not in out
    assert mdv2_error(out) is None


def test_rich_payload_carries_the_span(adapter):
    payload = adapter._rich_message_payload("مانده: 2,787,100,000 ریال")
    assert "`2,787,100,000`" in payload["markdown"]
    assert "\\`" not in payload["markdown"]