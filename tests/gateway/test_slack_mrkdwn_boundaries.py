"""Slack mrkdwn spans get a U+200B pad where Slack would not see a delimiter boundary."""

import pytest

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


@pytest.fixture
def adapter():
    return SlackAdapter(PlatformConfig(enabled=True, token="***"))


@pytest.mark.parametrize("source,expected", [
    # Slack only honours a delimiter that touches whitespace, ASCII punctuation or a
    # string boundary, so a zero-width space is inserted outside it.
    ("これは**太字**です", "これは\u200b*太字*\u200bです"),
    ("**ゼロ**。", "*ゼロ*\u200b。"),
    ("これは*斜体*だ", "これは\u200b_斜体_\u200bだ"),
    ("これは~~取消~~線", "これは\u200b~取消~\u200b線"),
    ("値は`x`です", "値は\u200b`x`\u200bです"),
    ("粗利**+12%**を確保", "粗利\u200b*+12%\u200b*\u200bを確保"),
    ("これは***重要***です", "これは\u200b*_重要_*\u200bです"),
    # Intraword Latin renders literal markers too, so it is padded on purpose.
    ("pre**fix**ed", "pre\u200b*fix*\u200bed"),
    ("API**キー**です", "API\u200b*キー*\u200bです"),
])
def test_emphasis_flush_against_text_is_padded(adapter, source, expected):
    assert adapter.format_message(source) == expected


@pytest.mark.parametrize("source,expected", [
    ("**bold** here", "*bold* here"),
    ("say *hi* now", "say _hi_ now"),
    ("use `x` here", "use `x` here"),
    ("~~gone~~", "~gone~"),
    ("日本語 **太字** です", "日本語 *太字* です"),
    ("***both*** here", "*_both_* here"),
    # An existing U+200B is already a boundary; don't double it.
    ("これは\u200b**太字**\u200bです", "これは\u200b*太字*\u200bです"),
    ("これは\u200b***重要***\u200bです", "これは\u200b*_重要_*\u200bです"),
    # Neighbouring placeholders restore to their own delimiters, which Slack
    # already accepts as a boundary.
    ("`code`**bold**", "`code`*bold*"),
    ("[link](https://example.com)**太字**", "<https://example.com|link>*太字*"),
])
def test_emphasis_already_bounded_is_not_padded(adapter, source, expected):
    assert adapter.format_message(source) == expected
