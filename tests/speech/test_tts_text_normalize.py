from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter
from speech.synthesis.text_normalize import prepare_spoken_text


class _DummyAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="test"), Platform.TELEGRAM)

    async def connect(self):
        return True

    async def disconnect(self):
        pass

    async def send(self, chat_id, content, **kwargs):
        raise AssertionError("not used")

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


def test_prepare_spoken_text_expands_celsius_and_weather_units():
    raw = """## Christchurch today\n\n- **Now:** about **14°C**, feels like **14°C**\n- **Wind:** 9 km/h\n- **Rain:** 1.3 mm\n- **Range:** 11\u201317°C\n"""

    spoken = prepare_spoken_text(raw)

    assert "##" not in spoken
    assert "**" not in spoken
    assert "14 degrees Celsius" in spoken
    assert "11 to 17 degrees Celsius" in spoken
    assert "9 kilometres per hour" in spoken
    assert "1.3 millimetres" in spoken
    assert "°C" not in spoken
    assert "km/h" not in spoken


def test_prepare_spoken_text_polish_edge_cases():
    # Heading folds into the next sentence as a lead-in, not a bare label.
    assert prepare_spoken_text("## Weather\nIt will be sunny") == "Weather, It will be sunny."
    # Bare degree unit (no leading number) still expands.
    assert "degrees Celsius" in prepare_spoken_text("measured in °C")
    # Trailing comma is not swallowed into the amount.
    assert "300 US dollars" in prepare_spoken_text("US$300, next")
    # Real numeric rates expand, but and/or, N/A, IDs and dates are left intact.
    assert "5 dollars per month" in prepare_spoken_text("$5/month")
    assert "and/or" in prepare_spoken_text("choose and/or option")
    assert "N/A" in prepare_spoken_text("status N/A here")
    assert "2026/06/02" in prepare_spoken_text("due 2026/06/02 ok")


def test_prepare_spoken_text_strips_media_file_links():
    # "Open inference-server-shopping-list.xlsx" style tokens must never reach
    # the voice: hyphenated slugs + odd extensions make TTS loop ("eeeeee").
    raw = "The files are below.\nMEDIA:/Users/ricardo.mendes/Documents/inference-server-shopping-list.xlsx\nBye."
    spoken = prepare_spoken_text(raw)
    assert "MEDIA" not in spoken
    assert "shopping-list" not in spoken
    assert "xlsx" not in spoken
    assert "below" in spoken
    assert "Bye" in spoken


def test_prepare_spoken_text_keeps_sentence_break_after_inline_media_link():
    spoken = prepare_spoken_text("See MEDIA:/tmp/report-2026-q3.xlsx. Then reply.")
    assert "report" not in spoken
    assert spoken == "See. Then reply."


def test_prepare_spoken_text_closes_trailing_colons():
    # "the regex list:" + a now-removed raw token would leave the voice hanging
    # on an open colon-pause (the "aaaa" stutter). Close it with a period.
    spoken = prepare_spoken_text("Here is the list:\nMEDIA:/tmp/x.py\nMore text")
    assert "list:" not in spoken
    assert "list." in spoken


def test_prepare_spoken_text_closes_colon_on_single_line():
    # Multi-line text gets colons closed per line; single-line text reaches the
    # end-of-text rule instead.
    assert prepare_spoken_text("Here is the list:") == "Here is the list."
    # ...but a digit-preceded colon is a ratio and must stay intact.
    assert prepare_spoken_text("Final score 3:2") == "Final score 3:2"


def test_prepare_spoken_text_expands_units_in_chinese_for_chinese_text():
    # The English unit words would leak spoken English into a Chinese voice, so
    # Chinese text gets its units expanded in Chinese, in the text's own script.
    traditional = (
        "\u53f0\u5317\u4eca\u5929\uff1a\u6c23\u6eab 24\u00b0C\uff0c\u6fd5\u5ea6 80%\uff0c"
        "\u98a8\u901f 15 km/h\uff0c\u6c23\u58d3 1013 hPa\uff0c\u964d\u96e8 12 mm\uff0c"
        "\u98a8\u5411 3 m/s\uff0c\u9ad4\u611f 72\u00b0F"
    )
    spoken = prepare_spoken_text(traditional)

    for english_word in ("degrees", "percent", "km/h"):
        assert english_word not in spoken, english_word
    # 24\u5ea6, \u767e\u5206\u4e4b80, 15 \u6bcf\u5c0f\u6642\u516c\u91cc, 1013 \u767e\u5e15,
    # 12 \u516c\u91d0, 3 \u6bcf\u79d2\u516c\u5c3a, 72\u83ef\u6c0f\u5ea6
    for word in ("24\u5ea6", "\u767e\u5206\u4e4b80", "15 \u6bcf\u5c0f\u6642\u516c\u91cc", "1013 \u767e\u5e15",
                 "12 \u516c\u91d0", "3 \u6bcf\u79d2\u516c\u5c3a", "72\u83ef\u6c0f\u5ea6"):
        assert word in spoken, word


def test_prepare_spoken_text_chinese_units_follow_the_text_script():
    simplified = (
        "\u5317\u4eac\u4eca\u5929\uff1a\u6c14\u6e29 24\u00b0C\uff0c\u6e7f\u5ea6 80%\uff0c"
        "\u98ce\u901f 15 km/h\uff0c\u6c14\u538b 1013 hPa\uff0c\u964d\u96e8 12 mm"
    )
    spoken = prepare_spoken_text(simplified)

    # 24\u5ea6, \u767e\u5206\u4e4b80, 15 \u6bcf\u5c0f\u65f6\u516c\u91cc, 1013 \u767e\u5e15, 12\u6beb\u7c73
    for word in ("24\u5ea6", "\u767e\u5206\u4e4b80", "15 \u6bcf\u5c0f\u65f6\u516c\u91cc", "1013 \u767e\u5e15",
                 "12 \u6beb\u7c73"):
        assert word in spoken, word
    # No Traditional-only glyphs in the spoken units.
    assert "\u6642" not in spoken and "\u91d0" not in spoken and "\u83ef" not in spoken


def test_prepare_spoken_text_keeps_japanese_on_the_english_unit_words():
    # Kanji alone must not route Japanese (kanji plus kana) into the Chinese units.
    spoken = prepare_spoken_text("\u672c\u65e5\u306e\u6c17\u6e29\u306f 24\u00b0C \u3001\u6e7f\u5ea6\u306f 80% \u3067\u3059")

    assert "24 degrees Celsius" in spoken and "80 percent" in spoken
    assert "\u767e\u5206\u4e4b" not in spoken
