"""Text shaping: speakable sentences from markdown-ish bot replies."""

from tts_hub.shaping import apply_dictionary, shape_text, split_sentences


class TestShapeText:
    def test_plain_text_becomes_sentences(self):
        out = shape_text("今日は晴れです。明日は雨でしょう。")
        assert out == ["今日は晴れです。", "明日は雨でしょう。"]

    def test_heading_marker_stripped_but_text_kept(self):
        out = shape_text("# 作業報告\n\n完了しました。")
        assert any("作業報告" in s for s in out)
        assert not any("#" in s for s in out)

    def test_code_block_omitted(self):
        out = shape_text("結果です。\n```python\nprint('secret code')\n```\n以上。")
        joined = "".join(out)
        assert "secret code" not in joined
        assert "結果です。" in joined

    def test_url_omitted(self):
        out = shape_text("詳細は https://example.com/report/123 を見てください。")
        assert all("example.com" not in s for s in out)

    def test_file_path_omitted(self):
        out = shape_text(
            "修正したファイル: C:/Users/tk/AppData/Local/hermes/config.yaml です。"
        )
        assert all("AppData" not in s for s in out)

    def test_emoji_removed(self):
        out = shape_text("完了しました 🎉✨ お疲れさまです。")
        assert all(not any(ch in s for ch in "🎉✨") for s in out)

    def test_bullet_list_becomes_sentences(self):
        out = shape_text("- 修正したファイル: shaping.py\n- 追加したテスト: 8 件")
        assert len(out) == 2
        assert out[0].startswith("修正したファイル")

    def test_table_rows_become_sentences(self):
        table = "| 項目 | 結果 |\n|---|---|\n| ビルド | 成功 |\n| テスト | 成功 |"
        out = shape_text(table)
        joined = "".join(out)
        assert "項目" in joined and "ビルド" in joined and "成功" in joined
        assert "|" not in joined

    def test_inline_code_keeps_content_without_ticks(self):
        out = shape_text("`tts_hub` を実行してください。")
        assert out == ["tts_hub を実行してください。"]

    def test_empty_and_whitespace_only(self):
        assert shape_text("") == []
        assert shape_text("   \n\n  ") == []


class TestSplitSentences:
    def test_long_sentence_split_at_comma(self):
        long = "最初の部分です、" + "続く部分がとても長く" * 20 + "ここで終わりです。"
        out = split_sentences([long])
        assert len(out) >= 2
        assert all(len(s) <= 160 for s in out)

    def test_exclamation_and_question_split(self):
        out = split_sentences(["成功しました！本当に？はい。"])
        assert out == ["成功しました！", "本当に？", "はい。"]


class TestDictionary:
    def test_word_reading_replaced(self):
        out = apply_dictionary(["Hermes を起動します。"], {"Hermes": "ヘルメス"})
        assert out == ["ヘルメス を起動します。"]

    def test_longest_match_wins(self):
        out = apply_dictionary(
            ["Edge TTS です。"],
            {"Edge": "エッジ", "Edge TTS": "エッジ ティーティーエス"},
        )
        assert out == ["エッジ ティーティーエス です。"]
