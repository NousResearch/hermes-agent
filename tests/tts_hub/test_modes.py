"""Speak modes: OFF/MANUAL/AUTO/SUMMARY/REPORT/NOTIFICATION and profile resolution."""

import pytest

from tts_hub.modes import SpeakMode, parse_mode, select_sentences
from tts_hub.config import load_config, profile_config, save_profile


SENTENCES = [
    "作業報告です。",
    "ビルドが完了しました。",
    "テストは12件すべて成功しました。",
    "参考: https://example.com のドキュメントを読んでください。",
]


class TestParseMode:
    def test_all_modes_parse(self):
        for name in ("OFF", "MANUAL", "AUTO", "SUMMARY", "REPORT", "NOTIFICATION"):
            assert parse_mode(name) == SpeakMode[name]

    def test_case_insensitive_and_invalid(self):
        assert parse_mode("auto") == SpeakMode.AUTO
        with pytest.raises(ValueError):
            parse_mode("LOUD")


class TestSelectSentences:
    def test_off_speaks_nothing(self):
        assert select_sentences(SENTENCES, SpeakMode.OFF) == []

    def test_manual_speaks_full_text(self):
        assert select_sentences(SENTENCES, SpeakMode.MANUAL) == SENTENCES

    def test_auto_speaks_full_text(self):
        assert select_sentences(SENTENCES, SpeakMode.AUTO) == SENTENCES

    def test_summary_is_prefix_subset(self):
        out = select_sentences(SENTENCES, SpeakMode.SUMMARY)
        assert out and len(out) < len(SENTENCES)
        assert out[0] == SENTENCES[0]

    def test_report_keeps_report_like_sentences(self):
        out = select_sentences(SENTENCES, SpeakMode.REPORT)
        assert "ビルドが完了しました。" in out
        assert all("ドキュメントを読んで" not in s for s in out)

    def test_notification_keeps_only_alert_like(self):
        out = select_sentences(SENTENCES, SpeakMode.NOTIFICATION)
        alert = select_sentences(
            ["緊急のエラーが発生しました。", "今日は晴れです。"], SpeakMode.NOTIFICATION
        )
        assert "緊急のエラーが発生しました。" in alert
        assert "今日は晴れです。" not in alert
        assert all("参考" not in s for s in out)


class TestProfileModeResolution:
    def test_unknown_profile_gets_default_assignment(self, hub_home):
        cfg = load_config()
        prof = profile_config(cfg, "brand-new-bot")
        assert prof.engine == "edge"
        assert prof.mode == SpeakMode.MANUAL

    def test_registered_profile_overrides(self, hub_home):
        save_profile(
            load_config(),
            "manga-name-director",
            engine="aivis",
            mode="REPORT",
            voice="コハク",
        )
        prof = profile_config(load_config(), "manga-name-director")
        assert prof.engine == "aivis"
        assert prof.mode == SpeakMode.REPORT
        assert prof.voice == "コハク"

    def test_unknown_profile_still_default_after_other_saved(self, hub_home):
        save_profile(load_config(), "manga-name-director", engine="aivis")
        prof = profile_config(load_config(), "someone-else")
        assert prof.engine == "edge"

    def test_persistence_across_config_instances(self, hub_home):
        save_profile(load_config(), "default", voice="ja-JP-KeitaNeural")
        assert profile_config(load_config(), "default").voice == "ja-JP-KeitaNeural"
