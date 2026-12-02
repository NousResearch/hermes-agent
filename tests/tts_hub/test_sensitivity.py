"""Sensitive-text detection: conservative rules, category names only."""

import pytest

from tts_hub.sensitivity import judge_text


POSITIVE_CASES = [
    ("api_key", "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890"),
    ("op_uri", "パスワードは op://Personal/xxx/credential に入っています"),
    ("email", "連絡先は taro@example.com です"),
    ("private_key", "-----BEGIN PRIVATE KEY-----\nMIIEvQ\n-----END PRIVATE KEY-----"),
    ("env_file", ".env を見てください"),
    ("keyword_assignment", "password: hunter2 です"),
    ("keyword_assignment", "api_token = ghp_abcdef1234567890"),
    (
        "bearer",
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.abc",
    ),
    ("aws_key", "AKIAIOSFODNN7EXAMPLE を使ってください"),
    ("slack_token", "xoxb-abcdefghijklmnopqrstuvwx"),
    ("phone", "電話は 090-1234-5678 まで"),
    ("postal_address", "〒160-0022 東京都新宿区新宿1-2-3 にお送りください"),
]

NEGATIVE_CASES = [
    ("plain_ja", "ビルドが完了しました。テストは12件成功しました。"),
    ("version_number", "バージョン 1.3.0 をリリースしました。"),
    ("common_words", "パスワードポリシーについてのドキュメントを読みました。"),
    ("time", "13時30分に開始します。"),
]


class TestSensitiveDetection:
    @pytest.mark.parametrize(
        "category,text", POSITIVE_CASES, ids=[c for c, _ in POSITIVE_CASES]
    )
    def test_positive(self, category, text):
        verdict = judge_text(text)
        assert verdict.sensitive, f"{category} should be sensitive: {verdict.reasons}"
        assert category in verdict.reasons

    @pytest.mark.parametrize(
        "category,text", NEGATIVE_CASES, ids=[c for c, _ in NEGATIVE_CASES]
    )
    def test_negative(self, category, text):
        verdict = judge_text(text)
        assert not verdict.sensitive, (
            f"{category} must not be sensitive: {verdict.reasons}"
        )

    def test_reasons_carry_no_text_body(self):
        verdict = judge_text("連絡先は taro@example.com です")
        assert all("taro" not in r and "example.com" not in r for r in verdict.reasons)

    def test_manual_flag(self):
        verdict = judge_text("無害な文です", manual_sensitive=True)
        assert verdict.sensitive
        assert "manual" in verdict.reasons

    def test_empty_text(self):
        assert not judge_text("").sensitive
