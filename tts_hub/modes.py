"""Speak modes and rule-based sentence selection (no LLM summarization).

- OFF: never speak. MANUAL (default): full text, only on explicit invocation.
- AUTO: full text. SUMMARY: leading conclusion + a bounded prefix.
- REPORT / NOTIFICATION: keyword-driven subsets (work reports / alerts).
"""

from __future__ import annotations

import enum
from typing import List

MAX_SUMMARY_SENTENCES = 3

REPORT_KEYWORDS = (
    "完了",
    "成功",
    "失敗",
    "エラー",
    "結果",
    "報告",
    "進捗",
    "修正",
    "対応",
    "テスト",
    "ビルド",
    "マージ",
    "リリース",
    "デプロイ",
    "開始",
    "終了",
    "確認",
)

NOTIFY_KEYWORDS = (
    "緊急",
    "重要",
    "注意",
    "警告",
    "危険",
    "期限",
    "エラー",
    "失敗",
    "障害",
    "至急",
    "必須",
    "停止",
)


class SpeakMode(str, enum.Enum):
    OFF = "OFF"
    MANUAL = "MANUAL"
    AUTO = "AUTO"
    SUMMARY = "SUMMARY"
    REPORT = "REPORT"
    NOTIFICATION = "NOTIFICATION"


def parse_mode(value: str) -> SpeakMode:
    try:
        return SpeakMode(str(value).strip().upper())
    except KeyError:
        raise ValueError(f"unknown speak mode: {value!r}") from None


def _keyword_hit(sentence: str, keywords: tuple) -> bool:
    return any(word in sentence for word in keywords)


def select_sentences(sentences: list[str], mode: SpeakMode) -> list[str]:
    if mode in (SpeakMode.OFF,):
        return []
    if mode in (SpeakMode.MANUAL, SpeakMode.AUTO):
        return list(sentences)
    if mode is SpeakMode.SUMMARY:
        return list(sentences[:MAX_SUMMARY_SENTENCES])
    if mode is SpeakMode.REPORT:
        return [s for s in sentences if _keyword_hit(s, REPORT_KEYWORDS)]
    if mode is SpeakMode.NOTIFICATION:
        return [s for s in sentences if _keyword_hit(s, NOTIFY_KEYWORDS)]
    return list(sentences)
