"""Invariant: every rough token estimate in the tree derives from ``estimate_tokens_rough`` /
``CHARS_PER_TOKEN`` in ``agent/model_metadata.py``, so the ``/context`` breakdown's static
categories, the conversation slice and native-compaction retention agree on non-Latin text.
"""

from agent.compaction.ui.display import _bytes_to_tokens, _chars_to_tokens
from agent.model_metadata import CHARS_PER_TOKEN, estimate_tokens_rough
from agent.compaction.modes.native import _approx_tokens


CYRILLIC = "Привет мир, это проверка оценки токенов. " * 40
CJK = "これは日本語のテキストです。" * 40


def test_breakdown_and_retention_use_the_canonical_estimator():
    for text in (CYRILLIC, CJK, "plain ascii text " * 40):
        canonical = estimate_tokens_rough(text)
        assert _chars_to_tokens(text) == canonical
        assert _approx_tokens(text) == canonical
    # The old chars//4 shape under-counted these by ~2x; the canonical must not.
    assert _chars_to_tokens(CYRILLIC) > (len(CYRILLIC) + 3) // 4 * 1.5
    # CJK is calibrated at ~0.6 tokens/char (o200k/GLM/Qwen-family Chinese runs
    # ~1.6-1.7 chars/token, #104806): still ~2.4x the ASCII 4-chars/token cost,
    # but no longer charged the legacy 1.0/char that fired early compaction.
    assert _chars_to_tokens(CJK) > (len(CJK) + 3) // 4 * 2


def test_byte_and_ratio_consumers_share_one_constant():
    from agent.compaction.context_compressor import _CHARS_PER_TOKEN as compressor_ratio
    from tools.results import _CHARS_PER_TOKEN as budget_ratio
    from speech.transcription.command import _PROMPT_CHARS_PER_TOKEN as whisper_ratio

    assert compressor_ratio is budget_ratio is whisper_ratio is CHARS_PER_TOKEN
    assert _bytes_to_tokens(CHARS_PER_TOKEN * 10) == 10
    assert _bytes_to_tokens(None) is None
