"""Allocate the summarizer's aggregate character budget across turns before sampling."""

from __future__ import annotations

from typing import Any, Sequence

from agent.context_compressor_typed_input import TYPED_TURNS_POINTER, typed_summary_messages
from agent.conversation_compression_scaffolding import is_user_role_scaffolding


def water_fill_cap(lengths: Sequence[int], budget: int) -> int:
    """Largest uniform per-record cap ``W`` such that ``sum(min(L, W)) <= budget``."""
    if budget <= 0 or not lengths:
        return 0
    remaining = budget
    count = len(lengths)
    for i, length in enumerate(sorted(lengths)):
        left = count - i
        share = remaining // left
        if length <= share:
            remaining -= length
        else:
            return share
    return max(lengths)


def _cap_records_to_budget(compressor: Any, raw_records: list[str], max_chars: int) -> list[str]:
    """Single-pass per-record water-filling inside ``max_chars`` with a per-record floor.

    When the whole window fits, every record passes through untouched. When it exceeds
    ``max_chars``, water-filling absorbs excess in the longest records first so short and
    medium records keep their full middles; when even the per-record floor (``_CONTENT_MAX``)
    exceeds ``max_chars``, capping stops at the floor so downstream sampling (lean) or
    head/tail bounding (legacy) drops whole records rather than shredding every record.
    """
    if not raw_records:
        return raw_records
    separators = 2 * max(len(raw_records) - 1, 0)
    if sum(map(len, raw_records)) + separators <= max_chars:
        return raw_records
    floor = min(max(compressor._CONTENT_MAX, 1), max_chars)
    cap = max(water_fill_cap([len(r) for r in raw_records], max_chars - separators), floor)
    return [
        compressor._bound_oversized_record(r, cap) if len(r) > cap else r
        for r in raw_records
    ]


def prepare_summary_input(
    compressor: Any, turns: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """Spend the aggregate budget via water-filling before sampling; serialize turns once."""
    raw_records = compressor._serialize_records_for_summary(turns, clip=False)
    input_chars = sum(map(len, raw_records))
    separators = 2 * max(len(raw_records) - 1, 0)
    records = _cap_records_to_budget(compressor, raw_records, compressor._SUMMARY_INPUT_MAX_CHARS)
    clipped_chars = input_chars - sum(map(len, records))
    if getattr(compressor, "tail_mode", "lean") == "lean":
        slices: list = []
        _, coverage = compressor._sample_summary_records(records, slices)
        # Preserve the existing display-character convention: inserted markers occupy
        # input space, while the original record lengths include pre-sampling water-fill clips.
        coverage["input_chars"] = input_chars
        coverage["omitted_chars"] += clipped_chars
        compressor._record_summary_input_coverage(coverage)
        typed_turns = typed_summary_messages(
            turns, raw_records, slices,
            lambda m: compressor._is_real_user_turn(m) and not is_user_role_scaffolding(m),
            lambda args: compressor._render_tool_args_for_summary(args, clip=False),
        )
        return TYPED_TURNS_POINTER, typed_turns
    joined = "\n\n".join(records)
    content = compressor._bound_summary_input(joined)
    telemetry = getattr(compressor, "_active_compression_telemetry", None)
    if isinstance(telemetry, dict):
        if len(content) == len(joined):
            sampled_chars = sum(map(len, records))
        else:
            sampled_chars = min(max(len(content) - separators, 0), input_chars)
        telemetry.update({
            "summary_input_chars": input_chars,
            "summary_input_sampled_chars": sampled_chars,
            "summary_input_omitted_chars": input_chars - sampled_chars,
        })
    return content, []
