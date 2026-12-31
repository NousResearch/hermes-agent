"""Context-overhead doctor check: how much of the model's window the always-on prompt eats.

The static prompt (system prompt + tool schemas + memory + skills index) is re-sent on
every turn, so once it takes a large share of the window the session compacts early and
every turn pays a large prefill. The sizes come from the same offline inspection agent
``hermes prompt-size`` builds (``hermes_cli.prompt_size``), so doctor and the CLI agree.
"""

from __future__ import annotations

from typing import Any

from hermes_cli.doctor_report import Finding, check_info, check_ok, check_warn, doctor_check

# Warn above this share of the model's context window. Half is the point where compaction
# starts from an already half-full prompt and the remaining working room is mostly gone.
STATIC_OVERHEAD_WARN_SHARE = 0.5


def static_overhead_verdict(budget: dict[str, Any]) -> dict[str, Any]:
    """Pure verdict over ``prompt_size.context_budget`` output.

    ``share`` is the static overhead's fraction of the window, or None when the window is
    unknown (never a warning: an unknown denominator proves nothing).
    """
    context_length = int(budget.get("context_length") or 0)
    static_tokens = int(budget.get("static_tokens") or 0)
    share = static_tokens / context_length if context_length else None
    return {
        "warn": share is not None and share > STATIC_OVERHEAD_WARN_SHARE,
        "share": share,
        "static_tokens": static_tokens,
        "context_length": context_length,
        "top": list(budget.get("top_contributors") or []),
    }


@doctor_check(on_error="Context overhead", detail="(could not measure: {e})")
def _check_context_overhead(should_fix: bool, f: Finding) -> None:
    from hermes_cli.prompt_size import compute_prompt_breakdown

    verdict = static_overhead_verdict(compute_prompt_breakdown("cli")["context"])
    static = verdict["static_tokens"]
    if verdict["context_length"] == 0:
        check_ok(f"Static prompt overhead ~{static:,} tokens",
                 "(context window unknown; set model.context_length to see the share)")
        return
    length, share = verdict["context_length"], verdict["share"] or 0.0
    if verdict["warn"]:
        check_warn(f"Static prompt overhead ~{static:,} tokens", f"({share:.0%} of a {length:,}-token window)")
        for contributor in verdict["top"]:
            check_info(f"{contributor.get('label')}: ~{int(contributor.get('tokens') or 0):,} tokens")
        check_info("See `hermes prompt-size` for what to trim and `hermes skills list` for installed skills")
        f.manual_issues.append(
            f"Context overhead: the always-on prompt takes {share:.0%} of the {length:,}-token window; "
            "run `hermes prompt-size` to see what to trim")
    else:
        check_ok(f"Static prompt overhead ~{static:,} tokens", f"({share:.0%} of a {length:,}-token window)")
