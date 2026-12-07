"""How many server tokens one rough-estimator token is worth on the current route.

The rough estimator prices text at ~4 chars/token. A local tokenizer can count about twice as densely
(Qwen), so a compaction tail sized in rough tokens keeps ~2x what it means to in the server's units: the
compacted request stays near the window, the next tool result overflows it, and recovery gives up with
"cannot compress further" while the server is quoting a prompt twice the logged size (#62605).

The ratio is measured per request, never guessed: the provider's own prompt count for a request (a
response's ``usage.prompt_tokens`` or the count an overflow error quotes) against the estimate request
assembly made of that same request on its route (``AssembledRequest.sent_request_tokens``: replayed
signed thinking at its billed size, stale reasoning only where the route replays it, tool schemas,
images at the per-image price). Any other view of the request (the generic transcript estimate) leaves
out content the provider does count, and that gap would read as tokenizer density and cut the tail of
every Anthropic thinking session by half. The compressor divides its tail budget by the latest ratio
once it reaches ``_MIN_BUDGETED_DENSITY`` (a cloud tokenizer's milder density keeps today's tail) and
forgets it with the rest of its per-model / per-session usage state.
"""

from __future__ import annotations

import re
from typing import Any, Optional

# The prompt size a server MEASURED, as quoted in its own overflow error (group 1; never the window
# or the output reservation). vLLM's "at least N input tokens" is derived, not measured: no match.
_SERVER_PROMPT_COUNT_PATTERNS = tuple(re.compile(pattern) for pattern in (
    r"n_prompt_tokens['\"]?\s*[:=]\s*(\d+)",  # llama.cpp error body field
    r"(?:request|prompt)\s*\((\d+)\s*tokens?\)\s*exceeds",  # llama.cpp: "request (66983 tokens) exceeds the available..."
    r"\((\d+)\s+(?:tokens\s+)?in (?:the messages|your prompt|the prompt)",  # vLLM / llama-cpp-python split
    r"(\d+)\s*tokens from the input messages",  # SGLang
    r"(?:request has|prompt contains)\s+(\d+)\s*input tokens",  # vLLM V1
    r"messages resulted in\s+(\d+)\s*tokens",  # OpenAI
    r"prompt is too long:\s*(\d+)\s*tokens",  # Anthropic
    r"input token count(?: is|:)?\s*(\d+)",  # Gemini
))


def server_prompt_tokens(error_msg: str) -> Optional[int]:
    """The rejected request's prompt size as the server counted it, or None when the error quotes none."""
    error_lower = error_msg.lower()
    for pattern in _SERVER_PROMPT_COUNT_PATTERNS:
        match = pattern.search(error_lower)
        if match:
            return int(match.group(1))
    return None


# The densest real tokenizers (CJK-heavy text) count about 3x the char/4 estimate. A wider gap is
# content the estimator cannot see (provider-side prompts, image pricing, folded multi-call usage) and
# says nothing about how the transcript's own text is counted, so it must not shrink the tail.
_MAX_TOKENIZER_DENSITY = 3.0

# Below this density the tail is budgeted as if the server counted like the estimator (ratio 1.0, the
# tail main has always kept); at or above it the full measured ratio applies. Only a large gap
# overflows the window after a compaction: real claude-opus-5.5 measured 1.09-1.55 on Nous Portal
# (thinking, tools and 72K-token doc legs) and never overflowed at its old tail, while a 2x-dense
# Qwen-class tokenizer on llama.cpp / vLLM measured 2.03-2.06 and overflowed and auto-reset after
# every compaction (#62605). 1.75 sits near the midpoint, with margin on both sides.
_MIN_BUDGETED_DENSITY = 1.75


def note_server_token_count(compressor: Any, measured: int, estimated: int) -> None:
    """Record the server's count of one request against the rough estimate of the same request.

    Only a markedly denser server tokenizer changes anything: a ratio under ``_MIN_BUDGETED_DENSITY``
    (and an estimate that overcounts, e.g. images priced high) records 1.0, and a gap past any
    tokenizer's density is ignored. Engines without the attribute (plugin context engines) budget in
    their own units and are left alone."""
    if not (hasattr(compressor, "server_token_ratio") and measured > 0 and estimated > 0):
        return
    ratio = measured / estimated
    if ratio <= _MAX_TOKENIZER_DENSITY:
        compressor.server_token_ratio = ratio if ratio >= _MIN_BUDGETED_DENSITY else 1.0
