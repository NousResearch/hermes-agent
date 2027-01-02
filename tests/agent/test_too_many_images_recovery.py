"""Per-request image COUNT ceilings: a count 400 is learned per route and never re-hit.

Port of MiniMax-AI/minimax-code#431; salvage of #104914.
"""

from types import SimpleNamespace

from agent.error_classifier import FailoverReason, classify_api_error
from agent.conversation_loop import _get_continuation_prompt
from agent.image_count_limit import (
    apply_learned_image_count_limit, image_count_limit_from_error, learn_image_count_limit, recover_image_count_rejection,
)
from agent.turn_retry_state import TurnRetryState


class _ApiError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.status_code = 400
        self.body = {"error": {"message": message}}
        self.response = None


def _img(tag):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{tag}"}}


def _conversation(n_old_tool_images):
    """Older tool screenshots, then the user's upload, then a tool round AFTER it (the user row is not last)."""
    rows = [{"role": "system", "content": "sys"}]
    for i in range(n_old_tool_images):
        rows += [
            {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function",
             "function": {"name": "browser_vision", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "content": [{"type": "text", "text": "shot"}, _img(f"t{i}")]},
        ]
    rows.append({"role": "user", "content": [{"type": "text", "text": "what is in this?"}, _img("upload")]})
    rows += [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "cz", "type": "function",
         "function": {"name": "browser_vision", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "cz", "content": [{"type": "text", "text": "shot"}, _img("newest")]},
    ]
    return rows


def _image_urls(rows):
    out = []
    for m in rows:
        if isinstance(m.get("content"), list):
            out += [p["image_url"]["url"].rsplit(",", 1)[1] for p in m["content"] if p.get("type") == "image_url"]
    return out


def test_count_rejection_is_learned_and_keeps_the_latest_upload():
    agent = SimpleNamespace(provider="deepinfra", model="vlm", _image_count_limits={})
    history = _conversation(10)  # 12 images; the route accepts 8
    err = _ApiError("Too many images in request: 12 > 8")

    attempt = list(history)
    removed, limit = learn_image_count_limit(agent, err, attempt)
    assert (removed, limit) == (len(_image_urls(history)) - len(_image_urls(attempt)), 8)
    kept = _image_urls(attempt)
    assert len(kept) <= 8 and "upload" in kept and "newest" in kept and "t0" not in kept
    assert len(_image_urls(history)) == 12  # history keeps every pixel

    # Next turn on the same route: capped before sending, without another 400.
    next_turn = _conversation(14)
    apply_learned_image_count_limit(agent, next_turn)
    assert len(_image_urls(next_turn)) <= 8 and "upload" in _image_urls(next_turn)
    # Another model on the same provider is untouched.
    other = SimpleNamespace(provider="deepinfra", model="other", _image_count_limits=agent._image_count_limits)
    untouched = _conversation(14)
    assert apply_learned_image_count_limit(other, untouched) == 0

    # The retirement boundary never moves back: image turn → text turn → image turn must not
    # bring an older image back into the request (that would rewrite the cached prefix).
    route = SimpleNamespace(provider="gw", model="vlm", _image_count_limits={("gw", "vlm"): 8})
    uploads = [row for i in range(11) for row in (
        {"role": "user", "content": [{"type": "text", "text": f"u{i}"}, _img(f"u{i}")]},
        {"role": "assistant", "content": "ok"})]
    sent_sets = []
    for extra in ([], [{"role": "user", "content": "text only"}, {"role": "assistant", "content": "ok"}],
                  [{"role": "user", "content": [{"type": "text", "text": "u11"}, _img("u11")]}]):
        uploads = uploads + extra
        attempt = list(uploads)
        apply_learned_image_count_limit(route, attempt)
        sent_sets.append(set(_image_urls(attempt)))
        assert len(sent_sets[-1]) <= 8
    assert sent_sets[2] - {"u11"} <= sent_sets[1], "an older image came back"

    # Undo and compaction shorten history: an image that fits again is sent, whatever was retired before.
    single = SimpleNamespace(provider="one", model="vlm", _image_count_limits={("one", "vlm"): 1})
    a, b = ({"role": "user", "content": [_img(tag)]} for tag in "ab")
    question = {"role": "user", "content": "what was in it?"}
    for history, sent in (([a, b], ["b"]), ([a, question], ["a"]), ([a, b], ["b"]), ([b, question], ["b"])):
        attempt = list(history)
        apply_learned_image_count_limit(single, attempt)
        assert _image_urls(attempt) == sent
    # Hermes's own continuation prompt is not the user's newest message: the upload stays, not the screenshot.
    attempt = _conversation(0) + [{"role": "user", "content": _get_continuation_prompt(False)}]
    apply_learned_image_count_limit(single, attempt)
    assert _image_urls(attempt) == ["upload"] and "Screenshot omitted" in str(attempt)

    # No stated ceiling: the guess never goes below the newest message, so the old image is retired
    # instead of the turn failing (route accepts 3, newest upload carries 3, one older image).
    unstated = SimpleNamespace(provider="gw2", model="vlm", _image_count_limits={})
    rows = [{"role": "user", "content": [_img("old")]}, {"role": "assistant", "content": "ok"},
            {"role": "user", "content": [_img("n1"), _img("n2"), _img("n3")]}]
    assert learn_image_count_limit(unstated, _ApiError("too much media"), rows) == (1, 3)
    assert _image_urls(rows) == ["n1", "n2", "n3"]
    # And it is lowered again within the same turn until the request fits (this route takes one).
    turn, retry, attempt = SimpleNamespace(
        provider="gw3", model="vlm", log_prefix="", _vprint=lambda *_a, **_k: None), TurnRetryState(), _conversation(14)
    err = _ApiError("too much media")
    while len(_image_urls(attempt)) > 1:
        assert recover_image_count_rejection(turn, err, retry, attempt)
    assert _image_urls(attempt) == ["upload"]


def test_requests_only_grow_while_uploads_and_screenshots_alternate():
    """A row changes at most once, when its image has to go: everything else in the cached prefix stays byte-identical."""
    def upload(tag):
        return [{"role": "user", "content": [{"type": "text", "text": tag}, _img(tag)]}, {"role": "assistant", "content": "ok"}]

    def shot(tag):
        return [{"role": "user", "content": "look"}, *_conversation(1)[1:2],
                {"role": "tool", "tool_call_id": "c0", "content": [{"type": "text", "text": "shot"}, _img(tag)]}]

    text = [{"role": "user", "content": "and now?"}, {"role": "assistant", "content": "ok"}]
    mid_turn = [_img("s0")]  # a capture while the upload is still the newest message
    for limit in (1, 2, 3):
        agent = SimpleNamespace(provider="gw", model="vlm", _image_count_limits={("gw", "vlm"): limit})
        history, sent = [], []
        for step in (upload("u0"), [*_conversation(1)[1:2], {"role": "tool", "tool_call_id": "c0", "content": mid_turn}],
                     text, upload("u1"), shot("s1"), text, upload("u2"), text, shot("s2"), upload("u3")):
            history = history + step
            attempt = list(history)
            apply_learned_image_count_limit(agent, attempt)
            assert len(_image_urls(attempt)) <= limit
            for i, row in enumerate(sent):
                if row != attempt[i]:
                    assert _image_urls([row]) and not _image_urls([attempt[i]]), (limit, row, attempt[i])
            sent = attempt


# (body, ceiling the body states) from local engines and hosted gateways. None = no ceiling stated
# (recovery halves the rejected count).
_COUNT_REJECTIONS = (
    ("Too many images in request: 31 > 30", 30),
    ("Too many images were provided, we currently limit the number of images per conversation to 60", 60),
    ("Exceeded limit on max data-uri per request: 250", 250),
    ("At most 2 image(s) may be provided in one prompt.", 2),
    ("At most 0 image(s) may be provided in one prompt.", 0),
    ("Image count 5 exceeds limit 2 per request.", 2),
    ("this model only supports one image while more than one image requested", 1),
    ("Invalid data for image - reason too many images in request (max 32)", 32),
    ("Upstream request failed: [invalid_request_error] request contains 52 images, exceeding the maximum of 50 "
     "allowed per request", 50),
    ("Total number of images exceeds the maximum allowed of 20.", 20),
    ("Upstream request failed: [invalid_parameter] Image count exceeds limit: 101 (max: 100)", 100),
    ("Exceeded maximum number of images (50) allowed in the request.", 50),
    ("Upstream request failed: [invalid_request_error] .messages[24]: Too many images: max 600 images per request, "
     "got 601", 600),
    ("The request failed because the number of the input image (54) exceeds the limit (50).", 50),
    ("Upstream request failed: [bad_request] This turn adds 111 images; this model takes at most 4 new images per "
     "turn.", 4),
    ("Too much media: 0 document pages + 102 images > 100", 100),
    ("too many images and documents: 104 + 1 > 100", 100),
    ("too much media", None),
)
# Per-image size, page, token, pixel and generation limits are not a count of images in the request.
_NOT_COUNT_REJECTIONS = (
    "PDF has 501 pages, which exceeds the 100-page limit.",
    "Image total pixels exceeds maximum allowed size (5242880px), actual: 5529600px",
    "The image you provided requires 47628 patches after processing, exceeding the limit of 30000.",
    "messages.12.content.1.image.source.base64: image exceeds 10 MB maximum",
    "Image exceeds the maximum image size of 5MB",
    "image exceeds the maximum allowed image dimensions of 8000x8000 pixels",
    "The number of image tokens (9000) exceeds the maximum allowed",
    "too many PDF pages: max 100",
    "You've reached your image generation limit.",
    "You have reached your daily limit of 10 images.",
    "Model supports at most 8192 output tokens",
)


def test_count_rejection_corpus_classifies_terminal_and_states_its_ceiling():
    for text, ceiling in _COUNT_REJECTIONS:
        verdict = classify_api_error(_ApiError(text), provider="custom")
        assert verdict.reason == FailoverReason.too_many_images, text
        assert verdict.retryable is False, text  # the strip recovery runs first; an unchanged resend can't pass
        assert image_count_limit_from_error(_ApiError(text)) == ceiling, text
    for text in _NOT_COUNT_REJECTIONS:
        assert classify_api_error(_ApiError(text), provider="custom").reason != FailoverReason.too_many_images, text
