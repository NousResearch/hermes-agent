"""Wordings that say a provider could not read the picture bytes it was sent (sibling of ``error_classifier``).

The model can see; one payload is bad. The picture is in the history, so every later request fails the same way
until it is left out of the request. The turn loop asks before it classifies and the classifier (which the
auxiliary client shares) asks again, so both read this one table and cannot drift apart. Entries are lowercase
and name the picture: a shorter fragment also matches failures that have nothing to do with one.
"""

from __future__ import annotations

_IMAGE_CORRUPT_PATTERNS = (
    # OpenAI Responses, API key and ChatGPT account. Streamed, these arrive with no HTTP status.
    "input_image image_url could not parse image", "input_image image_url unsupported image format",
    "image data you provided does not represent a valid image",
    # OpenAI chat completions.
    "you uploaded an unsupported image. please make sure",
    # Gemini, native and OpenAI-compatible.
    "unable to process input image",
    # Anthropic.
    "could not process image",
    # xAI (#69078). The last is the full sentence: a shorter one matches non-image download failures.
    "invalid png image", "invalid jpeg image", "base64 string of provided image cannot be decoded",
    "downloaded response does not contain a valid jpg, png, webp, or ico image",
    # Kimi / Moonshot and other OpenAI-compatible hosts: "prepare image failed ... failed to decode image" (#76884).
    "failed to decode image",
    # llama.cpp (#172995).
    "failed to load image or audio file",
)
