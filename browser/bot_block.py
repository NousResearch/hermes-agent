"""Recognise a bot-protection block page in what a ``browser_exec`` call printed.

A block page (Cloudflare "Sorry, you have been blocked", a DataDome or PerimeterX challenge, ...) is served with a
200 or 403 and reads like any other page, so the model keeps retrying the same headless browser. ``detect_bot_block``
names the vendor so the result can say that retrying here will not help and what does.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

# A block page is short; an article that merely quotes one is not. Longer output is never classified.
_MAX_OUTPUT_CHARS = 6000


class BotBlock(NamedTuple):
    vendor: str
    advice: str


# vendor -> signatures; a signature is a tuple of phrases that must ALL appear (case-insensitive), so one stray
# phrase in an ordinary page does not match.
_SIGNATURES: dict[str, tuple[tuple[str, ...], ...]] = {
    "cloudflare": (
        ("attention required", "cloudflare"),
        ("sorry, you have been blocked", "cloudflare"),
        ("sorry, you have been blocked", "unable to access"),
        ("just a moment", "enable javascript and cookies to continue"),
        ("just a moment", "cloudflare"),
        ("performing security verification",),
        ("verify you are human", "cloudflare"),
    ),
    "datadome": (("captcha-delivery.com",), ("datadome",)),
    "perimeterx": (("press & hold", "human"), ("px-captcha",)),
    "imperva": (("pardon our interruption",), ("incapsula incident id",)),
    "akamai": (("access denied", "errors.edgesuite.net"),),
    "google": (("unusual traffic from your computer network",),),
}

_ADVICE = (
    "This is a bot-protection page, not the site's content: the browser was identified as automated (a fresh "
    "headless Chromium with no sign-in history), so reloading or retrying the same browser will be blocked "
    "again. Use a browser the site trusts: the user's real browser (browser.use_real_profile, or "
    "browser.cdp_url pointing at a running Chrome with remote debugging on), or a cloud browser provider with "
    "stealth. Tell the user which one you need rather than retrying. Do not try to solve the challenge or "
    "spoof the browser fingerprint."
)


def detect_bot_block(output: str) -> Optional[BotBlock]:
    """The vendor whose block page ``output`` shows, or None for anything else."""
    if not output or len(output) > _MAX_OUTPUT_CHARS:
        return None
    text = output.lower()
    for vendor, signatures in _SIGNATURES.items():
        if any(all(phrase in text for phrase in signature) for signature in signatures):
            return BotBlock(vendor, _ADVICE)
    return None


def bot_block_note(output: str) -> dict:
    """The ``browser_exec`` result field for ``output``: ``{"bot_block": {...}}``, or ``{}`` when it is no block page."""
    block = detect_bot_block(output)
    return {"bot_block": {"vendor": block.vendor, "advice": block.advice}} if block else {}
