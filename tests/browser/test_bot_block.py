"""``detect_bot_block`` names a bot-protection block page and ignores ordinary pages."""

import pytest

from browser.bot_block import detect_bot_block

CLOUDFLARE_BLOCK = (
    "{'url': 'https://www.upwork.com/ab/account-security/login', 'title': 'Attention Required! | Cloudflare'}\n"
    "Sorry, you have been blocked\nYou are unable to access upwork.com\nWhy have I been blocked?\n"
)


@pytest.mark.parametrize(
    ("output", "vendor"),
    [
        (CLOUDFLARE_BLOCK, "cloudflare"),
        ("Just a moment...\nEnable JavaScript and cookies to continue", "cloudflare"),
        ("Performing security verification", "cloudflare"),
        ("<iframe src='https://geo.captcha-delivery.com/captcha/?initialCid=x'>", "datadome"),
        ("Press & Hold to confirm you are a human (and not a bot).", "perimeterx"),
        ("Pardon Our Interruption\nAs you were browsing something about your browser made us think you were a bot.", "imperva"),
        ("Access Denied\nYou don't have permission to access\nReference #18.4f\nhttps://errors.edgesuite.net/18.4f", "akamai"),
    ],
)
def test_block_page_is_named(output, vendor):
    block = detect_bot_block(output)
    assert block is not None and block.vendor == vendor
    assert "browser.use_real_profile" in block.advice


@pytest.mark.parametrize(
    "output",
    [
        "",
        "{'url': 'https://example.com/', 'title': 'Example Domain'}",
        "Access Denied: your password was wrong",  # one phrase of a signature is not a block page
        "Just a moment, let me check the order status for you.",
        # An article that quotes a block page is long; a block page is not.
        CLOUDFLARE_BLOCK + "x" * 7000,
    ],
)
def test_ordinary_output_is_not_a_block(output):
    assert detect_bot_block(output) is None
