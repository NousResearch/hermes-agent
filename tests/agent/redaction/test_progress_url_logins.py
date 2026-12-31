"""The progress lines of the tools that open a URL leave out the login in it."""

import json

import pytest

from agent.display import (
    build_status_phrase, build_tool_label, build_tool_preview, get_cute_tool_message, get_tool_row_parts,
    prepare_tool_preview, redact_tool_args_for_display,
)
from agent.redaction.url_display import drop_url_logins

SECRET = "hunter2-pass"
CALLS = [
    ("browser_navigate", {"url": f"https://bob:{SECRET}@example.com/path"}),
    ("browser_navigate", {"url": f" https://bob:{SECRET}@example.com/path"}),
    ("browser_navigate", {"url": f"bob:{SECRET}@example.com/path"}),
    ("web_extract", {"urls": [f"https://bob:{SECRET}@example.com/path"]}),
    ("web_extract", {"urls": [f"https://{SECRET}@example.com/path"]}),
    ("web_extract", {"urls": [{"url": f"https://bob:p@{SECRET}@example.com/path"}]}),
    ("web_extract", {"urls": f"https://bob:{SECRET}@example.com/path"}),
]
ODD_URLS = [
    f"https:// bob:{SECRET}@example.com/path", f'https://bob:my"{SECRET}@example.com/path',
    f"https://bob:my {SECRET}@example.com/path", f"https://bob:my\\{SECRET}@example.com/path",
    f"//bob:{SECRET}@example.com/path", f"https:/bob:{SECRET}@example.com/path",
    f"https:///bob:{SECRET}@example.com/path", f"https:\\\\bob:{SECRET}@example.com/path",
    f"https:bob:{SECRET}@example.com/path", f"\x01https://bob:{SECRET}@example.com/path",
    f"ht\ttps://bob:{SECRET}@example.com/path", f"file://bob:{SECRET}@example.com/path",
    f"\x01//bob:{SECRET}@example.com/path", f"https:/\t/bob:{SECRET}@example.com/path",
    f"https://example.com\\bob:{SECRET}@example.com/path", f"https://example.com\\bob:my\\{SECRET}@example.com/path",
    f"https://example.com\\\\bob:{SECRET}@example.com/path", f"bob.profile:{SECRET}@example.com/path",
]
SURFACES = {
    "args": redact_tool_args_for_display,
    "preview": build_tool_preview,
    "label": build_tool_label,
    "status": build_status_phrase,
    "completion line": lambda name, args: get_cute_tool_message(name, args, 0.1),
    "row": get_tool_row_parts,
    "link": lambda name, args: prepare_tool_preview(name, args, fallback="", max_len=40),
}


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize(("name", "args"), CALLS)
def test_the_login_is_left_out(name, args, surface):
    before = json.dumps(args)
    shown = str(SURFACES[surface](name, args))
    assert SECRET not in shown and "bob" not in shown
    assert "example.com" in shown
    assert json.dumps(args) == before  # the tool still gets the login


@pytest.mark.parametrize("url", ODD_URLS)
def test_the_login_is_left_out_of_an_unusual_spelling(url):
    for name, args in (("browser_navigate", {"url": url}), ("web_extract", {"urls": [url]})):
        for surface in SURFACES.values():
            shown = str(surface(name, args))
            assert SECRET not in shown and "bob" not in shown
        assert "example.com/path" in str(redact_tool_args_for_display(name, args))


@pytest.mark.parametrize("url", ["https://example.com/@user/post", "https://example.com/?q=a@b.c", "example.com/a:b@c",
                                 "https://example.com:8443/path#x@y", "file:///srv/a@b", "file:/srv@b", "/srv@b", "view-source:file:/srv@b",
                                 "https://[::1]\\@user", "https://[::1]:80\\@user", "https://example.com\\user@v1",
                                 "https://example.com\\@user", "https://example.com:8443\\@user"])
def test_an_at_sign_after_the_host_stays(url):
    assert build_tool_preview("browser_navigate", {"url": url}) == url
    assert build_tool_preview("web_extract", {"urls": [url]}) == url


def test_a_long_argument_is_read_in_linear_time():
    url = "https://" + " " * 200_000 + "example.com/path"
    assert drop_url_logins(url) == url  # many minutes with a backtracking pattern


def test_an_upper_case_scheme():
    assert build_tool_preview("browser_navigate", {"url": f"HTTPS://bob:{SECRET}@example.com/"}) == "HTTPS://example.com/"
