"""Network-path credentials after punctuation boundaries."""

import pytest

from agent.redact import redact_for_egress, redact_sensitive_text


@pytest.fixture(params=["force", "egress"])
def redact(request):
    if request.param == "egress":
        return redact_for_egress
    return lambda text: redact_sensitive_text(text, force=True)


@pytest.mark.parametrize("password", ["Syn9thetic99", "SyntheticSecret9"])
@pytest.mark.parametrize(
    ("prefix", "suffix"),
    [("address\uff1a", ""), ("<", ">"), ("", ""), ("mount '", "'")],
    ids=["fullwidth-colon", "angle-brackets", "bare", "quoted-mount"],
)
def test_network_path_password_is_masked(redact, password, prefix, suffix):
    text = f"{prefix}//user:{password}@host/share{suffix}"
    assert redact(text) == f"{prefix}//user:***@host/share{suffix}"


@pytest.mark.parametrize("text", [
    "<//localhost:8080>help@example.org",
    "\u5730\u5740\uff1a//localhost:8080\uff0c\u8054\u7cfbhelp@example.org",
    "\u5730\u5740\uff1a//localhost:8080\u3002help@example.org",
    "<//localhost:8080\uff08help@example.org",
    "\u5730\u5740\uff1a//localhost:8080\uff1bhelp@example.org",
    "<//cdn.example.org>\u3002contact:helpdesk@example.org",
    "<//cdn.example.org>contact:maintainers@example.org",
    "[\u5730\u5740\uff1a//localhost:8080](mailto:helpdesk@example.org)",
    "\u5730\u5740\uff1a//localhost:8080(helpdesk@example.org)",
    "[\u5730\u5740\uff1a//cdn.example.org](mailto:helpdesk@example.org)",
    "\u5730\u5740\uff1a//localhost:8080,helpdesk@example.org",
    '<img src="//cdn.example.org/a.png">',
])
def test_an_address_after_the_path_is_not_a_login(redact, text):
    assert redact(text) == text
