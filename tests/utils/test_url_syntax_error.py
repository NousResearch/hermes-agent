"""utils.url_safety.http_url_syntax_error: pure-syntax host rule (no DNS, no fetch)."""

import string

import pytest

from utils.url_safety import http_url_syntax_error

# Characters a host may hold after IDNA; every other ASCII character is the forbidden set.
_HOST_CHARS = set(string.ascii_letters + string.digits + "-_.")
# These end the authority instead of entering the host (``https://ba/d.example`` is host "ba").
_AUTHORITY_DELIMITERS = set("/?#")


@pytest.mark.parametrize("char", sorted(set(map(chr, range(128))) - _HOST_CHARS - _AUTHORITY_DELIMITERS), ids=ord)
def test_every_forbidden_ascii_character_in_a_host_is_refused(char):
    assert http_url_syntax_error(f"https://ba{char}d.example/a.wav") is not None


@pytest.mark.parametrize("char", sorted(_AUTHORITY_DELIMITERS))
def test_authority_delimiters_end_the_host_rather_than_entering_it(char):
    assert http_url_syntax_error(f"https://bad{char}x.example/a") is None  # host is "bad"


@pytest.mark.parametrize("url", [
    "https://<host>/a", "https://bad|host/a", "https://bad^host/a", "https://", "https:///a",
    "https://a..b/a", "https://.a/a", "https://" + "a" * 64 + ".example/a",
    "https://" + ".".join(["a" * 63] * 4) + "/a",  # 255 characters
    "https://[::1/a", "https://[not-ipv6]/a", "https://[v1.x]/a", "https://[1.2.3.4]/a",
    "https://h:99999/a", "https://h:abc/a", "https://user@h/a", "https://h\\x/a", "ftp://h/a",
    "https://xn--/a", "https://xn--a-.example/a", "https://xn--zz.example/a",
])
def test_malformed_urls_are_refused(url):
    assert http_url_syntax_error(url) is not None


@pytest.mark.parametrize("url", [
    "https://cdn.example.com/speech.wav?X-Amz-Signature=ab%2Fc&X-Amz-Expires=600&x=a|b^c<d>",
    "https://v3b.fal.media/files/b/0a/x_video.mp4",
    "https://bücher.example/a.png", "https://例え.テスト/a.png", "https://xn--bcher-kva.example/a",
    "https://[::1]/a", "https://[2001:db8::1]:8443/a", "https://1.2.3.4/a", "http://localhost:8080/a",
    "https://my_bucket.s3.example/a", "https://example.com./a", "HTTPS://EXAMPLE.COM/A",
    "https://" + ".".join(["a" * 63] * 3) + "." + "a" * 61 + "/a",  # 253 characters
])
def test_well_formed_urls_pass_with_their_query_untouched(url):
    assert http_url_syntax_error(url) is None
