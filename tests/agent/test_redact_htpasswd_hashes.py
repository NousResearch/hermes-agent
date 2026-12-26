"""htpasswd / crypt hash shapes are masked; ordinary base64 and hash-like text is not."""
import base64
import hashlib

import pytest

from agent.redact import redact_sensitive_text

B64_SHA1 = base64.b64encode(hashlib.sha1(b"hunter2").digest()).decode()  # 28 chars, ends "="
SHA = "{SHA}" + B64_SHA1
SSHA = "{SSHA}" + base64.b64encode(hashlib.sha1(b"hunter2").digest() + b"salt1234").decode()
APR1 = "$apr1$" + "Xk3pQ9aB" + "$" + "k9Zr1uV2wT5yH7nL0mC4D."
BCRYPT_Y = "$2y$10$" + "N9qo8uLOickgx2ZMRZoMye" + "IjZAgcfl7p92ldGxad68LJZdL17lhWy"
BCRYPT_B = "$2b$12$" + "R9h/cIPz0gi.URNNX3kh2O" + "PST9/PgBkqquzi.Ss7KIUgO2t0jWMUW"


@pytest.mark.parametrize("secret", [SHA, SSHA, APR1, BCRYPT_Y, BCRYPT_B])
@pytest.mark.parametrize("template", ["{}", "alice:{}", "alice:{}\ncarol:x", "htpasswd -nb u p -> {}.", '"hash": "{}"'])
def test_hash_masked(secret, template):
    out = redact_sensitive_text(template.format(secret), force=True)
    assert secret not in out
    assert secret[-12:] not in out
    assert "[REDACTED HTPASSWD HASH]" in out


def test_only_hash_is_replaced_not_the_line():
    out = redact_sensitive_text(f"alice:{SHA}\nbob:{APR1}\n", force=True)
    assert out == "alice:[REDACTED HTPASSWD HASH]\nbob:[REDACTED HTPASSWD HASH]\n"


def test_not_gated_on_force():
    assert SHA not in redact_sensitive_text(f"alice:{SHA}")


@pytest.mark.parametrize("text", [
    # ordinary base64 / digests / ids: must stay byte-identical
    B64_SHA1,
    base64.b64encode(b"This is a perfectly ordinary sentence, not a password.").decode(),
    "Content-MD5: " + base64.b64encode(hashlib.md5(b"x").digest()).decode(),
    "sha256:" + hashlib.sha256(b"x").hexdigest(),
    "integrity=sha1-" + B64_SHA1,
    # placeholders / docs / template syntax
    "Format: {SHA} followed by the base64 digest",
    "{SHA}", "{SSHA}", "{SHA}abc=", "{SSHA}kurz",
    "f-string {SHA256} und {SHA1}",
    "git commit {SHA} in the release",
    # dollar shapes that are not hashes
    "$apr1$ is the Apache scheme", "$apr1$salt$kurz", "$2y$ Prefix",
    "Price $2.50 and $20 cash", "$2y$10$tooshort", "$2y$99$" + "a" * 53, "$2c$10$" + "a" * 53,
    "cost $2b$ budget", "$HOME/$2/path",
    # glued to a longer alphanumeric run: not a standalone {SHA}
    "xx" + SHA,
    # 28+ more base64 chars after {SHA}: not a SHA-1 digest
    "{SHA}" + "A" * 40,
])
def test_no_false_positive(text):
    assert redact_sensitive_text(text, force=True) == text
