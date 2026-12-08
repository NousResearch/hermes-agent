"""CodeQL detection canaries for hermes/py/weak-sensitive-data-hashing. Never imported.

``EXPECT ALERT`` functions must be flagged; ``EXPECT CLEAN`` functions must not.
"""
import hashlib


def password_fast_hash(password: str) -> str:
    """EXPECT ALERT: a password needs a slow hash."""
    return hashlib.sha256(password.encode()).hexdigest()


def passphrase_fast_hash(user: dict) -> str:
    """EXPECT ALERT: a passphrase read from a mapping needs a slow hash."""
    return hashlib.sha512(user["passphrase"].encode()).hexdigest()


def api_key_broken_hash(api_key: str) -> str:
    """EXPECT ALERT: MD5 is broken for any sensitive value."""
    return hashlib.md5(api_key.encode()).hexdigest()


def api_key_fingerprint(api_key: str) -> str:
    """EXPECT CLEAN: SHA-256 fingerprint of a random key."""
    return hashlib.sha256(api_key.encode()).hexdigest()[:16]


def token_fingerprint(access_token: str) -> bytes:
    """EXPECT CLEAN: BLAKE2 fingerprint of a random token."""
    return hashlib.blake2b(access_token.encode(), digest_size=8).digest()


def password_slow_hash(password: str, salt: bytes) -> bytes:
    """EXPECT CLEAN: scrypt is a password hash."""
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
