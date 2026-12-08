# Use of a broken or weak cryptographic hashing algorithm on sensitive data

Hashing sensitive data with a broken algorithm such as MD5 or SHA-1 does not protect it. A password needs more than an unbroken algorithm: it needs a deliberately slow password hash, because people choose guessable passwords and a fast hash lets an attacker try billions of guesses.

This is the repository's version of `py/weak-sensitive-data-hashing`. The slow-hash requirement applies only to values named as a password or passphrase. API keys and tokens are long random values, so a SHA-256 or BLAKE2 fingerprint of one is not reported. A broken algorithm is reported for every sensitive value.

## Recommendation

Hash passwords with a password hashing function such as scrypt, Argon2 or bcrypt. For fingerprints of keys and tokens, use SHA-256 or BLAKE2, never MD5 or SHA-1.

## Example

```python
def store_password_bad(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def store_password_good(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
```

## References

* OWASP: [Password Storage Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html).
* Common Weakness Enumeration: [CWE-327](https://cwe.mitre.org/data/definitions/327.html).
* Common Weakness Enumeration: [CWE-916](https://cwe.mitre.org/data/definitions/916.html).
