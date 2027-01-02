# Overly permissive file permissions

A file that other local users can write can be tampered with. A file holding a secret that other local users can read discloses it.

This is the repository's version of `py/overly-permissive-file`. A mode that makes a file writable by the group or by everyone is always reported. A mode that makes a file readable by everyone is reported only when the path looks sensitive by name, so ordinary lock files, public certificates and scripts created `0o644` or `0o755` are not. `os.chmod` under `if os.name == "nt":` is not reported, because on Windows it only changes the read-only flag.

## Recommendation

Create files that hold secrets with mode `0o600`. Do not create group-writable or world-writable files unless sharing is the purpose, and say so in a comment where it is.

## Example

```python
def write_key_bad(private_key_path: str, data: bytes) -> None:
    fd = os.open(private_key_path, os.O_WRONLY | os.O_CREAT, 0o644)
    os.write(fd, data)


def write_key_good(private_key_path: str, data: bytes) -> None:
    fd = os.open(private_key_path, os.O_WRONLY | os.O_CREAT, 0o600)
    os.write(fd, data)
```

## References

* Common Weakness Enumeration: [CWE-732](https://cwe.mitre.org/data/definitions/732.html).
