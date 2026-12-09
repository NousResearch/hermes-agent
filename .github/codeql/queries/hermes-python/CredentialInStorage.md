# Credential stored in clear text

A credential written to a file in clear text can be read by anyone who can read that file, including backups, support bundles and other local users.

This query replaces `py/clear-text-storage-sensitive-data`. It reports a value that the code names as a credential (for example `api_key`, `refresh_token`, `password`) when that value is written to a file, directly, inside formatted text, or inside a mapping serialised with `json` or `yaml`. A password, key or secret placed in a cookie is also reported. A token placed in a cookie is not, because that is how a session cookie works.

## Recommendation

Do not write the credential unless the file is the credential store. Where it is, create the file with mode `0o600` and say so in a comment. For diagnostics, exports and logs, write `agent.redact.mask_secret(value)` or a fingerprint from `fingerprint_secret_value` instead.

## Example

```python
def save_debug_bad(api_key: str, path: str) -> None:
    Path(path).write_text(json.dumps({"api_key": api_key}))


def save_debug_good(api_key: str, path: str) -> None:
    Path(path).write_text(json.dumps({"api_key": mask_secret(api_key)}))
```

## References

* OWASP: [Cryptographic Storage Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Cryptographic_Storage_Cheat_Sheet.html).
* Common Weakness Enumeration: [CWE-312](https://cwe.mitre.org/data/definitions/312.html).
* Common Weakness Enumeration: [CWE-315](https://cwe.mitre.org/data/definitions/315.html).
