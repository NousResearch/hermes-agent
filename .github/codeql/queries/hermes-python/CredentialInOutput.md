# Credential written to output

A credential that is printed or logged in clear text can be read by anyone with access to the terminal, the log file or a support bundle.

This query replaces `py/clear-text-logging-sensitive-data`. It reports a value that the code names as a credential (for example `api_key`, `token`, `password`) when that value reaches `print`, `sys.stdout` or a logging call, directly or through string formatting or slicing. A slice such as `key[:8]` is still reported, because part of a key is still key material.

## Recommendation

Do not print or log the credential. If the user needs to recognise which credential is in use, pass it through `agent.redact.mask_secret` or log a fingerprint from `fingerprint_secret_value`. Only those helpers, `_mask_token` and `safe_proxy_url_for_log` are treated as safe; the pattern-based `redact_*` helpers are not, because they return text unchanged when nothing matches.

## Example

```python
def show_key_bad(api_key: str) -> None:
    print(f"Current key: {api_key[:8]}...")


def show_key_good(api_key: str) -> None:
    print(f"Current key: {mask_secret(api_key)}")
```

## References

* OWASP: [Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html).
* Common Weakness Enumeration: [CWE-532](https://cwe.mitre.org/data/definitions/532.html).
* Common Weakness Enumeration: [CWE-312](https://cwe.mitre.org/data/definitions/312.html).
