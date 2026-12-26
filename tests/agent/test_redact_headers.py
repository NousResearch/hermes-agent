"""Header redaction must preserve the syntax consumed by diagnostic tools."""

import json
import shlex

from agent.redact import redact_sensitive_text


def test_json_headers_remain_parseable_without_exposing_credentials():
    for name in ("x-api-key", "X-Goog-Api-Key", "apikey", "Cookie", "Set-Cookie"):
        for value in ('abcd="opaque-session-secret-1234567890"; Path=/',
                      's=short"value', "opaque\\session\\credential1234567890"):
            payload = {"headers": {name: value}, "model": "example", "messages": []}
            serialized = json.dumps(payload)
            redacted = redact_sensitive_text(serialized, force=True)
            restored = json.loads(redacted)
            assert restored["headers"][name] != value
            assert "opaque-session-secret" not in restored["headers"][name]
            assert restored["model"] == payload["model"]
            assert restored["messages"] == payload["messages"]
            file_redacted = json.loads(redact_sensitive_text(serialized, force=True, file_read=True, secret_file=True))
            assert file_redacted["headers"][name].startswith("«redacted")
            assert redact_sensitive_text(serialized, force=True, code_file=True) == serialized
        if "cookie" not in name.lower():  # a slash-led opaque key is a credential, not a path
            slash_key = json.dumps({name: "/abcdef0123456789abcdef0123456789"})
            assert "0123456789abcdef0123" not in redact_sensitive_text(slash_key, force=True)
        vendor_key = json.dumps({name: "ghp_" + "A1b2C3d4" * 5})
        assert "«redacted:ghp_" in redact_sensitive_text(vendor_key, force=True, file_read=True, secret_file=True)


def test_quoted_authorization_values_mask_every_scheme_and_keep_references():
    secret = "9f8e7d6c5b4a39281706f5e4d3c2b1a0"
    for name in ("Authorization", "proxy-authorization"):
        for scheme in ("Bearer ", "Token ", "Basic ", "Digest ", "Custom ", ""):
            payload = {"headers": {name: scheme + secret}, "model": "example",
                       "har": [{"name": name, "value": scheme + secret}]}
            serialized = json.dumps(payload)
            restored = json.loads(redact_sensitive_text(serialized, force=True))
            assert secret not in restored["headers"][name] and restored["headers"][name].startswith(scheme)
            assert secret not in restored["har"][0]["value"] and restored["har"][0]["value"].startswith(scheme)
            assert restored["model"] == "example"
            nested = json.dumps({"output": serialized})  # a tool result wrapping the dump
            assert secret not in json.loads(json.loads(redact_sensitive_text(nested, force=True))["output"])["headers"][name]
        assert secret not in redact_sensitive_text(f'headers: {{ {name}: "Token {secret}" }}', force=True)
    for kept in ('{"Authorization": "Bearer ${API_TOKEN}"}', '{"Authorization": "Bearer <token>"}',
                 '{"authorization": "required"}', '{"Authorization": "Bearer "}'):
        assert redact_sensitive_text(kept, force=True) == kept


def test_raw_headers_mask_all_values_without_consuming_shell_or_next_line():
    value = "sid=opaque-session-secret-1234567890; second=another-credential"
    for name in ("Cookie", "sEt-CoOkIe", "x-api-key"):
        raw = f"{name}: {value}\nX-Trace: unchanged"
        assert redact_sensitive_text(raw, force=True) == f"{name}: ***\nX-Trace: unchanged"
        for flag in ("-H", "--header"):
            for quote in ("'", '"'):
                command = f"curl {flag} {quote}{name}: {value}{quote} https://example.com/path"
                output = redact_sensitive_text(command, force=True)
                assert shlex.split(output) == ["curl", flag, f"{name}: ***", "https://example.com/path"]
    for benign in ("the cookie: is a browser feature", 'Cookie.set("name", value)'):
        assert redact_sensitive_text(benign, force=True) == benign


def test_egress_bearer_sweep_folds_scheme_case():
    # #108807 sibling: the bearer sweep's regex is IGNORECASE, so its fast-path gate must be too.
    from agent.redact import redact_for_egress

    token = "Opaque" + "Credential" + "9" * 20
    for scheme in ("Bearer", "BEARER", "bEaReR"):
        out = redact_for_egress(f"token: {scheme} {token}")
        assert token not in out, out
