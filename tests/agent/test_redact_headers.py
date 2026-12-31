"""Header redaction must preserve the syntax consumed by diagnostic tools."""

import json
import shlex

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output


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


@pytest.mark.parametrize("scheme", ["Bearer ", "Token ", "Basic ", 'Digest username="al\\ice", response="', ""])
def test_quoted_authorization_is_masked_at_every_depth_and_field_order(scheme):
    secret = "9f8e7d6c5b4a39281706f5e4d3c2b1a0"
    value = scheme + secret + ('"' if scheme.startswith("Digest") else "")
    dump = {"headersObj": {"Authorization": value}, "model": "example", "headers": [
        {"name": "Host", "value": "api.example.com"}, {"name": "Authorization", "value": value},
        {"value": value, "comment": "a } b", "name": "proxy-authorization"},
        {"key": "Authorization", "description": {"name": "x"}, "value": value}],
        "vary": ["Authorization"], "multiValueHeaders": [{"name": "Authorization", "value": value}, {"Authorization": [value, value]}]}
    text = json.dumps(dump)
    for depth in range(3):
        masked = redact_sensitive_text(text, force=True, code_file=True)
        assert secret not in masked and redact_sensitive_text(masked, force=True, code_file=True) == masked
        for _ in range(depth):
            masked = json.loads(masked)["output"]
        restored = json.loads(masked)
        assert restored["headersObj"]["Authorization"].startswith(scheme.split(" ")[0])
        assert restored["headers"][0] == dump["headers"][0] and restored["model"] == "example"
        text = json.dumps({"output": text})


@pytest.mark.parametrize("text", [
    '{"Authorization": "Bearer ${API_TOKEN}"}', '{"Authorization": "Bearer YOUR_API_KEY"}', '{"authorization": "required"}',
    '{"Authorization": "Bearer token required for v2 endpoints"}', '{"authorization": "https://auth.example.com/v2/Login"}',
    '{"name": "Authorization", "description": "Send 9f8e7d6c5b4a39281706f5e4d3c2b1a0"}',
    '{"authorization": "oauth2ClientCredentials"}', '{"Authorization": "Bearer test-token-123"}',
    '{"Authorization": "AWS4-HMAC-SHA256 Credential=<KEY>/20260101/us-east-1, SignedHeaders=host, Signature=<SIG>"}',
    '{"name": "Host", "value": "9f8e7d6c5b4a39281706f5e4d3c2b1a0"}, {"name": "Authorization"}'])
def test_ordinary_authorization_text_is_unchanged(text):
    assert redact_sensitive_text(text, force=True, code_file=True) == text


@pytest.mark.parametrize("value", [
    "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20260101/us-east-1/s3, SignedHeaders=host, Signature=9f8e7d6c5b4a39281706f5e4d3c2b1a0",
    r"Basic Ym9iOnBhc3M\/", r"Bearer abc123\/def456", r"abc123def456\u003dghi789jkl012"])
def test_no_part_of_a_credential_survives_a_masked_neighbour_or_a_json_escape(value):
    masked = redact_sensitive_text(f'{{"Authorization": "{value}"}}', force=True)
    assert json.loads(masked)["Authorization"].endswith("***") and value.split()[-1] not in masked


@pytest.mark.parametrize("name", [
    "OpenIDConnect", "OpenIdConnect", "OAuth2PasswordBearer", "OAuth2AuthorizationCodeBearer", "HTTPAuthorizationCredentials",
    "HTTPBearerAuth", "APIKeyHeader", "ApiKeyAuth", "JWTBearerToken", "SAML2BearerAssertion", "AWS4SignerType", "mutualTLSAuthentication",
    "HmacSHA256Signature", "X509CertificateAuthentication", "com.example.security.OAuth2BearerTokenFilter"])
def test_scheme_and_class_names_are_not_credentials(name):
    for text in (f'{{"Authorization": "{name}", "version": 1}}', f'{{"name": "Authorization", "value": "{name}"}}',
                 f'Authorization: "{name}"'):
        assert redact_sensitive_text(text, force=True, file_read=True) == text


@pytest.mark.parametrize("reference", [
    "${{ secrets.GITHUB_TOKEN }}", "${{secrets.DOCKERHUB2_TOKEN}}", "${{ steps.app-token.outputs.token }}",
    "${{ secrets['DEPLOY_TOKEN'] }}", "${{ secrets.DEPLOY_TOKEN || github.token }}"])
@pytest.mark.parametrize("line", ['{{"Authorization": "Bearer {}"}}', 'Authorization: "token {}"', "Authorization: Bearer {}",
                                  'curl -H "Authorization: Bearer {}" https://api.example.com', "x-api-key: {}"])
def test_workflow_expressions_are_references(line, reference):
    text = line.format(reference)
    assert redact_sensitive_text(text, force=True, file_read=True) == text


@pytest.mark.parametrize("value", [
    "AKIAIOSFODNNEXAMPLEQ7", "ABCDEFGHIJKLMNOPQRSTUVWX", "OpenIDConnect9f8e7d6c5b4a", "aBcDeFgHiJkLmNoPqRsT", "HTTPkeYJxqZbW4tRvUx",
    "${{ '9f8e7d6c5b4a39281706f5e4' }}", "${{ secrets.TOKEN }}9f8e7d6c5b4a39281706"])
def test_values_shaped_like_names_or_expressions_stay_masked(value):
    masked = redact_sensitive_text(f'{{"Authorization": "Bearer {value}"}}', force=True, file_read=True)
    assert value not in masked


def test_many_header_pairs_without_an_object_are_read_once():
    from unittest.mock import patch

    from agent.redaction import quoted_authorization
    secret = "9f8e7d6c5b4a39281706f5e4d3c2b1a0"
    text = '"name": "Authorization", ' * 500 + f'"value": "Token {secret}"'
    with patch.object(quoted_authorization, "_object_strings", wraps=quoted_authorization._object_strings) as walk:
        assert secret not in quoted_authorization.redact_quoted_authorization(
            text, lambda _value: "***", lambda _value: False, lambda _word: True)
    assert walk.call_count == 1


_NAME, _VALUE = '"name":"Authorization"', '"value":"Token 9f8e7d6c5b4a39281706f5e4d3c2b1a0"'
_COMMENTS = ['"comment":"Send Authorization header"', r'"comment":"say \"Authorization\" or {Authorization} now"',
             r'"comment":"a \"name\":\"Authorization\" pair"', '"comment":{"text":"Authorization } {"}']


@pytest.mark.parametrize("comment", _COMMENTS)
@pytest.mark.parametrize("layout", [
    "{{{c},{n},{v}}}", "{{{n},{c},{v}}}", "{{{n},{v},{c}}}", "{{{v},{c},{n}}}", "{{{c},{v},{c},{n},{c}}}",
    "[{{{c}}},{{{n},{v}}}]", '{{"x":{{{c}}},{n},{v}}}'])
def test_a_mention_of_the_name_does_not_expose_the_header(comment, layout):
    import json
    text = layout.format(c=comment, n=_NAME, v=_VALUE)
    for shown in (text, json.dumps(json.loads(text), indent=2), json.dumps({"body": text})):
        masked = redact_sensitive_text(shown, force=True, file_read=True)
        assert masked == shown.replace("9f8e7d6c5b4a39281706f5e4d3c2b1a0", "9f8e7d...b1a0")


def test_a_mention_does_not_expose_a_header_whose_object_starts_before_the_text():
    text = f"{_COMMENTS[0]},{_NAME},{_VALUE}}}"
    assert "9f8e7d6c5b4a39281706f5e4d3c2b1a0" not in redact_sensitive_text(text, force=True, file_read=True)


def test_an_object_start_is_found_across_read_steps():
    """The scan reads backwards in steps; a quote behind backslashes on a step's edge still counts once."""
    for size in range(80):
        text = '{"comment":"Authorization ' + "x" * size + '\\\\\\"' + "y" * 20 + f'",{_NAME},{_VALUE}}}'
        assert "9f8e7d6c5b4a39281706f5e4d3c2b1a0" not in redact_sensitive_text(text, force=True, file_read=True)


OPAQUE = "fakeAcmeKeyValue0123456789abcdef"


@pytest.mark.parametrize("template", [
    "x-acme-key: {v}", "      x-acme-key: {v}", "X-Acme-Key: {v}", 'x-acme-key: "{v}"', "x-functions-key: {v}",
    "x-key: {v}", "x-amz-server-side-encryption-customer-key: {v}", '{{"x-acme-key": "{v}"}}',
    "curl -H 'x-acme-key: {v}' http://127.0.0.1:8000/mcp", 'curl -H "x-acme-key: {v}" http://127.0.0.1:8000/mcp',
    "curl -Hx-functions-key:{v} https://example.com", "curl --header=x-acme-key:{v} https://example.com",
    '{{"log": "GET /\\nx-acme-key: {v}"}}', '{{"x-acme-key": "{v}',
    "x-public-key-encryption-key: {v}", '{{"x-primary-keystore-key": "{v}"}}', "curl -Hx-routing-key-auth-key:{v} https://example.com",
])
def test_custom_key_headers_are_masked(template):
    text = template.format(v=OPAQUE)
    for options in ({}, {"file_read": True, "secret_file": True}):
        out = redact_sensitive_text(text, force=True, **options)
        assert OPAQUE not in out
        assert out.split(OPAQUE[:6])[0].startswith(text[:text.lower().index("key") + 3])


@pytest.mark.parametrize("name", ["x-acme-key", "x-api-key"])
def test_a_quoted_header_behind_a_line_number_is_masked(name):
    assert redact_sensitive_text(f'5|      {name}: "{OPAQUE}"', force=True, file_read=True) == f"5|      {name}: ***"


def test_curl_verbose_output_masks_a_custom_key_header():
    out = redact_terminal_output(f"> x-acme-key: {OPAQUE}\n< HTTP/1.1 200 OK", "curl -v http://127.0.0.1/mcp", force=True)
    assert out == "> x-acme-key: ***\n< HTTP/1.1 200 OK"


@pytest.mark.parametrize("text", [
    "x-monkey: banana", "x-keyboard: us", "x-request-id: 1234567890abcdef", "inbox-key: meeting notes",
    "primary-key: id", "sort-key: name", "the api-key-rotation-key: guide", "hot-key: ctrl-k",
    "x-cache-key: /static/app.js?v=12", "x-idempotency-key: 7d3c1f0a", "x-amz-public-key: ssh-ed25519",
    "x-acme-key-id: 7d3c1f0a", "X-Hermes-Session-Key: agent:main:webui:dm:user-42", "max-key: 40", "prefix-x-key: a1", "x-acme-key: ${ACME_KEY}",
    "x-kubernetes-patch-merge-key: name", "7|          x-kubernetes-patch-merge-key: name", "{x-kubernetes-patch-merge-key: name}",
    '{"x-kubernetes-patch-merge-key": "name"}', '{"x-kubernetes-patch-merge-key": "na', "curl -Hx-shard-key:tenant-42 https://example.com",
    "curl -H 'x-dedup-key: order-42' https://example.com", 'curl -H "x-shard-key: tenant-42" https://example.com',
])
def test_other_key_words_and_references_stay(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("name", ["x-acme-key", "x-api-key"])
@pytest.mark.parametrize("flag", ["-H", "-H ", "--header=", "--header "])
@pytest.mark.parametrize("line", ['curl "{}: {}" https://example.com', "curl '{}:{}' https://example.com", "['curl', '{}:{}', 'https://example.com']"])
def test_a_quote_before_the_curl_flag_keeps_the_header_masked(name, flag, line):
    from hermes_cli.debug_redaction import redact_debug_support_text
    from hermes_cli.mcp_config import redact_mcp_probe_text

    text = line.format(flag + name, "abc-def-ghi")
    masked = text.replace("abc-def-ghi", "***")
    assert redact_sensitive_text(text, force=True) == masked
    assert redact_terminal_output(text, "cat run.sh", force=True) == masked
    assert "abc-def" not in redact_debug_support_text(text) + redact_mcp_probe_text(text)


@pytest.mark.parametrize("text", [
    "curl -H x-api-key: https://example.com/a", 'curl "-Hx-acme-key:" https://example.com/a', "curl '-H x-api-key: ' https://example.com/a",
    'curl "-Hx-cache-key: app-v12" https://example.com/a', "foo-hx-acme-key: a1", '"foo-hx-acme-key: a1"',
])
def test_an_empty_curl_header_and_other_names_stay(text):
    assert redact_sensitive_text(text, force=True) == text


@pytest.mark.parametrize("name", ["x-acme-key", "x-api-key"])
@pytest.mark.parametrize("flag", ["-H", "-H ", "--header=", "--header "])
@pytest.mark.parametrize("value", ["Bearer abc-def-ghi", "abc(def-ghi)", "abc;def ghi"])
def test_a_quote_before_the_curl_flag_masks_the_value_to_the_closing_quote(name, flag, value):
    from hermes_cli.debug_redaction import redact_debug_support_text

    for line in ('curl "{}: {}" https://example.com', "curl '{}:{}' https://example.com", "['curl', '{}:{}', 'https://example.com']"):
        text = line.format(flag + name, value)
        assert redact_sensitive_text(text, force=True) == text.replace(value, "***")
        assert "def" not in redact_debug_support_text(text)
    encoded = json.dumps({"cmd": f'curl "{flag}{name}: abc-def-ghi" https://example.com'})
    assert redact_sensitive_text(encoded, force=True) == encoded.replace("abc-def-ghi", "***")
