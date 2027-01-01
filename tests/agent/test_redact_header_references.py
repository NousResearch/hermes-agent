"""A header value that only references a credential is not masked; a literal one still is."""

from agent.redact import redact_sensitive_text, redact_terminal_output

_REFERENCES = "\n".join((
    "    Authorization: Bearer ${MCP_SKILLS_API_KEY}",
    "headers: { Authorization: `Bearer ${$env.SOME_KEY}` }",
    'curl -H "Authorization: Bearer $TOKEN" https://api.example.com',
    'curl -H "api-key: ${K}" https://api.example.com',
    'curl -H "x-api-key: $TOKEN" https://api.example.com',
    'curl -H "api-key: $(cat k.txt)" https://api.example.com',
    "x-api-key: ${K}",
    'curl -H "x-api-key: ${SERVICE1_API_KEY}" https://api.example.com',
    "x-api-key: $(cat key.txt)",
    "x-api-key: <token>",
    "x-api-key: {{ secrets.API_KEY }}",
    "x-api-key: {{ secrets['API_KEY'] }}",
    'curl -H "x-api-key: $(cat $HOME/.config/key)" https://api.example.com',
    'curl -H "x-api-key: $(op read op://vault/item/field)" https://api.example.com',
    'curl -H "Authorization: Bearer $(gh auth token)" https://api.example.com',
    "x-api-key: $(vault kv get -field=token secret/svc)",
    'req.Header.Set("Authorization: Bearer %s", tok)',
    r'Authorization: Bearer {session.value}\r\nContent-Length: 0',
    r'Authorization: Bearer {session.value}\r\n1_X.Trace: ok',
    r'rf"((?:Proxy-)?Authorization:\s*)([^\s\"\']+)"',
))


def test_reference_header_values_survive_terminal_and_file_reads():
    # Each line alone too: the blob's URLs skip the YAML pass a lone config line reaches.
    for text in (_REFERENCES, *_REFERENCES.splitlines()):
        for redacted in (
            redact_terminal_output(text, "cat deploy/config.txt", force=True),
            redact_sensitive_text(text, force=True, file_read=True),
            redact_sensitive_text(text, force=True),
        ):
            assert redacted == text


def test_literal_and_composite_header_values_stay_masked():
    literal = "opaqueLiteral0123456789abcdef"
    suffix = r"\r\nContent-Type: text/plain"
    masked = redact_sensitive_text(f"Proxy-Authorization: Bearer {literal}{suffix}", force=True)
    assert literal[:20] not in masked and masked.endswith(suffix)
    for text in (
        f"Authorization: Bearer {literal}",
        f"Authorization: `Bearer {literal}`",
        f"Authorization: Bearer ${{X}}{literal}",
        f'curl -H "x-api-key: {literal}" https://api.example.com',
        f'curl -H "x-api-key: $(echo {literal})" https://api.example.com',
        f'curl -H "x-api-key: ${{API_KEY:-{literal}}}" https://api.example.com',
        f'curl -H "x-api-key: $(printf {literal[:20]})" https://api.example.com',
        f"INFO upstream x-api-key: ${literal}",
    ):
        for redacted in (redact_sensitive_text(text, force=True),
                         redact_sensitive_text(text, force=True, file_read=True)):
            assert literal[:20] not in redacted, text


def test_substitution_whose_arguments_are_the_value_stays_masked():
    short = "ab-cd-ef-gh-ij-kl"  # no alnum run long enough to look opaque
    for text in (f'curl -H "x-api-key: $(printf {short})" https://api.example.com',
                 f"curl -H 'api-key: $(echo -n {short})' https://api.example.com",
                 f"x-api-key: $(printf %s {short})",
                 # A reader fed a literal through a redirect.
                 f'curl -H "x-api-key: $(cat <<<{short})" https://api.example.com',
                 f'curl -H "x-api-key: $(cat <<< {short})" https://api.example.com',
                 # A reader argument whose expansion carries a literal default.
                 f'curl -H "x-api-key: $(vault login ${{VAULT_TOKEN:-{short}}})" https://example.com',
                 # A secret tool's write/login operation takes the value itself as an argument;
                 # only a read-by-name operation is a reference.
                 f'curl -H "x-api-key: $(vault login {short})" https://example.com',
                 f'curl -H "x-api-key: $(gh auth login --with-token {short})" https://example.com',
                 f'curl -H "x-api-key: $(security add-generic-password -s svc -w {short})" https://example.com',
                 f'curl -H "x-api-key: $(vault read auth/token/lookup token={short})" https://example.com'):
        for redacted in (redact_sensitive_text(text, force=True),
                         redact_terminal_output(text, "cat run.sh", force=True)):
            assert short not in redacted, text
    # A template body that is a quoted literal, not a variable name, is the value.
    for text in (f"x-api-key: {{{{ '{short}' }}}}", f"x-api-key: {{{{ {short} }}}}"):
        assert short not in redact_terminal_output(text, "cat run.sh", force=True), text
