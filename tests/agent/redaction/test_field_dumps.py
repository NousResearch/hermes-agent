"""Structured field dumps must mask values rather than type annotations (#157615)."""

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output

URL_LINE = "\nsee https://example.com/docs"


@pytest.mark.parametrize("secret_file", [False, True])
@pytest.mark.parametrize("prefix,value", [
    ('field password: CONCEALED = ', '"synthpass.d\'X9"'),
    ('field token: STRING = ', "'synthtok123'"),
    ('field token: STRING = ', 'synthtok123'),
    ('field api_key: STRING = ', '"synthkey789"'),
    ('db field token: STRING = ', '"synthtok123"'),
    ('5|      field password: CONCEALED = ', '"synthpass.d\'X9"'),
    ('field token: Optional[str] = ', '"synthtok123"'),
    ('field token: STRING = ', '<Zq8x>'),
    ('field password: ', '"quoted-direct"'),
    ('  field api_key:\tSTRING\t=\t', '"synthkey789"'),
    ('field password: CONCEALED = ', '"escaped\\\"secret"'),
    ('field password: CONCEALED = ', "'doubled''secret'"),
])
def test_mask_preserves_dump_format(prefix, value, secret_file):
    quote = value[0] if value[0] in "\"'" else ""
    marker = "«redacted-secret»" if secret_file else "***"
    expected = prefix + quote + marker + quote
    assert redact_sensitive_text(prefix + value, force=True, file_read=secret_file,
                                 secret_file=secret_file) == expected
    # The script that prints the dump: its output takes the code_file path, and a URL elsewhere
    # in the same output must not switch the pass off.
    assert redact_terminal_output(prefix + value + URL_LINE, "python dump.py", force=True) \
        == prefix + quote + "***" + quote + URL_LINE


@pytest.mark.parametrize("secret_file", [False, True])
@pytest.mark.parametrize("text", [
    "Secretary: J.Smith", "tokenizer: cl100k_base", "token: discussão", "author=Smith",
    "The Secretary: J.Smith signed the token: discussão", "debug: password is required",
    'Discuss field password: "not a structured dump"',
    'field tokenizer: STRING = "cl100k_base"',
    "field password:", "field token: STRING", "",
    'field password: CONCEALED = ""',
    'field password: CONCEALED = "${API_KEY}"',
    'field token: STRING = "${OPENAI_API_KEY}"',
    'field password: CONCEALED = "{{ .Values.dbPassword }}"',
    'field token: STRING = "true"',
    'field token: STRING = "<your token>"',
    'field token: STRING = <your token>',
    'field password: CONCEALED = ${API_KEY}',
    'field password: CONCEALED = "$DB_PASSWORD"',
    'field password: "***"', 'field password: "${PASSWORD}"',
    'field password: CONCEALED = "os.getenv(\'PASSWORD\')"',
    'field token: "CPU"', 'field token: STRING = "/home/user/token"',
])
def test_placeholders_and_prose_unchanged(text, secret_file):
    assert redact_sensitive_text(text, force=True, file_read=secret_file,
                                 secret_file=secret_file) == text
    assert redact_terminal_output(text + URL_LINE, "python dump.py", force=True) == text + URL_LINE
