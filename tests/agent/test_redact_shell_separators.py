"""Shell separators after a masked value (#162644): on an approval surface, masking a
secret must not swallow the ``;``, ``|``, ``&&`` or ``)`` attached to it, or the card
shows two commands as one. Nothing after a separator that is NOT a command boundary
may leak, on the card or anywhere else."""

import pytest

from agent.redact import redact_approval_display, redact_sensitive_text

S = "S3cretPassw0rd!x"  # 16 chars: below the 18-char mask floor, so it masks to ``***``


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("text,expected", [
    (f"export DB_PASSWORD={S}; rm -rf build", "export DB_PASSWORD=***; rm -rf build"),
    (f"export DB_PASSWORD={S}&& rm -rf build", "export DB_PASSWORD=***&& rm -rf build"),
    (f"export DB_PASSWORD={S}|base64 -d", "export DB_PASSWORD=***|base64 -d"),
    (f"(export DB_PASSWORD={S}); rm -rf build", "(export DB_PASSWORD=***); rm -rf build"),
    (f'export DB_PASSWORD="{S}"; rm -rf build', "export DB_PASSWORD=***; rm -rf build"),
    (f"export api_token={S};ls", "export api_token=***;ls"),
    (f"mysql --password={S}; rm -rf build", "mysql --password=***; rm -rf build"),
    (f"vault login --token {S}; rm -rf build", "vault login --token ***; rm -rf build"),
    (f"docker login -u admin -p {S}|base64 -d", "docker login -u admin -p ***|base64 -d"),
    (f"export DB_PASSWORD={S} ; rm -rf build", "export DB_PASSWORD=*** ; rm -rf build"),  # control
    ("export DATABASE_PASSWORD=pg://u:S;rm -rf build", "export DATABASE_PASSWORD=***;rm -rf build"),
    ("export DATABASE_PASSWORD=pg://u:S|base64 -d", "export DATABASE_PASSWORD=***|base64 -d"),
    ("mysql --password=;rm -rf build", "mysql --password=;rm -rf build"),
    ("export DB_PASSWORD=${UNSET:-abc;HiddenTail", "export DB_PASSWORD=***"),  # unclosed: no boundary
    ("export DB_PASSWORD=${A:-x;${B:-S3cretTail", "export DB_PASSWORD=***"),
])
def test_approval_card_keeps_the_separator_after_a_masked_value(text, expected):
    assert redact_approval_display(text, force=True) == expected


@pytest.mark.parametrize("text", [
    f"export DB_PASSWORD={S}\\;HiddenTail",
    f'export DB_PASSWORD={S}";HiddenTail"',
    f'export DB_PASSWORD=abc"{S};HiddenTail',
    f"export DB_PASSWORD=abc'{S};HiddenTail",
    f"export DB_PASSWORD=$((1+2)){S}",
    f"export DB_PASSWORD=$(echo$(printf)){S}",
    f"export DB_PASSWORD=$(printf){S}",
    f"mysql --password={S}\\;HiddenTail",
    f'mysql --password=abc"{S};HiddenTail',
])
def test_a_separator_that_is_not_a_command_boundary_never_leaks_the_value(text):
    # Outside an approval surface even an unquoted ``;`` may be part of the secret (a config line).
    config = [redact_sensitive_text(f"{k}={S};HiddenTail", force=True) for k in ("DB_PASSWORD", "spring.datasource.password")]
    for out in (redact_approval_display(text, force=True), redact_sensitive_text(text, force=True), *config):
        assert S not in out and "HiddenTail" not in out, out


def test_approval_card_never_leaks_a_separator_inside_an_expansion():
    # The ``;`` sits inside ``${...}``: it is part of the default value, not a command boundary.
    out = redact_approval_display("export DB_PASSWORD=${UNSET:-abc;HiddenTail}", force=True)
    assert "HiddenTail" not in out and "abc" not in out, out


def test_approval_card_keeps_the_boundary_after_a_literal_brace_in_a_substitution():
    # A bare ``{`` is an ordinary argument, not a frame: the ``)`` still closes
    # the substitution, so the command after the ``;`` stays a separate command.
    out = redact_approval_display("export DB_PASSWORD=$(cat{)}S3cretPassw0rd!x; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build", out


def test_approval_card_never_leaks_a_separator_after_a_mismatched_delimiter():
    # A ``)`` inside ``${...}`` does not close the expansion, so the ``;`` after
    # it is still part of the default value, not a command boundary.
    for text in ("export DB_PASSWORD=${UNSET:-x);HiddenTail}",
                 "mysql --password=${UNSET:-x);HiddenTail}"):
        out = redact_approval_display(text, force=True)
        assert "HiddenTail" not in out, out


def test_approval_card_masks_a_second_assignment_glued_after_the_first():
    out = redact_approval_display("export DB_PASSWORD=First9Secret;DB_PASSWORD=Second9Secret", force=True)
    assert out == "export DB_PASSWORD=***;DB_PASSWORD=***", out


def test_prose_questions_keep_whole_value_masking():
    # Clarify questions are prose, not shell: a ``;`` in a quoted config value is part of it.
    out = redact_approval_display("DB_PASSWORD=abc;HiddenTail", force=True, prose=True)
    assert "HiddenTail" not in out and "abc" not in out, out


def test_approval_card_masks_a_glued_assignment_after_an_already_masked_one():
    # The first value is already a marker, so its own pass leaves the match alone;
    # the glued second assignment is a separate command and still has to mask.
    out = redact_approval_display("export DB_PASSWORD=***;DB_PASSWORD=Second9Secret", force=True)
    assert "Second9Secret" not in out, out


def test_approval_card_masks_a_long_chain_of_glued_assignments():
    chain = "export " + ";".join(f"DB_PASSWORD=SecretValue{i}" for i in range(12))
    out = redact_approval_display(chain, force=True)
    assert "SecretValue" not in out, out


def test_approval_card_masks_a_long_chain_joined_by_double_ampersands():
    chain = "export " + "&&".join(f"DB_PASSWORD=SecretValue{i}" for i in range(12))
    out = redact_approval_display(chain, force=True)
    assert "SecretValue" not in out, out


def test_approval_card_masks_a_flag_value_expansion_default():
    # ``${UNSET:-…}`` is not a variable reference: the literal is the value when unset.
    out = redact_approval_display("mysql --password=${UNSET:-LiteralSecret}", force=True)
    assert "LiteralSecret" not in out, out
    # A pure reference still only names a variable, so it stays as written.
    assert redact_approval_display("mysql --password=$DB_PASS", force=True) == "mysql --password=$DB_PASS"
    assert redact_approval_display("mysql --password=${DB_PASS}", force=True) == "mysql --password=${DB_PASS}"


def test_approval_card_masks_a_literal_expansion_nested_in_a_reference():
    # A reference-shaped shell around an expansion is not a reference: the nested
    # literal is a value, whether it rides in a path suffix or a subscript.
    for text in ("mysql --password=$HOME/${UNSET:-LiteralSecret}",
                 "mysql --password=${ARR[${UNSET:-LiteralSecret}]}"):
        out = redact_approval_display(text, force=True)
        assert "LiteralSecret" not in out, out
    # An ordinary path suffix and a plain subscript still only name a variable.
    assert redact_approval_display("cmd --password $HOME/.ssh/agent.sock", force=True) == "cmd --password $HOME/.ssh/agent.sock"
    assert redact_approval_display("mysql --password=${ARR[0]}", force=True) == "mysql --password=${ARR[0]}"



_PREFIXES = ("export DB_PASSWORD=", "export DATABASE_PASSWORD=", "mysql --password=", "docker login -u a -p ")
# (value, the separator is a real boundary): ``{S}`` is the secret, ``{sep}`` the separator under
# test (``{esc}`` backslash-escaped) and ``{T}`` the rest of a value that an unclosed quote or
# expansion keeps going.
_SHAPES = [
    ("{S}{sep}", True), ("pg://u:{S}{sep}", True), ('"{S}"{sep}', True), ("{sep}", True),
    ("$(cat{{)}}{S}{sep}", True), ("${{UNSET:-{S}}}{sep}", True),
    ("${{UNSET:-abc{sep}{T}", False), ("${{A:-x{sep}${{B:-{T}", False), ("${{UNSET:-x){sep}{T}}}", False),
    ("$(echo{sep}{T}", False), ('"{S}{sep}{T}', False), ("'{S}{sep}{T}", False), ("{S}{esc}{T}", False),
]


@pytest.mark.parametrize("prefix", _PREFIXES)
@pytest.mark.parametrize("sep", [";", "|", "&", "&&", "||"])
@pytest.mark.parametrize("shape,boundary", _SHAPES)
def test_approval_card_masks_every_secret_and_keeps_every_real_boundary(prefix, sep, shape, boundary):
    # One rule: an unquoted, unexpanded ; | & ends the value; inside an unclosed quote or
    # expansion nothing does (the shell rejects it), so the whole remainder stays masked.
    esc = "".join("\\" + c for c in sep)
    text = prefix + shape.format(S=S, T="HiddenTail", sep=sep, esc=esc) + "rm -rf build"
    out = redact_approval_display(text, force=True)
    assert S not in out and "HiddenTail" not in out, out
    assert (sep + "rm -rf build" in out) is boundary, out
