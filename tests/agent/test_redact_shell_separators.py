"""Shell separators after a masked value (#162644): masking a secret must not swallow
the ``;``, ``|``, ``&&`` or ``)`` attached to it, or the approval card shows two
commands as one."""

import pytest

from agent.redact import redact_approval_display, redact_for_egress, redact_sensitive_text


@pytest.fixture(autouse=True)
def _ensure_redaction_enabled(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


@pytest.mark.parametrize("secret,masked", [
    ("S3cretPassw0rd!x", "***"),  # 16 chars: below the 18-char mask floor
    ("S3cretValue1234567890123", "S3cret...0123"),  # 24 chars: head/tail mask
])
@pytest.mark.parametrize("spaced", [False, True])
@pytest.mark.parametrize("text,expected,sep", [
    # ENV rows mask to ``***`` for either secret: the CFG pass re-masks the
    # head/tail mask the ENV pass leaves behind (pre-existing behaviour).
    ("export DB_PASSWORD={S}; rm -rf build", "export DB_PASSWORD=***; rm -rf build", ";"),
    ("export DB_PASSWORD={S}&& rm -rf build", "export DB_PASSWORD=***&& rm -rf build", "&&"),
    ("export DB_PASSWORD={S}|base64 -d", "export DB_PASSWORD=***|base64 -d", "|"),
    ("(export DB_PASSWORD={S}); rm -rf build", "(export DB_PASSWORD=***); rm -rf build", ")"),
    ('export DB_PASSWORD="{S}"; rm -rf build', 'export DB_PASSWORD="***"; rm -rf build', ";"),
    ("mysql --password={S}; rm -rf build", "mysql --password={M}; rm -rf build", ";"),
    ("vault login --token {S}; rm -rf build", "vault login --token {M}; rm -rf build", ";"),
    ("docker login -u admin -p {S}; rm -rf build", "docker login -u admin -p {M}; rm -rf build", ";"),
    ("docker login -u admin -p {S}|base64 -d", "docker login -u admin -p {M}|base64 -d", "|"),
    ("mysql --password={S}|base64 -d", "mysql --password={M}|base64 -d", "|"),
])
def test_shell_separator_after_a_masked_value_survives(text, expected, sep, secret, masked, spaced):
    """Masking a secret must not swallow the shell separator attached to it. The
    spaced rows are the control case (the issue's row 2 is the spaced form of the
    first row)."""
    if spaced:
        text = text.replace(sep, " " + sep, 1)
        expected = expected.replace(sep, " " + sep, 1)
    text = text.format(S=secret)
    expected = expected.format(M=masked)
    for out in (
        redact_sensitive_text(text, force=True),
        redact_for_egress(text),
        redact_approval_display(text, force=True),
    ):
        assert out == expected, out
        assert secret not in out


# Review-driven cases (round 2 of #162644): a separator is only a command
# boundary when it is UNQUOTED. A backslash escape, a quoted fragment, a
# command substitution or an unterminated quote keeps the separator inside the
# value, so the whole value must be masked; a namespaced config key is not
# shell text at all, so its ``;`` is part of the value. The 16-char secret
# masks to ``***``; ``HiddenTail`` must not survive anywhere.
@pytest.mark.parametrize("text,expected", [
    ("export DB_PASSWORD={S}\\;HiddenTail", "export DB_PASSWORD=***"),
    ('export DB_PASSWORD={S}";HiddenTail"', "export DB_PASSWORD=***"),
    ("export DB_PASSWORD=$(printf){S}", "export DB_PASSWORD=***"),
    ('export DB_PASSWORD="{S};HiddenTail', "export DB_PASSWORD=***"),
    # A namespaced config value and a flag value mask to head/tail, not ``***``:
    # the value is longer than the 18-char mask floor once the suffix joins it.
    ("spring.datasource.password={S};HiddenTail", "spring.datasource.password=S3cret...Tail"),
    ("mysql --password={S}\\;HiddenTail", "mysql --password=S3cret...Tail"),
    ("export DB_PASSWORD={S}\\|HiddenTail", "export DB_PASSWORD=***"),
    # Round-3 review cases: an escaped quote inside a double-quoted fragment, an
    # unterminated quote after an unquoted prefix (both quote styles), and a
    # nested substitution / arithmetic expansion all keep the separator inside
    # the value, so the whole value must be masked.
    ('export DB_PASSWORD=abc"{S}\\";HiddenTail"', "export DB_PASSWORD=***"),
    ('export DB_PASSWORD=abc"{S};HiddenTail', "export DB_PASSWORD=***"),
    ("export DB_PASSWORD=abc'{S};HiddenTail", "export DB_PASSWORD=***"),
    ("export DB_PASSWORD=$(echo$(printf)){S}", "export DB_PASSWORD=***"),
    ("export DB_PASSWORD=$((1+2)){S}", "export DB_PASSWORD=***"),
    ('mysql --password=abc"{S};HiddenTail', "mysql --password=abc\"S3...Tail"),
    ('mysql --password=abc"{S}\\";HiddenTail"', "mysql --password=abc\"S3...Tail"),
])
def test_shell_syntax_inside_a_value_is_masked_whole(text, expected):
    """A separator inside an escape, a quoted fragment, a substitution or an
    unterminated quote is literal, so the value is masked whole."""
    text = text.format(S="S3cretPassw0rd!x")
    for out in (
        redact_sensitive_text(text, force=True),
        redact_for_egress(text),
        redact_approval_display(text, force=True),
    ):
        assert out == expected, out
        assert "S3cretPassw0rd!x" not in out
        assert "HiddenTail" not in out


def test_separator_inside_a_nested_substitution_stays_masked():
    out = redact_sensitive_text("mysql --password=x$(a;b$(c)d)Suffix; rm -rf build", force=True)
    assert out == "mysql --password=x$(a;b...ffix; rm -rf build"


def test_separator_after_a_balanced_substitution_survives():
    out = redact_sensitive_text("export DB_PASSWORD=$(cmd'a;b'); rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"


def test_escaped_backtick_does_not_end_the_value():
    out = redact_sensitive_text("mysql --password=`a\\`b;HiddenTail", force=True)
    assert "HiddenTail" not in out
    assert ";" not in out


def test_separator_inside_a_parameter_expansion_stays_masked():
    out = redact_sensitive_text("export DB_PASSWORD=${TOKEN:-a;HiddenTail}", force=True)
    assert "HiddenTail" not in out
    assert ";" not in out


def test_mask_shaped_config_value_is_masked_whole():
    out = redact_sensitive_text("spring.datasource.password=Abcdef...wxyz;HiddenSecretTail", force=True)
    assert "HiddenSecretTail" not in out
    assert ";" not in out


def test_star_prefixed_config_value_is_masked_whole():
    out = redact_sensitive_text("spring.datasource.password=***;HiddenSecretTail", force=True)
    assert "HiddenSecretTail" not in out


def test_separator_inside_a_flag_parameter_expansion_stays_masked():
    out = redact_sensitive_text("mysql --password=x${A;HiddenTail}", force=True)
    assert "HiddenTail" not in out


def test_unterminated_nested_substitution_is_masked_whole():
    out = redact_sensitive_text("docker login -p x$(a$(b;HiddenTail", force=True)
    assert "HiddenTail" not in out


def test_escaped_paren_does_not_end_a_substitution():
    out = redact_sensitive_text("mysql --password=x$(a\\)b;HiddenTail", force=True)
    assert "HiddenTail" not in out


def test_deeply_nested_substitution_keeps_the_separator():
    out = redact_sensitive_text("mysql --password=x$(a$(b$(c)d)e)Suffix; rm -rf build", force=True)
    assert "Suffix" not in out
    assert out.endswith("; rm -rf build")


def test_paren_inside_a_parameter_expansion_does_not_split():
    for text in (
        "export DB_PASSWORD=x${A:-);HiddenTail}",
        "mysql --password=x${A:-);HiddenTail}",
        "export DB_PASSWORD=x${A:-);HiddenTail",
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out


def test_dotted_key_with_an_env_shaped_segment_is_masked_whole():
    out = redact_sensitive_text("spring.db_password=S3cretPassw0rd!x;HiddenTail", force=True)
    assert "HiddenTail" not in out
    assert ";" not in out


def test_quote_nested_in_a_substitution_does_not_split():
    for text in (
        'export DB_PASSWORD=x"a$(b"c;HiddenTail"d)e"',
        'mysql --password=x"a$(b"c;HiddenTail"d)e"',
        'export DB_PASSWORD=x"a`b;HiddenTail`c"',
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out


def test_url_values_are_masked_whole():
    for text in (
        "DB_PASSWORD=https://user:pass@host/db;HiddenTail",
        "DB_PASSWORD=https://h/cb?sig=Zq8x&HiddenTail=1",
        "mysql --password=https://user:pass@host/db;HiddenTail",
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out
        assert "pass@host" not in out


def test_literal_paren_in_double_quotes_keeps_the_separator():
    out = redact_sensitive_text('export DB_PASSWORD=x"a(b"; rm -rf build', force=True)
    assert out == 'export DB_PASSWORD=***; rm -rf build'


def test_quote_in_a_parameter_expansion_default_does_not_split():
    for text in (
        'export DB_PASSWORD=x"${A:-"};HiddenTail"',
        'mysql --password=x"${A:-"};HiddenTail"',
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out


def test_partial_key_matches_are_masked_whole():
    for text in (
        "spring.foo-PASSWORD=S3cretPassw0rd!x&HiddenTail",
        "my-db_password=S3cretPassw0rd!x;HiddenTail",
        "spring." + "a" * 60 + "PASSWORD=S3cretPassw0rd!x;HiddenTail",
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out


def test_ansi_c_quoted_values_are_masked_whole():
    for text in (
        "export DB_PASSWORD=x$'abc\\';HiddenTail'",
        "mysql --password=x$'abc\\';HiddenTail'",
        "export DB_PASSWORD=x$'abc;HiddenTail",
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out


def test_separator_after_a_closed_ansi_c_value_survives():
    out = redact_sensitive_text("export DB_PASSWORD=x$'abc'; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"


def test_repeated_ansi_c_fragments_keep_the_separator():
    out = redact_sensitive_text("export DB_PASSWORD=x" + "$'a'" * 50 + "; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"


def test_numeric_flag_value_with_a_separator_is_masked():
    for text in (
        "docker login -p 123456789; echo ok",
        "mysql --password=123456789; echo ok",
    ):
        out = redact_sensitive_text(text, force=True)
        assert "123456789" not in out
        assert "; echo ok" in out


def test_literal_braces_keep_the_separator():
    out = redact_sensitive_text("export DB_PASSWORD=a{bc; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"
    out = redact_sensitive_text("export DB_PASSWORD={abc}; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"


def test_pid_expansion_does_not_start_ansi_c_quoting():
    out = redact_sensitive_text("export DB_PASSWORD=x$$'a;HiddenTail'", force=True)
    assert "HiddenTail" not in out
    out = redact_sensitive_text("export DB_PASSWORD=x$$'ab'; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"


def test_quoted_fragments_in_the_tail_are_kept_verbatim():
    out = redact_sensitive_text("mysql --password=abc123;'done'", force=True)
    assert out == "mysql --password=***;'done'"
    out = redact_sensitive_text('docker login -p abc123;"done"', force=True)
    assert out == 'docker login -p ***;"done"'


def test_quoted_assignment_keeps_an_attached_quoted_tail():
    out = redact_sensitive_text('export DB_PASSWORD="abc";echo"done"', force=True)
    assert out == 'export DB_PASSWORD="***";echo"done"'
    out = redact_sensitive_text("export DB_PASSWORD='abc';echo'done'", force=True)
    assert out == "export DB_PASSWORD='***';echo'done'"


def test_mixed_quoted_unquoted_values_keep_the_separator():
    out = redact_sensitive_text('export DB_PASSWORD="abc"def;echo"done"', force=True)
    assert out == 'export DB_PASSWORD=***;echo"done"'
    out = redact_sensitive_text('export DB_PASSWORD="abc"def; rm -rf build', force=True)
    assert out == 'export DB_PASSWORD=***; rm -rf build'


def test_arithmetic_expansion_operators_are_not_separators():
    for text in (
        "export DB_PASSWORD=x$[1|2]HiddenTail",
        "export DB_PASSWORD=x$[1&2]HiddenTail",
        "export DB_PASSWORD=x$[1|HiddenTail",
        "mysql --password=x$[1|2]HiddenTail",
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out
    out = redact_sensitive_text("export DB_PASSWORD=x$[1|2]; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"


def test_literal_brackets_in_expansion_defaults_keep_the_separator():
    out = redact_sensitive_text("export DB_PASSWORD=x${A:-[}; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"
    out = redact_sensitive_text("export DB_PASSWORD=x${A:-{}}; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"
    out = redact_sensitive_text("export DB_PASSWORD=x$[a[1]+2]HiddenTail", force=True)
    assert "HiddenTail" not in out


def test_literal_parens_in_expansion_defaults_keep_the_separator():
    out = redact_sensitive_text("export DB_PASSWORD=x${A:-(}; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"
    out = redact_sensitive_text("export DB_PASSWORD=x${A:-a(b)c}; rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"


def test_comment_inside_a_substitution_is_masked_whole():
    for text in (
        "export DB_PASSWORD=$(a;#)b;HiddenTail",
        "export DB_PASSWORD=$(a&&#)b;HiddenTail",
    ):
        out = redact_sensitive_text(text, force=True)
        assert "HiddenTail" not in out
    out = redact_sensitive_text("export DB_PASSWORD=$(a#b;c); rm -rf build", force=True)
    assert out == "export DB_PASSWORD=***; rm -rf build"
