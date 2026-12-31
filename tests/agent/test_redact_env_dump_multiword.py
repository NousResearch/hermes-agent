"""A credential whose value has a space in it is masked to the end of its line in env dumps and .env reads."""
import json

import pytest

from agent.redact import (
    _should_redact_assignment, redact_code_output, redact_for_egress, redact_terminal_output,
    register_vault_redaction_value)
from agent.redact_secret_sources import publish_secret_source_values, redact_secret_source_values
from agent.redaction.env_lines import mask_env_values_with_spaces
from hermes_constants import get_hermes_home

SECRET = "live-token-should-not-leak"
KEY_BODY = "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQC7VJTUt9Us8cKj"


@pytest.mark.parametrize("command", ["env", "printenv", "export", "cat .env", "cat ~/.bashrc"])
@pytest.mark.parametrize("line", [
    f'N8N_MCP_AUTHORIZATION="Bearer {SECRET}"',
    f"N8N_MCP_AUTHORIZATION=Bearer {SECRET}",
    f"export N8N_MCP_AUTHORIZATION='Bearer {SECRET}'",
    f'declare -x N8N_MCP_AUTHORIZATION="Bearer {SECRET}"',
    f"DB_PASSWORD=first {SECRET}",
    f'export DB_PASSWORD="first {SECRET}"',
    f'PGPASSWORD="first {SECRET}"',
    f'MY_TOKEN="Bearer {SECRET}"',
    # An escaped or unclosed quote does not end the value, nor does text after the closing quote.
    f'DB_PASSWORD="first\\" {SECRET}"',
    f'DB_PASSWORD="first {SECRET}',
    f'DB_PASSWORD="first" {SECRET}',
    f'DB_PASSWORD="first # {SECRET}"',
    f'DB_PASSWORD="no {SECRET}"',
    f"_API_SECRET=first {SECRET}",
    # A value may start with blanks: ``env`` prints them, and a .env reader drops them.
    f"DB_PASSWORD= first {SECRET}",
    f"DB_PASSWORD=\t first {SECRET}",
    f'DB_PASSWORD= "first {SECRET}"',
    # Under an AUTHORIZATION name a setting word or a scheme is one only while it stands alone.
    f"MCP_AUTHORIZATION=enabled {SECRET}",
    f"MCP_AUTHORIZATION=yes {SECRET}",
    f"MCP_AUTHORIZATION=Negotiate $2b$12${SECRET}",  # starts like a reference, is none
    f"MCP_AUTHORIZATION='true {SECRET}'",
    f"MCP_AUTHORIZATION=Negotiate {SECRET}",
    f'MCP_AUTHORIZATION="Basic {SECRET}"',
])
def test_value_is_masked_to_end_of_line(command, line):
    masked = redact_terminal_output(f"{line}\nPATH=/usr/bin\nHOME=/home/u", command, force=True)
    assert SECRET not in masked
    assert masked.endswith("\nPATH=/usr/bin\nHOME=/home/u")
    assert masked.split("=")[0] == line.split("=")[0]


@pytest.mark.parametrize("command", ["env", "printenv"])
@pytest.mark.parametrize("line", [
    f'DB_PASSWORD="yes"; {SECRET}',
    f'DB_PASSWORD="none", {SECRET} third',
    f"DB_PASSWORD='true'; {SECRET}",
])
def test_raw_env_value_that_opens_with_a_quoted_plain_word_is_masked_whole(command, line):
    # ``env`` prints the value raw: the quotes belong to it, so the first word is not the plain ``yes``.
    assert redact_terminal_output(f"{line}\nPATH=/usr/bin", command, force=True) == "DB_PASSWORD=***\nPATH=/usr/bin"


@pytest.mark.parametrize("command", [
    "printenv; cat .env", "printenv && cat .env", "env; cat ~/.bashrc",
    "cat .env\nenv", "cat .env\r\nenv", "cat .env; cd app\n  printenv | sort",
    # An apostrophe in a comment or a here-document opens no quote that would hide the later line.
    "cat .env # app's file\nprintenv", "cat .env\ncat > note.md <<EOF\ndon't\nEOF\nprintenv",
])
def test_env_dump_next_to_a_file_read_is_judged_as_raw_env(command):
    text = f'DB_PASSWORD=first # {SECRET}\nMY_SECRET="yes"; {SECRET}\nPATH=/usr/bin'
    assert redact_terminal_output(text, command, force=True) == "DB_PASSWORD=***\nMY_SECRET=***\nPATH=/usr/bin"


@pytest.mark.parametrize("command", ["cat .env\ncd app", "cat \\\n  .env", "grep \\\n  export .env", "awk '{\nenv\n}' .env", "cat .env\necho env"])
def test_file_read_of_several_lines_without_an_env_dump_keeps_its_comments(command):
    masked = redact_terminal_output("DB_PASSWORD=first  # rotate in May", command, force=True)
    assert masked == "DB_PASSWORD=***  # rotate in May"


@pytest.mark.parametrize("line", ["DB_PASSWORD=  # set in the vault", "DB_PASSWORD="])
def test_empty_file_value_gets_no_mask_from_the_line_pass(line):
    text = f"{line}\n\n# next section"
    assert "next section" in redact_terminal_output(text, "cat .env", force=True)
    assert mask_env_values_with_spaces(text, _should_redact_assignment, env_file=True) == text


def test_hash_starts_a_comment_only_after_one_word_in_a_file():
    line = f"DB_PASSWORD=first # {SECRET}"
    assert SECRET not in redact_terminal_output(line, "printenv", force=True)
    for value in ("first", '"first"'):
        masked = redact_terminal_output(f"export DB_PASSWORD={value}  # rotate in May", "cat .env", force=True)
        assert "first" not in masked and masked.endswith("  # rotate in May")
    # Text after a value of several words is hidden with it: an env file may give ``#`` no meaning there.
    assert SECRET not in redact_terminal_output(f"DB_PASSWORD=first second # {SECRET}", "cat .env", force=True)


@pytest.mark.parametrize("command", ["cat -n .env", "grep -n AUTH .env"])
def test_numbered_file_lines_are_masked(command):
    masked = redact_terminal_output(
        f'     5\tN8N_AUTHORIZATION="Bearer {SECRET}"\n6:N8N_AUTHORIZATION="Bearer {SECRET}"', command, force=True)
    assert SECRET not in masked


@pytest.mark.parametrize("command,line", [
    ("env", "SSH_AUTH_SOCK=/run/user/1000/keyring/ssh"),
    ("env", "SSH_AUTH_SOCK=/Users/anna/Library/Group Containers/agent.sock"),
    ("env", "OAUTH_AUTHORIZATION_ENDPOINT=https://login.example.test/authorize"),
    ("env", 'SSH_AUTH_SOCK="/run/user/1000/ssh" # forwarded'),
    ("env", "MAX_TOKENS=100 per request"),
    ("env", "KEY_NAME=My Laptop Key"),
    ("cat ~/.bashrc", "export SSH_AUTH_SOCK=$(gpgconf --list-dirs agent-ssh-socket)"),
    ("cat ~/.bashrc", "export SSH_AUTH_SOCK=$(ls -t $(find /tmp -name agent) | head -1)"),
    ("cat ~/.bashrc", "export AUTH_TOKEN=$OTHER && echo ok"),
    ("cat ~/.bashrc", 'export MCP_AUTHORIZATION="Bearer $MCP_TOKEN"'),
    ("cat ~/.bashrc", 'export MCP_AUTHORIZATION="Basic $(cat /run/basic-auth)"'),
    ("cat ~/.bashrc", 'export SSH_KEY="$HOME/.ssh/id_ed25519"; ssh-add "$SSH_KEY"'),
    ("cat ~/.bashrc", 'export SSH_KEY="$HOME"/.ssh/id_ed25519 # deploy key'),
])
def test_references_paths_and_settings_stay_readable(command, line):
    assert redact_terminal_output(line, command, force=True) == line


def test_crlf_file_keeps_its_settings_and_line_ends():
    text = f'AUTH_ENABLED=true\r\nDB_PASSWORD="first {SECRET}"\r\nPORT=80\r\n'
    assert redact_terminal_output(text, "cat .env", force=True) == (
        'AUTH_ENABLED=true\r\nDB_PASSWORD="***"\r\nPORT=80\r\n')


def test_registered_value_with_spaces_is_replaced_as_a_whole():
    value = "my vault pass phrase"
    register_vault_redaction_value(value)
    masked = redact_terminal_output(f"NOTE={value}\nDB_PASSWORD={value}", "env", force=True)
    assert "vault pass" not in masked and "phrase" not in masked
    assert masked.count("«redacted-vault-secret»") == 2


@pytest.mark.parametrize("command", ["env", "cat .env"])
@pytest.mark.parametrize("key", ["DB_PASSWORD", "GITHUB_TOKEN"])
@pytest.mark.parametrize("form", ["{} {}", '"{} {}"', "Bearer {} {}", "tok_{} {}", "Bearer tok_{} {}"])
def test_words_after_a_registered_value_are_masked(command, key, form):
    register_vault_redaction_value("made-up-registered-value")
    text = f"{key}={form.format('made-up-registered-value', SECRET)}\nNOTE=tok_made-up-registered-value tail note"
    masked = redact_terminal_output(text, command, force=True)
    assert SECRET not in masked and "made-up" not in masked
    assert masked.endswith("\nNOTE=tok_«redacted-vault-secret» tail note")


SETTINGS = ["enabled", "disabled", "required", "optional", "1", "0", "Basic", "Bearer", "Negotiate", '""', "''", '"enabled"']


@pytest.mark.parametrize("command", ["env", "cat .env", "python3 -c x"])
@pytest.mark.parametrize("value", [*SETTINGS, ""])
def test_authorization_setting_stays_readable(command, value):
    text = f"REQUIRE_AUTHORIZATION={value}\nPATH=/usr/bin\nAUTHORIZATION={value}\nHOME=/home/u"
    for end in ("\n", "\r\n", " \n"):  # execute_code judges the whole rest of the line
        shown = text.replace("\n", end)
        assert redact_terminal_output(shown, command, force=True) == shown
        assert redact_code_output(shown, force=True) == shown


def test_comment_after_one_word_under_an_authorization_name_is_kept():
    text = 'REQUIRE_AUTHORIZATION=enabled # note\nMCP_AUTHORIZATION=hunter2 # note\nMY_AUTHORIZATION="hunter2"  # note'
    assert redact_terminal_output(text, "cat .env", force=True) == (
        'REQUIRE_AUTHORIZATION=enabled # note\nMCP_AUTHORIZATION=*** # note\nMY_AUTHORIZATION="***"  # note')


@pytest.mark.parametrize("command", ["env", "cat .env"])
def test_authorization_has_to_be_a_word_of_its_own_in_the_name(command):
    text = "PREAUTHORIZATION=manual\nSKIP_REAUTHORIZATION=manual review"
    assert redact_terminal_output(text, command, force=True) == text
    assert redact_code_output(text, force=True) == text


@pytest.mark.parametrize("command,key", [
    ("env", "DB_PASSWORD"), ("env", "API_KEY"), ("env", "MCP_AUTHORIZATION"), ("cat ~/.bashrc", "MCP_AUTHORIZATION")])
@pytest.mark.parametrize("value", [
    'tool --password="first-part\n{}"',
    'tool --token "first-part\n{}"',
    'curl -H "x-api-key: \\\n{}"',
    '{{"a": 1, "api_key":\n"{}"}}',
], ids=["flag-equals", "flag-space", "header", "json"])
def test_flag_or_header_value_that_goes_on_below_a_masked_line_is_hidden(command, key, value):
    masked = redact_terminal_output(f"{key}={value.format(SECRET)}\nPATH=/usr/bin", command, force=True)
    assert SECRET not in masked and "first-part" not in masked
    assert masked.startswith(f"{key}=***") and masked.endswith("\nPATH=/usr/bin")


@pytest.mark.parametrize("command", ["env", "cat .env"])
@pytest.mark.parametrize("above", ["# sent as Authorization: Bearer", "# value for Authorization:", "MYSQL_ARGS=\"-u root --password=\""])
def test_credential_below_a_line_that_ends_in_a_flag_or_header_is_hidden(command, above):
    assert SECRET not in redact_terminal_output(f'{above}\nDB_PASSWORD="{SECRET}"\nPATH=/usr/bin', command, force=True)


def test_comment_kept_after_a_masked_word_is_masked_too():
    text = f"MCP_AUTHORIZATION=hunter2 # was --password={SECRET}"
    assert SECRET not in redact_terminal_output(text, "cat .env", force=True)


@pytest.mark.parametrize("form", ["Authorization: #{}", "--password #{}", "x-api-key: #{}", "host=db;user=u;password=first #{};Host=x"])
def test_text_after_a_hash_that_belongs_to_the_value_is_not_kept_as_a_comment(form):
    # On its own the text after the ``#`` reads as a comment, with its line it is the credential.
    masked = redact_terminal_output(f"MCP_AUTHORIZATION={form.format(SECRET)}\r\nPORT=80\r\n", "cat .env", force=True)
    assert masked == "MCP_AUTHORIZATION=***\r\nPORT=80\r\n"


def test_nested_token_under_an_authorization_name_keeps_no_part():
    assert redact_code_output(f"MCP_AUTHORIZATION=tool x API_TOKEN={SECRET}", force=True) == "MCP_AUTHORIZATION=***"


@pytest.mark.parametrize("line", ["AUTHORIZATION=", "AUTHORIZATION =", "AUTHORIZATION = ", "AUTHORIZATION=  # set in the vault"])
def test_empty_authorization_keeps_the_next_line(line):
    text = f"{line}\nPATH=/usr/bin"
    assert redact_terminal_output(text, "cat .env", force=True) == text


@pytest.mark.parametrize("quote", ['"', "'", ""])
@pytest.mark.parametrize("equals", ["=", " = "])
def test_bearer_token_in_a_chat_reply_is_still_found_by_the_bearer_sweep(quote, equals):
    text = f"run: export MCP_AUTHORIZATION{equals}{quote}Bearer {SECRET}{quote}"
    assert redact_for_egress(text) == text.replace(SECRET, "[redacted]")


@pytest.mark.parametrize("line", [
    json.dumps({"command": f'export MCP_AUTHORIZATION="Bearer {SECRET}"'}),
    json.dumps(json.dumps({"command": f'export MCP_AUTHORIZATION="Bearer {SECRET}"'})),
    f'MCP_AUTHORIZATION = f"Bearer {SECRET}"',
    f"MCP_AUTHORIZATION=$'Bearer {SECRET}'",
    f"MCP_AUTHORIZATION=`Bearer {SECRET}`",
], ids=["json", "json-in-json", "f-string", "ansi-c", "backtick"])
def test_bearer_token_behind_other_quotes_is_still_found_by_the_bearer_sweep(line):
    assert redact_for_egress(line) == line.replace(SECRET, "[redacted]")


@pytest.mark.parametrize("command", ["printenv -0", "cat /proc/self/environ"])
def test_masked_value_ends_at_its_nul_record(command):
    text = f"DB_PASSWORD=first {SECRET}\0MCP_AUTHORIZATION=Bearer {SECRET}\0NOTE=two words\0"
    assert redact_terminal_output(text, command, force=True) == "DB_PASSWORD=***\0MCP_AUTHORIZATION=***\0NOTE=two words\0"


def test_lines_with_the_same_name_keep_their_own_text():
    text = (f"MCP_AUTHORIZATION=enabled # dev\nMCP_AUTHORIZATION={SECRET} # prod\nMCP_AUTHORIZATION=off # test\n"
            f'export API_TOKEN=$OTHER\nexport API_TOKEN="first {SECRET}"')
    assert redact_terminal_output(text, "cat .env .env.prod", force=True) == (
        "MCP_AUTHORIZATION=enabled # dev\nMCP_AUTHORIZATION=*** # prod\nMCP_AUTHORIZATION=off # test\n"
        'export API_TOKEN=$OTHER\nexport API_TOKEN="***"')


@pytest.mark.parametrize("noise", ["\x1b[31mred\x1b[0m two", "zero\u200bwidth two"], ids=["colour", "invisible"])
def test_colour_on_one_line_leaves_the_masks_of_the_others_alone(noise):
    # The general passes run once: a second run over their result finds other flag values than the first one.
    text = f"NOTE={noise}\nalias m='mysql --password '\nMCP_AUTHORIZATION='{SECRET} tail'\n"
    masked = redact_terminal_output(text, "cat .env", force=True)
    assert SECRET not in masked and masked.startswith(f"NOTE={noise}\n")
    masked = redact_terminal_output(f"DB_PASSWORD={noise}\nMCP_\x1b[1mAUTHORIZATION={SECRET} tail", "env", force=True)
    assert masked == "DB_PASSWORD=***\nMCP_AUTHORIZATION=***"


def test_lines_with_the_same_name_are_all_masked_when_one_of_them_is_gone():
    # The header pass takes ``DB_PASSWORD=x`` for the token, so nobody can tell which line the rest belongs to.
    text = f"# sent as Authorization:\nDB_PASSWORD=x\nDB_PASSWORD=first {SECRET}\nDB_PASSWORD=yes"
    masked = redact_terminal_output(text, "cat .env", force=True)
    assert SECRET not in masked and masked.endswith("\nDB_PASSWORD=***\nDB_PASSWORD=***")


def test_blanks_before_a_masked_value_are_kept():
    assert redact_terminal_output(f"DB_PASSWORD= \tfirst {SECRET}", "env", force=True) == "DB_PASSWORD= \t***"


@pytest.mark.parametrize("value", [SECRET, f"Bearer {SECRET}", f"enabled {SECRET}", "hunter2"])
def test_authorization_credential_is_masked(value):
    for hide in (lambda t: redact_terminal_output(t, "env", force=True), lambda t: redact_code_output(t, force=True)):
        assert value.split()[-1] not in hide(f"MCP_AUTHORIZATION={value}\nPATH=/usr/bin")


def test_authorization_setting_from_a_secret_source_is_not_registered():
    publish_secret_source_values(get_hermes_home(), {
        "REQUIRE_AUTHORIZATION": "required", "AUTHORIZATION": "disabled", "MCP_AUTHORIZATION": "strict-mode"})
    text = "this field is required, that one is disabled"
    assert redact_secret_source_values(text) == text


def test_other_commands_keep_their_assignments():
    text = 'DESCRIPTION_AUTH_NOTE="see the docs for more"'
    assert redact_terminal_output(text, "cat notes.txt", force=True) == text


def test_lower_case_authorization_setting_is_not_a_credential_name():
    text = "authorization=required for all users"
    assert redact_terminal_output(text, "env", force=True) == text


@pytest.mark.parametrize("command", ["env", "cat .env"])
@pytest.mark.parametrize("quote", ['"', ""])
@pytest.mark.parametrize("end", ["-----END RSA PRIVATE KEY-----", ""], ids=["whole", "cut-off"])
def test_multiline_private_key_is_still_masked_whole(command, quote, end):
    text = (f"PATH=/usr/bin\nSSH_PRIVATE_KEY={quote}-----BEGIN RSA PRIVATE KEY-----\n{KEY_BODY}\n{KEY_BODY[::-1]}\n"
            f"{end}{quote if end else ''}")
    masked = redact_terminal_output(text, command, force=True)
    assert KEY_BODY not in masked and KEY_BODY[::-1] not in masked
    assert masked.startswith("PATH=/usr/bin\n")
