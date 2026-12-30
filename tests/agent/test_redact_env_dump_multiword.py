"""A credential whose value has a space in it is masked to the end of its line in env dumps and .env reads."""
import pytest

from agent.redact import _should_redact_assignment, redact_terminal_output, register_vault_redaction_value
from agent.redaction.env_lines import mask_env_values_with_spaces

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
