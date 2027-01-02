"""#109367: destructive shell verbs on the Hermes home or its protected stores reach the approval gate.

The file tools already refuse to write these stores (agent.file_safety); the terminal gate used to
auto-approve deleting, moving, truncating, or SQL-wiping them. Reads and copies OUT stay clean.
"""

import time

import pytest

from approval.detection.patterns import detect_dangerous_command


@pytest.fixture
def home(monkeypatch, tmp_path):
    path = tmp_path / "data"
    monkeypatch.setenv("HERMES_HOME", str(path))
    return str(path)


_DESTRUCTIVE = (
    "mv {h} /tmp/x",
    "mv {h}/ /tmp/x",
    "mv ~/.hermes ~/old",
    "rm -rf ~/.hermes/*",
    "rm {h}/state.db",
    "rm {h}/state.db-wal",
    'rm "$HERMES_HOME/state.db"',
    "rm -rf ~/.hermes/sessions",
    "unlink {h}/state.db",
    "shred -u {h}/state.db",
    "truncate -s0 {h}/state.db",
    "> {h}/state.db",
    "tee {h}/state.db </dev/null",
    "cp /dev/null {h}/state.db",
    # The destination may be followed by a redirection, pipe, comment or next line (#155452 review).
    "cp /tmp/state.db {h}/state.db 2>/dev/null",
    "cp /tmp/state.db {h}/state.db 2>&1",
    "cp /tmp/state.db {h}/state.db >/dev/null",
    "cp /tmp/state.db {h}/state.db | tee log",
    "cp /dev/null {h}/state.db # clear database",
    "cp {h}/state.db.bak {h}/state.db  # restore",
    "cp /tmp/state.db {h}/state.db\necho done",
    "dd if=/dev/zero of={h}/state.db",
    'sqlite3 {h}/state.db "delete from messages where 1=1"',
    'sqlite3 {h}/state.db "update messages set content=0"',
    "rm -rf {h}/vault",
    "sudo rm {h}/state.db",
    "cd /tmp && rm {h}/state.db-journal",
    "ls; mv {h}/sessions /tmp/s",
    "echo x | tee -a {h}/state.db",
    'sqlite3 {h}/state.db "vacuum"',
    'sqlite3 /tmp/empty.db ".backup {h}/state.db"',
    'sqlite3 /tmp/empty.db ".save \'{h}/state.db\'"',
    'sqlite3 /tmp/empty.db ".backup --async \'main\' {h}/state.db"',
    'sqlite3 /tmp/empty.db ".sav {h}/state.db"',
    'sqlite3 /tmp/empty.db ".backup \\"{h}/state.db\\""',
    'sqlite3 /tmp/empty.db ".backup \\"$HERMES_HOME/state.db\\""',
    'sqlite3 /tmp/empty.db ".backup file:{h}/state.db"',
    'sqlite3 /tmp/empty.db ".backup file://{h}/state.db"',
    'sqlite3 /tmp/empty.db ".backup \'file:{h}/state.db?mode=rwc\'"',
    "sqlite3 /tmp/empty.db $'.backup '\"{h}/state.db\"",
    "sqlite3 /tmp/empty.db <<'EOF'\n.backup {h}/state.db\nEOF",
    "sqlite3 /tmp/empty.db <<-EOF\n\t.timeout 100\n\t.save main '{h}/state.db'\n\tEOF",
    'sqlite3 {h}/state.db "update or replace messages set content=0"',
    'sqlite3 {h}/state.db "update messages as m set content=0"',
    "sqlite3 {h}/state.db <<'EOF'\ndelete from messages where 1=1;\nEOF",
    "sqlite3 {h}/state.db <<EOF\nupdate messages set content='';\nEOF",
)

_BENIGN = (
    "cp {h}/state.db /tmp/backup.db",
    "cp {h}/state.db /tmp/backup.db 2>/dev/null  # backup",
    "cp {h}/state.db {h}/state.db.bak 2>&1",
    "cp {h}/state.db /tmp/b.db\ncp {h}/state.db-wal /tmp/b.db-wal",
    'sqlite3 {h}/state.db "select count(*) from messages"',
    "sqlite3 {h}/state.db .schema",
    "cat {h}/state.db",
    "ls {h}",
    "cd {h} && git status",
    "rm {h}/cache/foo",
    "rm {h}/logs/agent.log",
    "mv {h}2 /tmp/x",
    "truncate -s0 {h}2/state.db",
    "rm ~/.hermes-backup/state.db",
    "mv {h}/skills/a {h}/skills/b",
    # A verb word that is data, not the command (searching transcripts, commit messages, prose).
    "grep -rl unlink {h}/sessions",
    'rg -n "mv " {h}/sessions/',
    "grep -c truncate {h}/sessions/s.jsonl",
    'git commit -m "{rm} {h}/state.db"',
    'echo "never {rm} {h}/state.db"',
    "man {rm} > {h}/sessions/x",
    # Neighbours of a store are not the store: the documented backup step and its cleanup.
    "cp {h}/state.db {h}/state.db.bak",
    "{rm} {h}/state.db.bak",
    "{rm} -f {h}/state.db.backup-20261101",
    "{rm} {h}/sessions-old.tar",
    "echo x | tee {h}/sessions-grep.txt",
    # Moving something INTO the home and the VACUUM INTO backup destroy nothing.
    "mv /tmp/skill {h}/",
    "mv /tmp/skill ~/.hermes",
    'sqlite3 {h}/state.db "VACUUM INTO \'/tmp/b.db\'"',
    'sqlite3 {h}/state.db "vacuum main into \'/tmp/b.db\'"',
    'sqlite3 {h}/state.db ".backup /tmp/copy.db"',
    'sqlite3 {h}/state.db ".backup main {h}/state.db.bak"',
    'sqlite3 {h}/state.db ".backup /tmp/state.db.backup" && ls -l /tmp/state.db.backup {h}/state.db',
    'sqlite3 {h}/state.db ".backup /tmp/s-$(date +%F).backup" && ls -l /tmp/s-$(date +%F).backup {h}/state.db',
    'sqlite3 {h}/state.db ".backup \'$dst.backup\'" && cmp "$dst".backup {h}/state.db',
    'sqlite3 {h}/state.db "pragma integrity_check" && ls -l /tmp/*.backup {h}/state.db',
    'sqlite3 /tmp/state.db.bac "attach \'{h}/state.db\' as live; select 1"',
    'sqlite3 {h}/state.db ".backup copy" "attach \'{h}/state.db\' as b"',
    'sqlite3 {h}/state.db <<< "select count(*) from messages"',
    'sqlite3 {h}/state.db ".backup \\"/tmp/copy.db\\""',
    'sqlite3 {h}/state.db ".backup file:/tmp/copy.db?mode=rwc"',
    'sqlite3 /tmp/a.db ".backup file:{h}/state.db.bak?mode=rwc"',
    "sqlite3 /tmp/a.db <<'EOF'\n.backup /tmp/copy.db\nEOF\nls -l {h}/state.db",
    "sqlite3 /tmp/a.db <<'EOF'\nselect 1;\nEOF\ncat > /tmp/notes.md <<DOC\nTo restore:\n.backup {h}/state.db\nDOC\n",
)


@pytest.mark.parametrize("template", _DESTRUCTIVE)
def test_destructive_verb_on_hermes_store_prompts(home, template):
    command = template.format(h=home, rm="r" + "m")
    dangerous, key, _ = detect_dangerous_command(command)
    assert dangerous is True, command
    assert key is not None


@pytest.mark.parametrize("template", _BENIGN)
def test_reads_and_unprotected_paths_stay_clean(home, template):
    command = template.format(h=home, rm="r" + "m")
    assert detect_dangerous_command(command) == (False, None, None), command


def test_repeated_verb_words_stay_linear(home):
    # The unanchored store rules rescanned from every repeated verb word (quadratic); anchored at a
    # command position they are tried only at command starts.
    command = "sqlite3 " * 8000 + home + "/state.db;x"
    started = time.monotonic()
    detect_dangerous_command(command)
    assert time.monotonic() - started < 6


def test_repeated_heredoc_lines_stay_linear(home):
    # The heredoc clause must not let the verb lookahead cross newlines (quadratic per line).
    command = "sqlite3 ~/.hermes/state.db <<E\n" * 1990
    started = time.monotonic()
    assert detect_dangerous_command(command)[0] is True
    assert time.monotonic() - started < 6


def test_repeated_heredocs_of_another_database_stay_linear(home):
    # The copy rule reads a heredoc once per opener, not again for every shorter spelling of the delimiter.
    command = ("sqlite3 a.db <<" + "E" * 200 + "\n") * 300
    started = time.process_time()
    detect_dangerous_command(command)
    assert time.process_time() - started < 6


@pytest.mark.parametrize("template", (
    "echo wiped > {h}/vault/vault.key",
    "cp /dev/null {h}/vault/vault.json.enc",
    "echo revoked | tee {h}/mcp-tokens/fixture.json",
))
def test_credential_tree_overwrites_prompt(home, template):
    # The file tools deny writes anywhere inside these protected credential trees;
    # an equivalent terminal overwrite must not silently bypass approval.
    command = template.format(h=home)
    dangerous, key, _ = detect_dangerous_command(command)
    assert dangerous is True, command
    assert key is not None



# (command with {p} for the target, target relative to the home)
_STORE_FILE_OVERWRITES = (
    ("echo wiped > {p}", "vault/vault.key"),
    ("cp /dev/null {p}", "vault/vault.json.enc"),
    ("echo revoked | tee {p}", "mcp-tokens/fixture.json"),
    ("cp /tmp/a {p}", "vault/key"),
    ("dd if=/dev/zero of={p}", "vault/vault.key"),
)
_STORE_NEIGHBOUR_WRITES = (
    ("echo x > {p}", "skills/x"),
    ("cp /tmp/a {p}", "skills/x"),
    ("echo x | tee {p}", "vaultish/x"),
    ("cp /tmp/a {p}", "vaultish/x"),
    ("echo x > {p}", "vault.md"),
    ("cp /tmp/a {p}", "vault.md"),
    ("echo x > {p}", "sessions/new.jsonl"),
    ("cp {p} /tmp/k", "vault/vault.key"),
)
_SHELL_HOMES = ("~/.hermes/{}", '"$HERMES_HOME/{}"')


@pytest.mark.parametrize("shell_home", _SHELL_HOMES)
@pytest.mark.parametrize(("template", "target"), _STORE_FILE_OVERWRITES)
def test_overwrite_inside_directory_store_prompts_for_shell_home(home, shell_home, template, target):
    # #155452 review: the overwrite rules matched only a directory store's root, never a file in it.
    command = template.format(p=shell_home.format(target))
    assert detect_dangerous_command(command)[0] is True, command


@pytest.mark.parametrize("shell_home", _SHELL_HOMES)
@pytest.mark.parametrize(("template", "target"), _STORE_NEIGHBOUR_WRITES)
def test_writes_beside_directory_stores_stay_clean(home, shell_home, template, target):
    command = template.format(p=shell_home.format(target))
    assert detect_dangerous_command(command) == (False, None, None), command
