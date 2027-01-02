"""Exercise file redaction through the same profile loaders and consumers used at runtime."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output
from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE as MASK
from agent.redaction.exact_stream import ExactValueStreamScrubber
from hermes_cli import env_loader
from hermes_constants import reset_hermes_home_override, set_hermes_home_override

VALUE = "sample-92837_test"
BODY = "YWJjZDEyMzQ1Njc4OTBhYmNk"


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.chdir(tmp_path)
    token = set_hermes_home_override(root)
    try:
        yield root
    finally:
        env_loader.reset_secret_source_cache(root)
        reset_hermes_home_override(token)


def load(home, *patterns, enabled=True):
    config = {"security": {"redact_secrets": enabled, "secret_file_patterns": list(map(str, patterns))}}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    env_loader.reset_secret_source_cache(home)
    env_loader.hydrate_profile_secret_sources(home)


def test_profile_credentials_and_rotation(home):
    path = home / ".env"
    path.write_text(f'API_TOKEN={VALUE}\nDB_PASSWORD="blue river mountain"\n', encoding="utf-8")
    (home / "auth.json").write_text('{"credentials": [{"access_token":"demo-value-723"}]}')
    load(home)
    assert redact_terminal_output(VALUE, "cut -d= -f2 .env") == MASK
    assert redact_sensitive_text("blue river mountain") == MASK
    assert redact_sensitive_text("demo-value-723") == MASK
    path.write_text("SECRET=ordinaryword\n")
    load(home)
    assert redact_sensitive_text(VALUE) == VALUE
    assert redact_sensitive_text("ordinaryword") == MASK


def test_no_implicit_sibling_user_or_cwd_scan(home, tmp_path):
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    (other / ".env").write_text(f"API_TOKEN={VALUE}\n")
    (tmp_path / ".netrc").write_text(f"machine example login user password {VALUE}\n")
    (tmp_path / ".env").write_text(f"DB_PASSWORD={VALUE}\n")
    load(home)
    assert redact_sensitive_text(VALUE) == VALUE


@pytest.mark.parametrize("enabled", [False, True])
def test_routed_homes_disagree_without_changing_process_env(home, enabled):
    other = home / "profiles" / "other"
    other.mkdir(parents=True)
    for profile, flag in [(home, enabled), (other, not enabled)]:
        (profile / ".env").write_text(f"DB_PASSWORD={VALUE}\n")
        load(profile, enabled=flag)
    for profile, flag in [(home, enabled), (other, not enabled), (home, enabled)]:
        token = set_hermes_home_override(profile)
        try:
            assert redact_sensitive_text(VALUE) == (MASK if flag else VALUE)
        finally:
            reset_hermes_home_override(token)


def test_metadata_and_comments_are_not_credentials(home, tmp_path):
    values = {"PASSWORD_POLICY": "strict-mode", "DB_PASSWORD_FILE": "/run/secrets/db_password",
              "PUBLIC_KEY": "public_key_2026", "TOKEN_ENDPOINT": "https://example.org/oauth/token",
              "MAX_TOKENS": "10000000", "AWS_REGION": "us-east-1", "SHORT_TOKEN": "abc"}
    (home / ".env").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    (tmp_path / ".netrc").write_text("# password placeholder\n")
    load(home, "~/.netrc")
    for value in [*values.values(), "placeholder"]:
        assert redact_sensitive_text(value) == value


@pytest.mark.parametrize("label", ["CERTIFICATE", "PUBLIC KEY", "PGP PUBLIC KEY BLOCK", "CERTIFICATE REQUEST"])
def test_public_armor_inside_and_outside_json(home, label):
    block = f"-----BEGIN {label}-----\n{BODY}\n-----END {label}-----"
    note = "first line\nsecond line"
    (home / "auth.json").write_text(json.dumps({"certificate": block, "notes": note}))
    path = home / "public.pem"
    path.write_text(block)
    load(home, path)
    for text in (note, BODY, block):
        assert redact_sensitive_text(text) == text


@pytest.mark.parametrize("label", ["OPENSSH PRIVATE KEY", "ENCRYPTED PRIVATE KEY", "PGP PRIVATE KEY BLOCK"])
def test_private_key_body_from_explicit_glob(home, label):
    (home / "private.pem").write_text(f"-----BEGIN {label}-----\n{BODY}\n-----END {label}-----")
    load(home, home / "*.pem")
    assert redact_sensitive_text(BODY) == MASK


@pytest.mark.parametrize(("filename", "line"), [
    (".npmrc", "//registry.npmjs.org/:_authToken="), (".netrc", "machine test login name password "),
    (".pgpass", "localhost:5432:*:postgres:"), (".env", "export CUSTOM_SECRET="),
    ("credentials", "aws_secret_access_key = "), ("hosts.yml", "  oauth_token: "),
])
def test_extra_credential_file(home, tmp_path, filename, line):
    path = tmp_path / filename
    path.write_text(line + VALUE + "\n")
    load(home, path)
    assert redact_sensitive_text(VALUE) == MASK


def test_userinfo_and_escaped_pgpass(home, tmp_path):
    (tmp_path / ".git-credentials").write_text(f"https://name:{VALUE}@example.org\n")
    (tmp_path / ".pgpass").write_text(r"localhost:5432:*:postgres:test\:passphrase")
    load(home, "~/.git-credentials", "~/.pgpass", "regex:[")
    assert redact_sensitive_text(VALUE) == MASK
    assert redact_sensitive_text("test:passphrase") == MASK


def test_ambiguous_password_and_split_opaque_values(home):
    (home / ".env").write_text(f"DB_PASSWORD=postgres\nAPI_TOKEN={VALUE}\n")
    load(home)
    raw = f"postgres postgresql mypostgres {VALUE}"
    expected = f"{MASK} postgresql mypostgres {MASK}"
    assert redact_sensitive_text(raw) == expected
    for split in range(len(raw) + 1):
        stream = ExactValueStreamScrubber()
        assert stream.feed(raw[:split]) + stream.feed(raw[split:]) + stream.flush() == expected


def test_message_shape_and_tool_pair(home):
    from persistence.sqlite.conversation._store.messages import _message_row_params

    (home / ".env").write_text(f"DB_PASSWORD=function\nSERVICE_PASSWORD=terminal\nOTHER_PASSWORD=12345678\nAPI_TOKEN={VALUE}\n")
    load(home)
    call = {"id": "call_12345678", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"function": VALUE})}}
    msg = {"tool_call_id": call["id"], "tool_name": "terminal", "content": VALUE}
    row = _message_row_params(None, "test", "assistant", msg, [call], 1.0, keep_reasoning=False)
    saved = json.loads(row[4])[0]
    assert row[2] == MASK
    assert saved["id"] == row[3] == call["id"]
    assert saved["function"]["name"] == row[5] == "terminal"
    assert json.loads(saved["function"]["arguments"]) == {"function": MASK}
    assert VALUE in call["function"]["arguments"]


def test_attachments_rejected_not_rewritten(home, monkeypatch):
    from hermes_cli import kanban_db as db

    (home / ".env").write_text(f"API_TOKEN={VALUE}\n")
    load(home)
    folder = home / "blobs"
    monkeypatch.setattr(db, "task_attachments_dir", lambda *a, **kw: folder)
    monkeypatch.setattr(db, "add_attachment", lambda *a, **kw: 1)
    payload = b"\x00\xff" + VALUE.encode()
    with pytest.raises(ValueError, match="redacted copy"):
        db.store_attachment_bytes(None, "test", "unsafe.bin", payload)
    assert not (folder / "unsafe.bin").exists()
    clean = b"\x00\xfforiginal-data"
    db.store_attachment_bytes(None, "test", "safe.bin", clean)
    assert (folder / "safe.bin").read_bytes() == clean
    src = home / "report"
    src.write_bytes(payload)
    dest = folder / "copy"
    with pytest.raises(db.ArtifactPreservationError, match="redacted copy"):
        db._copy_capped(src, dest, str(src))
    assert src.read_bytes() == payload and not dest.exists()


def test_worker_output_uses_the_bound_stream(home):
    from terminal_backends.environment_output import _BoundedOutputCollector

    (home / ".env").write_text(f"API_TOKEN={VALUE}\n")
    load(home)
    log = home / "spill.log"
    output = _BoundedOutputCollector(100, spill_path=log, scrubber=ExactValueStreamScrubber())
    output.append("-" * 120 + VALUE[:5])
    output.append(VALUE[5:] + "\n")
    output.render()
    output.close_spill()
    assert log.read_text() == "-" * 120 + MASK + "\n"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell handoff")
def test_shell_preserves_exports_and_private_modes(home, tmp_path):
    from terminal_backends.local import LocalEnvironment

    path = tmp_path / ".env"
    path.write_text(f"DB_PASSWORD=postgres\nAPI_TOKEN={VALUE}\n")
    load(home, path)
    shell = LocalEnvironment(cwd=str(tmp_path), timeout=10)
    try:
        assert shell.execute("export DATABASE_KIND=postgresql; export MY_COPY=$(cut -d= -f2 .env | tail -1)")["returncode"] == 0
        assert shell.execute('test "$DATABASE_KIND" = postgresql && test "$MY_COPY" = "$(cut -d= -f2 .env | tail -1)"')["returncode"] == 0
        snapshot = Path(shell._snapshot_path)
        assert not snapshot.stat().st_mode & 0o077
        assert VALUE not in snapshot.read_text()
    finally:
        shell.cleanup()


def test_disable_file_redaction_keeps_external_values(home):
    from agent.redact_secret_sources import publish_secret_source_values

    (home / ".env").write_text(f"API_TOKEN={VALUE}\n")
    load(home, enabled=False)
    external = "demo-external-4321"
    publish_secret_source_values(home, {"DB_PASSWORD": external}, origin="test-source")
    try:
        assert redact_sensitive_text(VALUE) == VALUE
        assert redact_sensitive_text(external) == MASK
    finally:
        publish_secret_source_values(home, {}, origin="test-source")


def test_profile_retirement_drops_file_values(home):
    from agent.redact_secret_sources import file_values
    from hermes_constants import hermes_home_key
    from home_retirement import release_idle, retire

    home = home / "profiles" / "retired"
    home.mkdir(parents=True)

    (home / ".env").write_text(f"DB_PASSWORD={VALUE}\n")
    load(home)
    key = hermes_home_key(home)
    assert VALUE in file_values(key)
    retire(home)
    release_idle()
    assert not file_values(key)


def test_stream_keeps_profile_and_word_boundaries(home):
    (home / ".env").write_text("DB_PASSWORD=postgres\n")
    load(home)
    stream = ExactValueStreamScrubber()
    token = set_hermes_home_override(home / "other")
    try:
        raw = "postgresql postgres mypostgres postgres"
        assert "".join(stream.feed(c) for c in raw) + stream.flush() == f"postgresql {MASK} mypostgres {MASK}"
    finally:
        reset_hermes_home_override(token)


def test_sensitive_fields_only_and_no_unbounded_globs(home, tmp_path):
    (home / "auth.json").write_text(json.dumps({"description": "a" * 8192, "privateKey":
        f"-----BEGIN PRIVATE KEY-----\n{BODY}\n-----END PRIVATE KEY-----"}))
    (tmp_path / "example.env").write_text(f"API_TOKEN={VALUE}\n")
    load(home, "*.env", tmp_path / "**" / "*.env", "regex:[")
    assert redact_sensitive_text(BODY) == MASK
    assert redact_sensitive_text(VALUE) == VALUE
    assert redact_sensitive_text("a" * 8192) == "a" * 8192


def test_reload_is_per_home_not_per_output(home, monkeypatch):
    from agent import credential_values

    (home / ".env").write_text(f"API_TOKEN={VALUE}\n")
    load(home)
    with monkeypatch.context() as scoped:
        scoped.setattr(credential_values, "read_credential_file", lambda *_: pytest.fail("reopened credential file"))
        env_loader.hydrate_profile_secret_sources(home)
        assert redact_sensitive_text(VALUE) == MASK
    (home / ".env").unlink()
    load(home)
    assert redact_sensitive_text(VALUE) == VALUE


def test_basic_auth_and_mixed_private_and_public_blocks(home):
    private = f"-----BEGIN PRIVATE KEY-----\n{BODY}\n-----END PRIVATE KEY-----"
    public = "Y3J0YWJjZAkyMzQ1Njc4OTBhYmNk"
    cert = f"-----BEGIN CERTIFICATE-----\n{public}\n-----END CERTIFICATE-----"
    (home / "auth.json").write_text(json.dumps({"private_key": private + "\n" + cert, "apiKey": VALUE}))
    load(home)
    assert redact_sensitive_text(VALUE) == MASK
    assert redact_sensitive_text(BODY) == MASK
    assert redact_sensitive_text(public) == public


def test_escaped_pgpass_and_literal_hash(home, tmp_path):
    path = tmp_path / ".pgpass"
    path.write_text(r"local\\:5432:db:alice:pass\:word987")
    (home / ".env").write_text('DB_PASSWORD="first # second"\n')
    load(home, path)
    assert redact_sensitive_text("first # second") == MASK
    assert redact_sensitive_text("pass:word987") == MASK
