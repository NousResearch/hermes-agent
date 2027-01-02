"""The neutral helper modules: key parsing, error classification and user copy, transcript limits, holder identity, transcript rescue and the withheld-prompt helpers of ``session_rules.turns``.

The text rules and values are pinned, and so are two shapes: a contract error answers by its type before any text rule, the rescue file goes under the directory the caller passes.
"""

from __future__ import annotations

import errno
import json
import os
import sqlite3
import subprocess
import sys

import pytest

import process_identity
import storage_limits
import storage_user_copy
from persistence.core.errors import (
    CorruptStoreError,
    DeletedWalGeneration,
    DiskFull,
    MalformedSchema,
    NotFound,
    SearchIndexCorrupt,
    SessionRowMissing,
    StoreContention,
    StoreReplaced,
)
from persistence.core.keys import session_key_profile
from session_keys import profile_from_session_key
from session_rescue import divert_session_transcript_jsonl
from session_retention import remove_session_files
from storage_errors import (
    classify_persistence_error,
    is_disk_full_error,
    is_lasting_damage,
    is_lock_contention,
    is_malformed_db_error,
)


@pytest.mark.parametrize(("key", "keyed", "namespaced"), [
    ("agent:main:telegram:dm:1", "default", "default"),
    ("agent:main~:telegram:dm:1", "main", "main"),
    ("agent:work:telegram:dm:1", "work", "work"),
    ("agent:work", None, "work"),
    ("agent::x", None, "default"),
    ("hosted:room:1", None, None),
    ("", None, None),
    (None, None, None),
])
def test_a_session_key_names_its_profile(key, keyed, namespaced):
    assert session_key_profile(key) == keyed
    assert profile_from_session_key(key) == namespaced


@pytest.mark.parametrize(("error", "cause"), [
    (StoreContention("held"), "locked"),
    (DiskFull("no room"), "disk"),
    (CorruptStoreError("damaged"), "corrupt"),
    (SearchIndexCorrupt("index"), "fts_index"),
    (StoreReplaced("gone"), "replaced"),
    (DeletedWalGeneration("old wal"), "deleted_wal"),
    (SessionRowMissing("s1"), "session_row_missing"),
    # A contract error declaring no cause is classified by its text.
    (NotFound("session", "database is locked"), "locked"),
])
def test_a_contract_error_answers_by_its_type_first(error, cause):
    assert classify_persistence_error(error) == cause


@pytest.mark.parametrize(("error", "lasting"), [
    (CorruptStoreError("damaged"), True),
    (MalformedSchema("schema"), False),
    (SearchIndexCorrupt("index"), False),
    (StoreContention("held"), False),
])
def test_damage_hermes_repairs_itself_is_not_lasting(error, lasting):
    assert is_lasting_damage(error) is lasting


def test_a_declared_cause_outranks_the_text():
    # The text alone would read as lock contention.
    assert classify_persistence_error(CorruptStoreError("database is busy")) == "corrupt"
    assert is_lock_contention(CorruptStoreError("database is busy")) is False
    assert is_lock_contention(StoreContention("anything")) is True
    assert is_disk_full_error(DiskFull("anything")) is True


@pytest.mark.parametrize(("error", "cause"), [
    (None, "unknown"),
    (sqlite3.OperationalError("database is locked"), "locked"),
    ("database is busy", "locked"),
    (sqlite3.DatabaseError("database disk image is malformed"), "corrupt"),
    ("fts5: corruption found reading messages_fts_data", "fts_index"),
    ("FOREIGN KEY constraint failed", "session_row_missing"),
    ("session is being compressed", "compression"),
    ("Session 's1' is closed by compression", "compression_closed"),
    ("turn lease lost", "turn_lease"),
    ("holds a deleted state.db-wal inode", "deleted_wal"),
    ("state.db was replaced underneath the gateway", "replaced"),
    (OSError(errno.ENOSPC, "No space left on device"), "disk"),
    ("attempt to write a readonly database", "disk"),
    ("something else", "unknown"),
])
def test_other_errors_keep_the_text_rules(error, cause):
    assert classify_persistence_error(error) == cause


def test_lock_and_disk_full_predicates_on_raw_errors():
    assert is_lock_contention(sqlite3.OperationalError("database table is locked")) is True
    assert is_lock_contention("no such table: sessions") is False
    assert is_disk_full_error(OSError(errno.ENOSPC, "x")) is True
    assert is_disk_full_error("database or disk is full") is True
    assert is_disk_full_error(None) is False


def test_the_malformed_store_predicate():
    assert is_malformed_db_error(sqlite3.DatabaseError("database disk image is malformed")) is True
    assert is_malformed_db_error(sqlite3.OperationalError("malformed database schema (x)")) is True
    assert is_malformed_db_error(sqlite3.OperationalError("database is locked")) is False
    assert is_malformed_db_error(ValueError("database disk image is malformed")) is False


def test_rewind_restores_the_original_prompt_from_a_stored_veto():
    from session_rules.turns import typed_prompt_content

    row = {"display_metadata": {"withheld_prompt": "original ask"}}
    assert typed_prompt_content("[Message withheld: a pre_llm_call policy hook blocked it.]", row) == "original ask"


def test_storage_failure_copy_splits_a_full_disk_from_a_read_only_file():
    assert storage_user_copy.describe_storage_failure(DiskFull("no room")).code == "disk_full"
    assert storage_user_copy.describe_storage_failure("attempt to write a readonly database").code == "storage_readonly"
    assert storage_user_copy.describe_storage_failure(StoreContention("held")).code == "storage_locked"
    assert storage_user_copy.storage_failure_details("a  b\n" + "c" * 300, limit=10) == "a b ccc..."


@pytest.mark.parametrize(("cause", "advice"), [
    (None, "check the storage location"),
    ("OperationalError: database is locked", "another Hermes process"),
    ("sqlite3.OperationalError: locking protocol", "local disk"),
    ("OperationalError: disk I/O error", "network drive"),
    ("OperationalError: attempt to write a readonly database", "read-only"),
    ("DatabaseError: database disk image is malformed", "hermes sessions recover"),
    ("OSError: [Errno 28] No space left on device", "Free some disk space"),
    ("PermissionError: [Errno 13] Permission denied: '/x/state.db'", "hermes doctor --fix"),
])
def test_the_unavailable_notice_advises_for_the_last_open_failure(monkeypatch, cause, advice):
    monkeypatch.setattr(storage_user_copy, "_last_init_error", None)
    storage_user_copy.set_last_init_error(cause)
    text = storage_user_copy.format_session_db_unavailable("P", details=False)
    assert advice in text and "Details:" not in text
    detailed = storage_user_copy.format_session_db_unavailable("P", details=True)
    assert (f"Details: {cause}" in detailed) is (cause is not None)


@pytest.mark.parametrize(("configured", "limit"), [(None, 20_000), (5, 5), (0, 0), (-1, 20_000), ("x", 20_000)])
def test_transcript_limits_come_from_the_sessions_config(monkeypatch, configured, limit):
    import hermes_cli.config

    sessions = {} if configured is None else {"max_export_messages": configured, "max_resume_messages": configured}
    monkeypatch.setattr(hermes_cli.config, "load_config_readonly", lambda: {"sessions": sessions})
    assert storage_limits.resolved_max_export_messages() == limit
    assert storage_limits.resolved_max_resume_messages() == limit


def test_a_holder_is_dead_only_on_kernel_proof():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    stamped = f"pid={child.pid}{process_identity.holder_namespace_token()}:turn=t"
    assert process_identity.holder_process_is_dead(stamped) is True
    assert process_identity.holder_process_is_dead(f"pid={os.getpid()}{process_identity.holder_namespace_token()}") is False
    assert process_identity.holder_process_is_dead("") is False
    assert process_identity.holder_process_is_dead("pid=0") is False
    if process_identity._local_pid_namespace().supported:
        # Where PID namespaces exist, an unstamped or foreign holder is never probed.
        assert process_identity.holder_process_is_dead(f"pid={child.pid}:turn=t") is False
        assert process_identity.holder_process_is_dead(f"pid={child.pid}:pidns=1:turn=t") is False


# Each interpreter option that takes an operand, as the next token or attached to the short option. An attached
# operand holds a ``c`` and a separate one is a bare word, so a reader that does not know the option reads the operand
# as more options (and finds ``-c``) or as the program.
OPERAND_TAKING_OPTIONS = [
    ["-Q", "new"],
    ["-W", "ignore::DeprecationWarning"],
    ["-Werror::DeprecationWarning"],
    ["-X", "utf8"],
    ["-Xtracemalloc=5"],
    ["-Xc"],
    ["--check-hash-based-pycs", "always"],
    ["--jit", "on"],
]


@pytest.mark.parametrize("options", OPERAND_TAKING_OPTIONS)
def test_an_operand_taking_option_is_read_past_to_the_program(options):
    from gateway.status_inline_source import inline_source_flag_index

    inline = ["python", *options, "-c", "import os", "14980", "hermes", "gateway", "run"]
    assert inline_source_flag_index(inline) == len(options) + 1
    assert inline_source_flag_index(["python", *options, "-m", "hermes_cli.main", "gateway", "run"]) is None


def test_a_rescued_transcript_appends_under_the_callers_directory(tmp_path):
    sessions_dir = tmp_path / "rescue"
    assert divert_session_transcript_jsonl(" ", [{"role": "user"}], sessions_dir=sessions_dir) is None
    assert divert_session_transcript_jsonl("s1", [], sessions_dir=sessions_dir) is None
    assert not sessions_dir.exists()
    path = divert_session_transcript_jsonl(" s1 ", [{"role": "user", "content": "é"}, None, "plain"], sessions_dir=sessions_dir)
    assert path == sessions_dir / "s1.jsonl"
    divert_session_transcript_jsonl("s1", [{"role": "assistant"}], sessions_dir=sessions_dir)
    assert [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] == [
        {"role": "user", "content": "é"}, {"content": "plain"}, {"role": "assistant"}]


def _tree(root):
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("sid", ["../outside", "/{root}/outside", "./s1", "agent:main:legacy/session id",
                                 "./" + "\u6f22" * 96])
def test_a_rescued_transcript_of_a_path_shaped_id_stays_in_the_directory(tmp_path, sid):
    root = tmp_path / "root"  # the harness keeps its HERMES_HOME in tmp_path itself
    sid = sid.replace("/{root}", root.as_posix())
    sessions_dir = root / "sessions"
    divert_session_transcript_jsonl("s1", [{"role": "user"}], sessions_dir=sessions_dir)
    kept = (sessions_dir / "s1.jsonl").read_bytes()
    path = divert_session_transcript_jsonl(sid, [{"role": "user", "content": "kept"}], sessions_dir=sessions_dir)
    assert path.parent == sessions_dir and "kept" in path.read_text(encoding="utf-8")
    assert (sessions_dir / "s1.jsonl").read_bytes() == kept
    assert _tree(root) == {"sessions/s1.jsonl", f"sessions/{path.name}"}
    # Deleting the session finds the rescue under the name it was written to.
    remove_session_files(sessions_dir, [sid])
    assert not path.exists()


@pytest.mark.platforms("windows")
def test_a_rescued_transcript_of_an_id_with_colons_is_a_file_in_the_directory(tmp_path):
    root = tmp_path / "root"
    path = divert_session_transcript_jsonl("a:b:c", [{"role": "user", "content": "kept"}], sessions_dir=root / "sessions")
    assert _tree(root) == {f"sessions/{path.name}"}
