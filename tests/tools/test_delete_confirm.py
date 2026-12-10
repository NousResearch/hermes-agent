"""F4 tests: double-confirmation nonce for irreversible deletes (trash OFF).

Ported from fix-storage's double-press confirm (govijr/fix-storage @ c5911bb, MIT).
"""

import json
import re
import subprocess
import time

import pytest

from tools import delete_confirm as dc
from tools.delete_confirm import (
    consume_nonce,
    issue_nonce,
    request_confirmation,
    split_delete_confirm,
)
from tools.file_operations import ShellFileOperations
from tools.trash import ENV_DIR, ENV_ENABLED

NONCE_RE = re.compile(r"# confirm=([0-9a-f]{16})")


class _SubprocessEnv:
    """Minimal local backend: runs each command for real via bash, so the
    delete snippets execute exactly as in production without the
    LocalEnvironment home_io_guard (this repo lives under the real Hermes home)."""

    env_type = "local"

    def __init__(self, cwd: str):
        self.cwd = cwd

    def execute(self, command, cwd=None, timeout=None, stdin_data=None):
        import base64
        import sys
        m = re.match(
            r"^\S+ -c \"import base64; exec\(base64\.b64decode\('([A-Za-z0-9+/=]+)'\)\.decode\(\)\)\"$",
            command)
        if m:  # _exec_python_snippet: run the real snippet with the real interpreter
            snippet = base64.b64decode(m.group(1)).decode("utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", snippet], cwd=cwd or self.cwd,
                capture_output=True, text=True, errors="replace", timeout=timeout or 120,
                check=False)
        else:
            proc = subprocess.run(
                ["bash", "-c", command], cwd=cwd or self.cwd,
                capture_output=True, text=True, errors="replace", timeout=timeout or 120,
                check=False)
        return {"returncode": proc.returncode,
                "output": (proc.stdout or "") + (proc.stderr or "")}


@pytest.fixture()
def ops(tmp_path):
    return ShellFileOperations(_SubprocessEnv(str(tmp_path)), cwd=str(tmp_path))


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(ENV_ENABLED, raising=False)
    monkeypatch.delenv(ENV_DIR, raising=False)
    dc._PENDING.clear()
    yield
    dc._PENDING.clear()


def _hard_delete_env(monkeypatch):
    """Trash OFF -> every delete_file is irreversible and needs the F4 nonce."""
    monkeypatch.setenv(ENV_ENABLED, "0")


# --- unit: nonce store -------------------------------------------------------

def test_issue_and_consume_nonce():
    n = issue_nonce("/tmp/a.txt")
    assert re.fullmatch(r"[0-9a-f]{16}", n)
    assert consume_nonce("/tmp/a.txt", n) is True
    # single-use: second consume fails
    assert consume_nonce("/tmp/a.txt", n) is False


def test_consume_wrong_nonce_keeps_pending():
    n = issue_nonce("/tmp/a.txt")
    assert consume_nonce("/tmp/a.txt", "0" * 16) is False
    assert consume_nonce("/tmp/a.txt", None) is False
    assert consume_nonce("/tmp/a.txt", n) is True


def test_nonce_bound_to_path():
    n = issue_nonce("/tmp/a.txt")
    assert consume_nonce("/tmp/other.txt", n) is False
    assert consume_nonce("/tmp/a.txt", n) is True


def test_nonce_expires(monkeypatch):
    n = issue_nonce("/tmp/a.txt")
    real = time.monotonic
    monkeypatch.setattr(dc.time, "monotonic", lambda: real() + dc.NONCE_TTL_SECONDS + 1)
    assert consume_nonce("/tmp/a.txt", n) is False


def test_request_confirmation_embeds_fresh_nonce():
    msg = request_confirmation("/tmp/a.txt")
    m = NONCE_RE.search(msg)
    assert m, msg
    assert "Nothing was deleted" in msg
    assert consume_nonce("/tmp/a.txt", m.group(1)) is True


def test_split_delete_confirm():
    assert split_delete_confirm("/tmp/x.txt  # confirm=deadbeef12ab34cd") == (
        "/tmp/x.txt", "deadbeef12ab34cd")
    assert split_delete_confirm("/tmp/x.txt") == ("/tmp/x.txt", None)
    # a '#' that is not a confirm suffix stays part of the path
    assert split_delete_confirm("/tmp/a # b.txt") == ("/tmp/a # b.txt", None)
    # non-hex token is not treated as a nonce
    assert split_delete_confirm("/tmp/x.txt # confirm=zzz") == ("/tmp/x.txt # confirm=zzz", None)


# --- unit: parser ------------------------------------------------------------

def test_parser_extracts_confirm_on_delete():
    from tools.patch_parser import parse_v4a_patch, OperationType
    ops, err = parse_v4a_patch("*** Delete File: /tmp/x.txt  # confirm=deadbeef12ab34cd\n")
    assert err is None
    assert len(ops) == 1
    assert ops[0].operation is OperationType.DELETE
    assert ops[0].file_path == "/tmp/x.txt"
    assert ops[0].confirm == "deadbeef12ab34cd"


def test_parser_without_confirm():
    from tools.patch_parser import parse_v4a_patch
    ops, err = parse_v4a_patch("*** Delete File: /tmp/x.txt\n")
    assert err is None and ops[0].confirm is None
    ops, err = parse_v4a_patch("*** Update File: /tmp/x.txt\n@@ -1 +1 @@\n-a\n+b\n")
    assert err is None and ops[0].confirm is None


def test_guard_paths_strip_confirm():
    import tools.file_tools as ft
    from tools.delete_confirm import split_delete_confirm
    patch = "*** Delete File: /tmp/x.txt  # confirm=deadbeef12ab34cd\n"
    cleaned = [
        (split_delete_confirm(m.group(3))[0] if m.group(2) == "Delete" else m.group(3),
         m.group(2) in ("Update", "Add"))
        for m in ft._V4A_SINGLE_HEADER_RE.finditer(patch)
    ]
    assert cleaned == [("/tmp/x.txt", False)]


# --- integration: delete_file with trash OFF ---------------------------------

def test_irreversible_delete_requires_nonce(ops, tmp_path, monkeypatch):
    _hard_delete_env(monkeypatch)
    f = tmp_path / "victim.txt"
    f.write_text("data", encoding="utf-8")

    r1 = ops.delete_file(str(f))
    assert r1.error and "IRREVERSIBLE DELETE" in r1.error
    assert f.exists(), "first call must not delete"

    nonce = NONCE_RE.search(r1.error).group(1)

    # wrong nonce: still not deleted
    r2 = ops.delete_file(str(f), confirm="0" * 16)
    assert r2.error and "Invalid or expired" in r2.error
    assert f.exists()

    # correct nonce: hard delete happens
    r3 = ops.delete_file(str(f), confirm=nonce)
    assert r3.error is None, r3.error
    assert not f.exists()

    # nonce is single-use: replaying it fails
    f.write_text("again", encoding="utf-8")
    r4 = ops.delete_file(str(f), confirm=nonce)
    assert r4.error and "Invalid or expired" in r4.error
    assert f.exists()


def test_trash_enabled_needs_no_nonce(ops, tmp_path, monkeypatch):
    monkeypatch.setenv(ENV_ENABLED, "1")
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "trash"))
    f = tmp_path / "keep.txt"
    f.write_text("data", encoding="utf-8")
    r = ops.delete_file(str(f))  # no confirm at all
    assert r.error is None
    assert r.warning and "moved to trash" in r.warning
    assert not f.exists()


def test_pending_nonce_dies_with_process_store(ops, tmp_path, monkeypatch):
    """Fail-closed: a nonce issued in another process (store reset) is invalid."""
    _hard_delete_env(monkeypatch)
    f = tmp_path / "v.txt"
    f.write_text("x", encoding="utf-8")
    n = issue_nonce(str(f))
    dc._PENDING.clear()  # simulate fresh process
    r = ops.delete_file(str(f), confirm=n)
    assert r.error and "Invalid or expired" in r.error
    assert f.exists()


class _ReadOK:
    """read_file_raw stub: the real one probes via bash ``[ -f ]``, which does not
    resolve Windows paths under git-bash — irrelevant to what F4 tests here."""
    error = None
    content = "hello\n"
    _too_large = False


class _OpsWithRead:
    def __init__(self, inner):
        self._inner = inner

    def read_file_raw(self, path):
        return _ReadOK()

    def delete_file(self, path, confirm=None):
        return self._inner.delete_file(path, confirm=confirm)


def test_apply_delete_passes_confirm(tmp_path, monkeypatch):
    """End-to-end through the V4A patch apply path."""
    _hard_delete_env(monkeypatch)
    from tools.patch_parser import _apply_delete, PatchOperation, OperationType
    f = tmp_path / "patchme.txt"
    f.write_text("hello\n", encoding="utf-8")
    ops = _OpsWithRead(ShellFileOperations(_SubprocessEnv(str(tmp_path)), cwd=str(tmp_path)))
    op = PatchOperation(operation=OperationType.DELETE, file_path=str(f))
    r1 = _apply_delete(op, ops)
    assert r1.ok is False and "IRREVERSIBLE DELETE" in (r1.payload or "")
    assert f.exists()
    nonce = NONCE_RE.search(r1.payload).group(1)
    op2 = PatchOperation(operation=OperationType.DELETE, file_path=str(f), confirm=nonce)
    r2 = _apply_delete(op2, ops)
    assert r2.ok, r2.payload
    assert not f.exists()
