"""A transient read failure on auth.json must not degrade to an empty store.

``_load_auth_store`` treated every exception as corruption and returned
``{"version": ..., "providers": {}}``. This module does read-modify-write in
roughly fifteen places, so an ``OSError`` (EMFILE under fd exhaustion, EACCES,
EIO, a stalled mount) followed by any ``_save_auth_store`` rewrote auth.json
with an empty provider set and destroyed every stored credential.

Genuine corruption still degrades, still preserves a copy, and now only claims
to have preserved one when the copy actually landed.
"""

import errno
import json

import pytest

from hermes_cli import auth

@pytest.fixture
def store_file(tmp_path):
    f = tmp_path / "auth.json"
    f.write_text(
        json.dumps({"version": 1, "providers": {"nous": {"api_key": "secret"}}}),
        encoding="utf-8",
    )
    return f

def _fail_read(exc):
    def _read(self, *args, **kwargs):
        raise exc
    return _read

@pytest.mark.parametrize(
    "exc",
    [
        OSError(errno.EMFILE, "Too many open files"),
        PermissionError(errno.EACCES, "Permission denied"),
        OSError(errno.EIO, "Input/output error"),
    ],
    ids=["emfile", "eacces", "eio"],
)
def test_read_failure_raises_and_leaves_the_store_alone(store_file, monkeypatch, exc):
    from pathlib import Path

    before = store_file.read_bytes()
    monkeypatch.setattr(Path, "read_text", _fail_read(exc))

    with pytest.raises(OSError):
        auth._load_auth_store(store_file)

    assert store_file.read_bytes() == before, "the store on disk was modified"
    assert not store_file.with_suffix(".json.corrupt").exists(), (
        "a read failure is not corruption and must not write a .corrupt sidecar"
    )

def test_unparseable_json_still_degrades_and_preserves_a_copy(store_file):
    store_file.write_text("{ not json", encoding="utf-8")

    result = auth._load_auth_store(store_file)

    assert result == {"version": auth.AUTH_STORE_VERSION, "providers": {}}
    corrupt = store_file.with_suffix(".json.corrupt")
    assert corrupt.exists(), "genuine corruption must still be preserved"
    assert corrupt.read_text(encoding="utf-8") == "{ not json"


def test_trailing_garbage_after_a_complete_document_does_not_wipe_the_store(store_file):
    """A complete JSON document followed by stray bytes is not genuine corruption.

    A recycled fd can write a record into the store while a save is landing (see the
    model-metadata probe's FD-ownership contract), leaving the JSON intact plus trailing junk.
    Strict ``json.loads`` rejects the whole file; discarding it would drop every credential.
    """
    store_file.write_bytes(
        store_file.read_bytes()
        + bytes.fromhex("17 03 03 00 13 7c af ff c8 f0 12 15 12 e5 a9 5c 45 2f e4 cc f1 73 5a f9"))

    result = auth._load_auth_store(store_file)

    assert result["providers"]["nous"]["api_key"] == "secret"
    assert store_file.with_suffix(".json.corrupt").exists(), "the corrupt copy is still preserved"


def test_truncated_json_still_degrades_to_an_empty_store(store_file):
    store_file.write_text('{"version": 1, "providers": {"nous": {"api_key": "sec', encoding="utf-8")

    result = auth._load_auth_store(store_file)

    assert result == {"version": auth.AUTH_STORE_VERSION, "providers": {}}


def test_invalid_utf8_inside_the_document_is_not_salvaged(store_file):
    store_file.write_bytes(b'{"version": 1, "providers": {"nous": {"api_key": "sec\xafret"}}}')

    result = auth._load_auth_store(store_file)

    assert result == {"version": auth.AUTH_STORE_VERSION, "providers": {}}


def test_salvage_supports_the_legacy_systems_shape(store_file):
    legacy = json.dumps({"version": 0, "systems": {"nous_portal": {"anon_token": "anon_abc"}}})
    store_file.write_bytes(legacy.encode("utf-8") + bytes.fromhex("1703030013"))

    result = auth._load_auth_store(store_file)

    assert result["providers"]["nous"] == {"anon_token": "anon_abc"}


def test_bom_prefixed_store_with_invalid_trailer_is_salvaged(store_file):
    document = b"\xef\xbb\xbf" + json.dumps(
        {"version": 1, "providers": {"nous": {"api_key": "secret"}}}).encode("utf-8")
    store_file.write_bytes(document + b"\xff\xff")

    result = auth._load_auth_store(store_file)

    assert result["providers"]["nous"]["api_key"] == "secret"


def test_bom_prefixed_store_with_invalid_bytes_inside_the_document_is_not_salvaged(store_file):
    store_file.write_bytes(
        b"\xef\xbb\xbf" + b'{"version": 1, "providers": {"nous": {"api_key": "sec\xafret"}}}')

    assert auth._load_auth_store(store_file) == {
        "version": auth.AUTH_STORE_VERSION, "providers": {}}


def test_valid_utf8_text_junk_after_the_document_is_salvaged(store_file):
    store_file.write_bytes(store_file.read_bytes() + b"\n</html>\n")

    result = auth._load_auth_store(store_file)

    assert result["providers"]["nous"]["api_key"] == "secret"


def test_deeply_nested_corrupt_json_still_degrades_and_preserves_a_copy(store_file):
    store_file.write_bytes(b"[" * 100000 + b"1" + b"]" * 100000)

    result = auth._load_auth_store(store_file)

    assert result == {"version": auth.AUTH_STORE_VERSION, "providers": {}}
    assert store_file.with_suffix(".json.corrupt").exists()


def test_read_error_during_salvage_fails_loudly_and_leaves_the_store_alone(store_file, monkeypatch):
    from pathlib import Path

    store_file.write_bytes(store_file.read_bytes() + bytes.fromhex("1703030013"))
    before = store_file.read_bytes()
    monkeypatch.setattr(Path, "read_bytes", _fail_read(OSError(errno.EIO, "Input/output error")))

    with pytest.raises(OSError):
        auth._load_auth_store(store_file)

    with open(store_file, "rb") as fh:
        assert fh.read() == before
    assert not store_file.with_suffix(".json.corrupt").exists(), (
        "a read failure is not corruption and must not write a .corrupt sidecar"
    )


def test_salvage_read_retries_a_transient_windows_sharing_hold(store_file, monkeypatch):
    """The salvage read rides out a transient Windows PermissionError like read_store_text."""
    from pathlib import Path

    from hermes_cli import auth_store_read

    store_file.write_bytes(store_file.read_bytes() + bytes.fromhex("17 03 03 00 13"))
    real_read_bytes = Path.read_bytes
    calls = []

    def flaky(self):
        calls.append(1)
        if len(calls) == 1:
            raise PermissionError(errno.EACCES, "sharing violation")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", flaky)
    monkeypatch.setattr(auth_store_read, "os_family", lambda: "win32")
    monkeypatch.setattr(auth_store_read, "_READ_RETRY_DELAYS_S", (0.0, 0.0))

    result = auth._load_auth_store(store_file)

    assert result["providers"]["nous"]["api_key"] == "secret"
    assert len(calls) >= 2, "the first PermissionError must be retried, not raised"


def test_salvage_read_permission_error_off_windows_propagates_at_once(store_file, monkeypatch):
    from pathlib import Path

    store_file.write_bytes(store_file.read_bytes() + bytes.fromhex("17 03 03 00 13"))
    before = store_file.read_bytes()
    calls = []

    def denied(self):
        calls.append(1)
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(Path, "read_bytes", denied)

    with pytest.raises(PermissionError):
        auth._load_auth_store(store_file)

    assert len(calls) == 1, "off Windows a PermissionError must raise at once, without retry"
    with open(store_file, "rb") as fh:
        assert fh.read() == before
    assert not store_file.with_suffix(".json.corrupt").exists()
