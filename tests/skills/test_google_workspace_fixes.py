"""Regression tests for the google-workspace review fixes."""
import importlib.util
import sys
import types
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "optional-skills/productivity/google-workspace/scripts"


def _load(name, monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.syspath_prepend(str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"gw_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeDrive:
    def __init__(self, name, mime="application/pdf"):
        self.meta = {"name": name, "mimeType": mime}

    def files(self):
        return self

    def get(self, **kw):
        return types.SimpleNamespace(execute=lambda: self.meta)



def test_drive_download_does_not_follow_default_name_symlink(monkeypatch, tmp_path):
    """An untrusted Drive name must not overwrite a file through a cwd symlink."""
    api = _load("google_api", monkeypatch, tmp_path)
    work = tmp_path / "work"
    work.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    try:
        (work / "report.txt").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this host")

    fake = _FakeDrive("report.txt")
    fake.get_media = lambda **_kw: object()
    monkeypatch.chdir(work)
    monkeypatch.setattr(api, "build_service", lambda *_a, **_kw: fake)
    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = lambda *_a, **_kw: pytest.fail("must refuse before download")
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)

    with pytest.raises(SystemExit) as exc:
        api.drive_download(types.SimpleNamespace(file_id="F1", output=None, export_mime=None))
    assert exc.value.code == 1
    assert outside.read_text(encoding="utf-8") == "keep"


def test_interrupted_default_download_can_be_retried(monkeypatch, tmp_path, capsys):
    """The refuse-to-overwrite rule must not trip over our own partial file."""
    api = _load("google_api", monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    fake = _FakeDrive("big.bin")
    fake.get_media = lambda **_kw: object()
    monkeypatch.setattr(api, "build_service", lambda *_a, **_kw: fake)
    network = iter([OSError("connection lost"), None])

    class _Dl:
        def __init__(self, fh, _req):
            self.fh = fh

        def next_chunk(self):
            self.fh.write(b"x")
            if error := next(network):
                raise error
            return None, True

    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = _Dl
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)
    args = types.SimpleNamespace(file_id="F1", output=None, export_mime=None)
    with pytest.raises(OSError, match="connection lost"):
        api.drive_download(args)
    api.drive_download(args)
    assert (tmp_path / "big.bin").read_bytes() == b"x"


@pytest.mark.parametrize("output,kept", [(None, b"mine"), ("report.txt", b"theirs")])
def test_only_an_explicit_output_replaces_an_existing_file(monkeypatch, tmp_path, output, kept):
    api = _load("google_api", monkeypatch, tmp_path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "report.txt").write_bytes(b"mine")
    fake = _FakeDrive("report.txt")
    fake.get_media = lambda **_kw: object()
    monkeypatch.setattr(api, "build_service", lambda *_a, **_kw: fake)

    class _Dl:
        def __init__(self, fh, _req):
            self.fh = fh

        def next_chunk(self):
            self.fh.write(b"theirs")
            return None, True

    http = types.ModuleType("googleapiclient.http")
    http.MediaIoBaseDownload = _Dl
    monkeypatch.setitem(sys.modules, "googleapiclient", types.ModuleType("googleapiclient"))
    monkeypatch.setitem(sys.modules, "googleapiclient.http", http)
    args = types.SimpleNamespace(file_id="F1", output=output, export_mime=None)
    if output:
        api.drive_download(args)
    else:
        with pytest.raises(SystemExit) as exc:
            api.drive_download(args)
        assert exc.value.code == 1
    assert (tmp_path / "report.txt").read_bytes() == kept
