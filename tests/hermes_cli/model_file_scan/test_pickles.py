"""Pickle checkpoints. Payloads are written as opcodes that name a function without calling it, and
the tests prove that scanning never loads them."""

from __future__ import annotations

import collections
import pickle
import zipfile

import pytest

from hermes_cli.model_file_scan import pickles
from hermes_cli.model_file_scan.findings import FileScan, Severity
from hermes_cli.model_file_scan.pickles import scan_checkpoint

_LEGACY_MAGIC = pickle.dumps(0x1950A86A20F9469CFC6C, protocol=2)


def _short(text: str) -> bytes:
    return b"\x8c" + bytes([len(text)]) + text.encode()


def _imports(module: str, name: str) -> bytes:
    """A protocol 4 pickle whose value is ``module.name``; it is never called."""
    return b"\x80\x04" + _short(module) + b"\x94" + _short(name) + b"\x94\x93."


def _scan(tmp_path, data: bytes, name: str = "model.bin") -> FileScan:
    path = tmp_path / name
    path.write_bytes(data)
    return scan_checkpoint(path)


@pytest.fixture(autouse=True)
def _never_unpickle(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("the scan loaded a pickle")

    for name in ("load", "loads", "Unpickler"):
        monkeypatch.setattr(pickle, name, refuse)


def test_ordinary_state_dict_passes(tmp_path):
    data = pickle.dumps(collections.OrderedDict(weight=[1.0, 2.0], meta={"step": 3}), protocol=2)
    scan = _scan(tmp_path, data)
    assert (scan.findings, scan.skipped) == ([], [])


@pytest.mark.parametrize("name", ["_rebuild_tensor_v2", "_rebuild_parameter"])
def test_torch_tensor_helpers_pass(tmp_path, name):
    assert _scan(tmp_path, _imports("torch._utils", name)).findings == []


@pytest.mark.parametrize("data", [
    pytest.param(b"\x80\x02cos\nsystem\n.", id="global"),
    pytest.param(b"cos\nsystem\n.", id="protocol-0"),
    pytest.param(b"(ios\nsystem\n.", id="inst"),
    pytest.param(_imports("os", "system"), id="stack-global"),
    pytest.param(_imports("builtins", "eval"), id="builtins"),
    pytest.param(_imports("torch.serialization", "os.system"), id="reached-through-another-module"),
    pytest.param(_imports("torch.storage", "_load_from_bytes"), id="nested-torch-load"),
    pytest.param(b"\x80\x04" + _short("os") + b"\x94" + _short("system") + b"\x9400h\x00h\x01\x93.", id="memo"),
    pytest.param(b"\x80\x02cos\nsystem\n" + b"\xff broken tail", id="broken-after-the-payload"),
    pytest.param(pickle.dumps({}, protocol=2) + b"\x80\x02cos\nsystem\n.", id="second-stacked-pickle"),
])
def test_code_running_imports_are_danger(tmp_path, data):
    scan = _scan(tmp_path, data)
    assert scan.worst is Severity.DANGER
    assert "pickle-import" in {f.check for f in scan.findings}


def test_unfamiliar_import_is_a_warning(tmp_path):
    scan = _scan(tmp_path, _imports("made_up_package", "Thing"))
    assert scan.worst is Severity.WARNING
    assert "made_up_package.Thing" in scan.findings[0].message


def test_import_whose_name_cannot_be_followed_is_a_warning(tmp_path):
    scan = _scan(tmp_path, b"\x80\x04" + _short("os") + b"2" + _short("system") + b"\x93.")
    assert scan.worst is Severity.WARNING


def test_raw_storage_after_a_legacy_torch_file_is_not_read_as_a_pickle(tmp_path):
    legacy = _LEGACY_MAGIC + pickle.dumps(1001, 2) + pickle.dumps({}, 2) * 2 + pickle.dumps([], 2)
    assert _scan(tmp_path, legacy + b"\x80\x02cos\nsystem\n.").findings == []


def _zip(path, members: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def test_pickle_inside_a_torch_archive_is_read(tmp_path):
    path = tmp_path / "model.pt"
    _zip(path, {"archive/data.pkl": _imports("os", "system"), "archive/data/0": b"\0" * 64})
    scan = scan_checkpoint(path)
    assert scan.worst is Severity.DANGER
    assert "archive/data.pkl" in scan.findings[0].message


def test_torchscript_code_is_reported(tmp_path):
    path = tmp_path / "model.pt"
    _zip(path, {"m/data.pkl": pickle.dumps({}, 2), "m/code/__torch__.py": b"pass"})
    assert {f.check for f in scan_checkpoint(path).findings} == {"custom-code"}


def test_damaged_member_is_reported_and_the_others_are_still_read(tmp_path):
    path = tmp_path / "model.pt"
    first = pickle.dumps({"made-up": "marker"}, 2)
    _zip(path, {"a/first.pkl": first, "a/data.pkl": _imports("os", "system")})
    path.write_bytes(path.read_bytes().replace(b"marker", b"MARKER", 1))   # breaks the stored checksum
    scan = scan_checkpoint(path)
    assert {f.check for f in scan.findings} == {"malformed", "pickle-import"}
    assert any("first.pkl" in s for s in scan.skipped)


def test_pickle_longer_than_any_real_one_is_not_a_pass(tmp_path, monkeypatch):
    monkeypatch.setattr(pickles, "_MAX_OPS", 50)
    scan = _scan(tmp_path, b"\x80\x04" + b"N0" * 100 + _imports("os", "system")[2:])
    assert scan.worst is Severity.WARNING
    assert scan.skipped


def test_archive_with_too_many_pickles_is_not_a_pass(tmp_path):
    path = tmp_path / "model.pt"
    _zip(path, {f"a/{i}.pkl": pickle.dumps({}, 2) for i in range(pickles._MAX_MEMBERS + 1)})
    scan = scan_checkpoint(path)
    assert scan.worst is Severity.WARNING
    assert scan.skipped


def test_unrecognised_format_is_a_skipped_check_not_a_pass(tmp_path):
    scan = _scan(tmp_path, b"lmgg" + bytes(range(256)))
    assert scan.findings == []
    assert scan.skipped
