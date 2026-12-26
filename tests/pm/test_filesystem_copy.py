"""Regression tests for #162336: 0-byte regular files must bypass shutil.copyfile / copy_file_range."""

from __future__ import annotations

import os
from pathlib import Path
import shutil

import pytest

from hermes_cli import profiles
from pm import filesystem, workspace


def _forbid_zero_byte_copyfile(monkeypatch):
    real_copyfile = shutil.copyfile
    non_empty_calls: list[Path] = []

    def guarded(src, dst, *, follow_symlinks=True):
        if not (not follow_symlinks and os.path.islink(src)):
            st = os.stat(src, follow_symlinks=follow_symlinks)
            if st.st_size == 0:
                raise AssertionError(f"shutil.copyfile called for 0-byte file {src}")
            non_empty_calls.append(Path(src))
        return real_copyfile(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(shutil, "copyfile", guarded)
    return non_empty_calls


def test_copy_file_zero_byte_skips_shutil_copyfile_and_preserves_contract(tmp_path, monkeypatch):
    empty = tmp_path / "empty.py"
    empty.write_bytes(b"")
    dest = tmp_path / "copied.py"
    dest.write_bytes(b"stale-content")

    non_empty_calls = _forbid_zero_byte_copyfile(monkeypatch)
    assert filesystem.copy_file(empty, dest) == dest
    assert dest.read_bytes() == b""
    assert non_empty_calls == []

    with pytest.raises(shutil.SameFileError):
        filesystem.copy_file(empty, empty)

    nonempty = tmp_path / "code.py"
    nonempty.write_bytes(b"x = 1\n")
    nonempty_dest = tmp_path / "code_copy.py"
    filesystem.copy_file(nonempty, nonempty_dest)
    assert nonempty_dest.read_bytes() == b"x = 1\n"
    assert len(non_empty_calls) == 1


def test_copy_file2_directory_destination_and_metadata(tmp_path, monkeypatch):
    empty = tmp_path / "__init__.py"
    empty.write_bytes(b"")
    os.chmod(empty, 0o640)
    os.utime(empty, (1_700_000_000, 1_700_000_000))
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()

    _forbid_zero_byte_copyfile(monkeypatch)
    out = Path(filesystem.copy_file2(empty, dest_dir))
    assert out == dest_dir / "__init__.py"
    assert out.read_bytes() == b""
    assert int(out.stat().st_mtime) == 1_700_000_000


def test_workspace_core_inputs_skip_shutil_copyfile_on_zero_byte_files(tmp_path, monkeypatch):
    source = tmp_path / "core"
    destination = tmp_path / "workspace"
    source.mkdir()
    destination.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname = "copy-range-probe"\nversion = "0.1.0"\n'
        '[tool.setuptools.packages.find]\ninclude = ["pm"]\n',
        encoding="utf-8",
    )
    (source / "pm").mkdir()
    (source / "pm" / "__init__.py").write_bytes(b"")
    skill_init = source / "optional-skills" / "creative" / "pixel-art" / "scripts" / "__init__.py"
    skill_init.parent.mkdir(parents=True)
    skill_init.write_bytes(b"")
    (skill_init.parent / "run.py").write_bytes(b"print('ok')\n")

    non_empty_calls = _forbid_zero_byte_copyfile(monkeypatch)
    workspace._copy_core_inputs(source, destination)
    assert (destination / "pm" / "__init__.py").read_bytes() == b""
    assert (destination / "optional-skills" / "creative" / "pixel-art" / "scripts" / "__init__.py").read_bytes() == b""
    assert (destination / "optional-skills" / "creative" / "pixel-art" / "scripts" / "run.py").read_bytes() == b"print('ok')\n"
    assert any(p.name == "run.py" for p in non_empty_calls)


def test_install_zero_byte_copy_guard_protects_direct_shutil_copytree(tmp_path, monkeypatch):
    real_copyfile = shutil.copyfile
    monkeypatch.setattr(shutil, "_USE_CP_COPY_FILE_RANGE", True, raising=False)
    _forbid_zero_byte_copyfile(monkeypatch)
    monkeypatch.setattr(shutil, "copyfile", shutil.copyfile)
    filesystem.install_zero_byte_copy_guard()
    filesystem.install_zero_byte_copy_guard()  # idempotent

    src_tree = tmp_path / "src_tree"
    src_tree.mkdir()
    (src_tree / "__init__.py").write_bytes(b"")
    (src_tree / "mod.py").write_bytes(b"ok = True\n")
    (src_tree / "broken").symlink_to("/nonexistent/target")
    dst_tree = tmp_path / "dst_tree"
    shutil.copytree(src_tree, dst_tree, symlinks=True)

    assert (dst_tree / "__init__.py").read_bytes() == b""
    assert (dst_tree / "mod.py").read_bytes() == b"ok = True\n"
    assert (dst_tree / "broken").is_symlink()
    assert shutil.copyfile is not real_copyfile

    cloned = tmp_path / "cloned-skills"
    profiles._copytree_keep_junctions(src_tree, cloned, lambda _d, _n: [])
    assert (cloned / "__init__.py").read_bytes() == b""
    assert (cloned / "broken").is_symlink()
