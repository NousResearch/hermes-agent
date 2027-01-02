"""Hermes Light's Linux Node has to start on a system without libatomic (scripts/bundles/light_tools.py)."""
import subprocess
from pathlib import Path

import pytest

from scripts.bundles import light_tools


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("system_has_it", [True, False])
def test_node_gets_the_carried_libatomic_only_where_the_system_has_none(tmp_path, monkeypatch, system_has_it):
    node = tmp_path / "node dir"
    (node / "bin").mkdir(parents=True)
    (node / "bin/node").write_text('#!/bin/sh\necho "$0|$LD_LIBRARY_PATH|$1"\n', encoding="utf-8")
    (node / "bin/node").chmod(0o755)
    system = tmp_path / "system"
    system.mkdir()
    (system / "libatomic.so.1").write_bytes(b"library")
    real_is_file, real_copy = Path.is_file, light_tools.shutil.copyfile
    monkeypatch.setattr(Path, "is_file", lambda self: self.name == "libatomic.so.1" or real_is_file(self))
    monkeypatch.setattr(light_tools.shutil, "copyfile", lambda _found, to: real_copy(system / "libatomic.so.1", to))
    light_tools.carry_libatomic(node, "linux-x64")

    launcher = node / "bin/node"
    text = launcher.read_text(encoding="utf-8-sig")
    folders = text[text.index(" in ") + 4:text.index("; do")]
    launcher.write_text(text.replace(folders, f"'{system if system_has_it else tmp_path}'"), encoding="utf-8")
    link = tmp_path / "linked-node"
    link.symlink_to(launcher)

    program, libraries, argument = subprocess.run(
        [link, "a b"], env={"PATH": "/usr/bin:/bin"}, capture_output=True, text=True, check=True).stdout.strip().split("|")
    assert Path(program).resolve() == (node / "libexec/node").resolve()
    assert argument == "a b"
    if system_has_it:
        assert libraries == ""
    else:
        assert (Path(libraries) / "libatomic.so.1").read_bytes() == b"library"
