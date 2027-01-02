"""Hermes Light's Linux Node has to start on a system without libatomic (scripts/bundles/light_tools.py)."""
import json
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


@pytest.mark.platforms("linux")
def test_full_desktop_carries_only_what_its_copy_of_the_payload_needs_besides_it(tmp_path, monkeypatch):
    target = "linux-x64"
    names = light_tools.toolkit(target, payload=True)
    assert "cua-driver" not in names and "cua-driver" in light_tools.toolkit(target)
    tools = tmp_path / "apps/desktop/build/agent-payload/tools"
    git = "portable-git-1/libexec/git-core"
    linked = {f"{git}/git-remote-http": b"\x7fELF libcurl.so.4\0", f"{git}/git": b"\x7fELF", "node-1/bin/node": b"node",
              "node-1/include/node.h": b"", "python-1/bin/python3": b"", "uv-1/uv": b"", "ripgrep-1/rg": b""}
    for name, data in linked.items():
        (tools / name).parent.mkdir(parents=True, exist_ok=True)
        (tools / name).write_bytes(data)
    (tools / git / "git-remote-https").symlink_to("git-remote-http")
    (tmp_path / "pm").mkdir()
    (tmp_path / "pm/lock.json").write_text(json.dumps(
        {"packages": {name: {"version": "1", "artifacts": {target: {}}} for name in names}}), encoding="utf-8")
    library = tmp_path / "library"
    library.write_bytes(b"library")
    monkeypatch.setattr(light_tools, "_system_library", lambda _name, _target: library)
    monkeypatch.setattr(light_tools.subprocess, "check_output", lambda *_args, **_kwargs: (
        f"\tlinux-vdso.so.1 (0x1)\n\tlibssl.so.3 => {library} (0x2)\n\tlibc.so.6 => {library} (0x3)\n"))
    light_tools.stage_payload_toolkit(tmp_path, tools.parent, target)

    out = tmp_path / "apps/desktop/build/device-tools"
    facts = json.loads((out / "toolkit.json").read_text(encoding="utf-8-sig"))
    assert facts["copy"] == ["python-1", "node-1", "uv-1", "ripgrep-1", "portable-git-1"]
    assert facts["skip"] == ["node-1/include"]
    curl = "portable-git-1/libexec/curl"
    assert facts["moves"] == [["node-1/bin/node", "node-1/libexec/node"], [f"{git}/git-remote-http", f"{curl}/git-remote-http"]]
    assert {path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file()} == {
        "toolkit.json", "node-1/bin/node", "node-1/libexec/lib/libatomic.so.1", f"{git}/git-remote-http",
        f"{curl}/lib/libcurl.so.4", f"{curl}/lib/libssl.so.3"}
    assert {name: (tools / name).read_bytes() for name in linked} == linked
