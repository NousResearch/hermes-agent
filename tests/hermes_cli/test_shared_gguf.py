import hashlib
import os

import pytest

from hermes_cli.local_runtime import bootstrap

pytestmark = pytest.mark.platforms("posix")


def test_hidden_and_companion_only_library(tmp_path, monkeypatch):
    from hermes_cli.local_runtime.shared_gguf import main

    monkeypatch.setattr(bootstrap, "models_dir", lambda: tmp_path / "private")
    source = tmp_path / "shared"
    source.mkdir()
    (source / ".hidden.gguf").touch()
    (source / "mmproj-test.gguf").touch()
    assert main([str(source), "--apply"]) == 1
    assert not (tmp_path / "private").exists()


def test_reject_overlapping_paths_with_aliased_parent(library, tmp_path, monkeypatch):
    from hermes_cli.local_runtime.shared_gguf import main

    source, _ = library
    alias = tmp_path / "alias"
    alias.symlink_to(tmp_path, target_is_directory=True)
    target = alias / source.name / "nested"
    monkeypatch.setattr(bootstrap, "models_dir", lambda: target)
    assert main([str(source), "--apply"]) == 1
    assert not target.exists()


def test_audit_counts_distinct_copies_only(library, capsys):
    from hermes_cli.local_runtime.shared_gguf import main

    source, target = library
    target.mkdir()
    part = source / "chat-00001-of-00002.gguf"
    os.link(part, target / "hardlink.gguf")
    (target / "other.gguf").write_bytes(part.read_bytes())
    assert main([str(source), "--audit"]) == 0
    report = capsys.readouterr().out
    assert hashlib.sha256(part.read_bytes()).hexdigest() in report
    assert f"Logical duplicate bytes: {part.stat().st_size} " in report
    assert not (target / part.name).exists()


@pytest.mark.parametrize("case", ["orphan", "dangling", "writable", "symlink", "conflict", "owner"])
def test_fail_before_linking(library, case):
    from hermes_cli.local_runtime.shared_gguf import main

    source, target = library
    target.mkdir()
    args = [str(source), "--apply"]
    dest = target / "chat-00002-of-00002.gguf"
    setup = {
        "orphan": lambda: (source / "orphan-00002-of-00002.gguf").write_bytes(b"x"),
        "dangling": lambda: dest.symlink_to(target / "missing"),
        "writable": lambda: source.chmod(0o777),
        "symlink": lambda: (source / "alias.gguf").symlink_to(source / "chat-00001-of-00002.gguf"),
        "conflict": lambda: dest.write_bytes(b"private"),
        "owner": lambda: args.extend(["--owner-uid", str(os.getuid() + 1)]),
    }
    setup[case]()
    assert main(args) == 1
    assert not (target / "chat-00001-of-00002.gguf").exists()
    assert not (target / "assets").exists()


@pytest.fixture
def library(tmp_path, monkeypatch):
    source = tmp_path / "shared"
    target = tmp_path / "private"
    monkeypatch.setattr(bootstrap, "models_dir", lambda: target)
    (source / "assets").mkdir(parents=True)
    for name in ("chat-00001-of-00002.gguf", "chat-00002-of-00002.gguf", "assets/mmproj.gguf"):
        (source / name).write_bytes(name.encode())
    return source, target


def test_preview_then_link_complete_library(library):
    from hermes_cli.local_runtime.shared_gguf import main

    source, target = library
    assert main([str(source)]) == 0
    assert not target.exists()
    assert main([str(source), "--apply"]) == 0
    assert bootstrap.staged_in(target) == [target / "chat-00001-of-00002.gguf"]
    for path in source.rglob("*.gguf"):
        link = target / path.relative_to(source)
        assert link.is_symlink() and link.samefile(path)
    assert main([str(source), "--apply"]) == 0
