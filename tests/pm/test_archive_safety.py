"""Hostile archives must not write outside the store entry being staged.

Every pm package arrives as an archive from the internet. The sha256 pin
proves the bytes are the ones we reviewed, but that is a supply-chain
control, not a containment one: it says nothing about what a
legitimately-published archive does when unpacked, and a pin refresh is
a human copying a digest. So pm.store.extract itself must be safe
against path traversal, absolute paths, symlink escapes, and collisions
— and must never clobber a file it did not create.

Ported from the restack branch's runtime-archive-safety suite, rewritten
against pm's real extraction surface (pm.store.extract / _extract_zip /
flatten_single_dir). The traversal / absolute-path / never-clobber arms
are host-independent and run on Windows; the arms that assert POSIX
symlink or mode semantics are gated to POSIX, with a separate arm
pinning pm's truthful win32 degradation.
"""

from __future__ import annotations

import io
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

from pm.store import extract, flatten_single_dir

posix_only = pytest.mark.platforms("posix")  # POSIX symlink/mode semantics
win_only = pytest.mark.platforms("windows")  # pins win32 degradation specifically


def _tar(path: Path, members: dict[str, bytes]) -> Path:
    staging = path.parent / f".stage-{path.stem}"
    with tarfile.open(path, "w:gz") as tf:
        for rel, data in members.items():
            target = staging / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            tf.add(target, arcname=rel)
    return path


def _add_symlink(zf: zipfile.ZipFile, member: str, target: str) -> None:
    """Append a symlink entry the way zip tools actually encode one:
    content is the target path, external_attr mode says S_ISLNK."""
    info = zipfile.ZipInfo(member)
    info.external_attr = (stat.S_IFLNK | 0o755) << 16
    zf.writestr(info, target)


def _add_file(
    zf: zipfile.ZipFile, member: str, data: bytes = b"x", mode: int = 0o644
) -> None:
    info = zipfile.ZipInfo(member)
    info.external_attr = (stat.S_IFREG | mode) << 16
    zf.writestr(info, data)



class TestPathTraversal:
    def test_zip_entries_cannot_escape_the_destination(self, tmp_path):
        archive = tmp_path / "slip.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("../../ESCAPED.txt", "pwned")
            zf.writestr("bin/tool", "fine")

        dest = tmp_path / "sub" / "dest"
        extract(archive, dest)

        assert not (tmp_path / "ESCAPED.txt").exists()
        assert not (tmp_path.parent / "ESCAPED.txt").exists()
        assert (dest / "bin" / "tool").is_file()

    def test_absolute_zip_paths_stay_inside_the_destination(self, tmp_path):
        archive = tmp_path / "abs.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("/etc/PWNED.txt", "pwned")

        dest = tmp_path / "dest"
        extract(archive, dest)

        assert not Path("/etc/PWNED.txt").exists()
        assert (dest / "etc" / "PWNED.txt").is_file()

    def test_tar_entries_cannot_escape_the_destination(self, tmp_path):
        payload = tmp_path / "payload.txt"
        payload.write_text("pwned")
        archive = tmp_path / "slip.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            tf.add(payload, arcname="../../ESCAPED.txt")

        with pytest.raises(Exception):
            extract(archive, tmp_path / "sub" / "dest")

        assert not (tmp_path.parent / "ESCAPED.txt").exists()

    def test_absolute_tar_paths_cannot_escape(self, tmp_path):
        data = b"pwned"
        archive = tmp_path / "abs.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            entry = tarfile.TarInfo("/tmp/PWNED-pm-store.txt")
            entry.size = len(data)
            tf.addfile(entry, io.BytesIO(data))

        # The data filter either strips the leading slash (extracting
        # inside dest) or refuses the member; both keep / untouched.
        dest = tmp_path / "dest"
        try:
            extract(archive, dest)
        except Exception:
            pass

        assert not Path("/tmp/PWNED-pm-store.txt").exists()
        outside = [
            p for p in tmp_path.rglob("PWNED-pm-store.txt") if dest not in p.parents
        ]
        assert outside == []

    def test_a_tar_symlink_cannot_be_used_to_write_outside(self, tmp_path):
        """Classic two-entry attack: a symlink pointing out of the tree,
        then a regular file written through it."""
        victim = tmp_path / "outside.txt"
        victim.write_text("ORIGINAL")

        archive = tmp_path / "symlink.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            link = tarfile.TarInfo("escape")
            link.type = tarfile.SYMTYPE
            link.linkname = "../../outside.txt"
            tf.addfile(link)

            data = b"OVERWRITTEN"
            entry = tarfile.TarInfo("escape")
            entry.size = len(data)
            tf.addfile(entry, io.BytesIO(data))

        with pytest.raises(Exception):
            extract(archive, tmp_path / "sub" / "dest")

        assert victim.read_text() == "ORIGINAL"


def _tar_symlink(tf: tarfile.TarFile, member: str, target: str) -> None:
    link = tarfile.TarInfo(member)
    link.type = tarfile.SYMTYPE
    link.linkname = target
    tf.addfile(link)


@posix_only
class TestSymlinkChains:
    """Each link's target is checked when it is created, but a later link can
    change what an earlier one resolves through: ``a -> q/..`` passes while
    ``q`` is absent (it resolves to dest), then ``q -> .`` passes too, and
    together they leave ``a`` pointing at dest's parent. Containment has to be
    judged again once every link exists."""

    def _outside(self, tmp_path: Path) -> tuple[Path, Path]:
        dest = tmp_path / "sub" / "dest"
        secret = tmp_path / "sub" / "SECRET"
        secret.parent.mkdir(parents=True)
        secret.write_text("outside dest")
        return dest, secret

    def test_a_zip_link_chain_cannot_point_outside(self, tmp_path):
        dest, secret = self._outside(tmp_path)
        archive = tmp_path / "chain.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            _add_file(zf, "ok.txt")
            _add_symlink(zf, "a", "q/..")
            _add_symlink(zf, "q", ".")

        extract(archive, dest)

        assert not (dest / "a" / secret.name).exists()
        for link in (p for p in dest.iterdir() if p.is_symlink()):
            assert link.resolve().is_relative_to(dest.resolve()), link
        assert (dest / "ok.txt").is_file()

    def test_a_tar_link_chain_cannot_point_outside(self, tmp_path):
        dest, secret = self._outside(tmp_path)
        archive = tmp_path / "chain.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            _tar_symlink(tf, "a", "q/..")
            _tar_symlink(tf, "q", ".")

        with pytest.raises(tarfile.FilterError):
            extract(archive, dest)

        assert not (dest / "a" / secret.name).exists()

    def test_a_failed_extraction_leaves_no_chain_behind(self, tmp_path):
        """The caller sees the original error, and no link in dest points outside."""
        dest, secret = self._outside(tmp_path)
        tar_archive = tmp_path / "fails.tar.gz"
        with tarfile.open(tar_archive, "w:gz") as tf:
            _tar_symlink(tf, "a", "q/..")
            _tar_symlink(tf, "q", ".")
            tf.addfile(tarfile.TarInfo("a/x"))

        with pytest.raises(tarfile.OutsideDestinationError):
            extract(tar_archive, dest)
        assert not (dest / "a" / secret.name).exists()

        zip_archive = tmp_path / "fails.zip"
        with zipfile.ZipFile(zip_archive, "w") as zf:
            _add_file(zf, "taken/file")
            _add_symlink(zf, "a", "q/..")
            _add_symlink(zf, "q", ".")
            _add_symlink(zf, "taken", "file")

        with pytest.raises(IsADirectoryError):
            extract(zip_archive, dest)
        assert (dest / "q").is_symlink()
        assert not (dest / "a" / secret.name).exists()

    @pytest.mark.parametrize("kind", ["tar", "zip"])
    def test_a_failed_clean_up_keeps_the_extraction_error(self, tmp_path, monkeypatch, kind):
        dest, _secret = self._outside(tmp_path)
        if kind == "tar":
            archive, original = tmp_path / "fails.tar.gz", tarfile.OutsideDestinationError
            with tarfile.open(archive, "w:gz") as tf:
                _tar_symlink(tf, "a", "q/..")
                _tar_symlink(tf, "q", ".")
                tf.addfile(tarfile.TarInfo("a/x"))
        else:
            archive, original = tmp_path / "fails.zip", IsADirectoryError
            with zipfile.ZipFile(archive, "w") as zf:
                _add_file(zf, "taken/file")
                _add_symlink(zf, "a", "q/..")
                _add_symlink(zf, "q", ".")
                _add_symlink(zf, "taken", "file")
        refused = []

        def unlink(self, *args, **kwargs):
            refused.append(self.name)
            raise PermissionError(13, "Permission denied")

        monkeypatch.setattr(Path, "unlink", unlink)
        with pytest.raises(original):
            extract(archive, dest)
        assert refused == ["a"]

    def test_a_zip_that_fails_to_close_leaves_no_chain_behind(self, tmp_path, monkeypatch):
        dest, secret = self._outside(tmp_path)
        archive = tmp_path / "chain.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            _add_symlink(zf, "a", "q/..")
            _add_symlink(zf, "q", ".")
        real = zipfile.ZipFile.close

        def close(self):
            real(self)
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(zipfile.ZipFile, "close", close)
        with pytest.raises(OSError, match="Input/output error"):
            extract(archive, dest)
        assert not (dest / "a" / secret.name).exists()

    def test_the_recheck_never_removes_a_file_outside(self, tmp_path):
        """A member placed through a link that is redirected later: its archive name now
        leads to a file outside dest, which is not the extracted link."""
        dest, secret = self._outside(tmp_path)
        archive = tmp_path / "redirected.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            folder = tarfile.TarInfo("sub")
            folder.type, folder.mode = tarfile.DIRTYPE, 0o755
            tf.addfile(folder)
            _tar_symlink(tf, "q", "sub")
            _tar_symlink(tf, "a", "q/..")
            _tar_symlink(tf, f"a/{secret.name}", "sub")
            _tar_symlink(tf, "q", ".")

        with pytest.raises(tarfile.LinkOutsideDestinationError):
            extract(archive, dest)

        assert secret.read_text() == "outside dest"
        assert (dest / secret.name).is_symlink() and not (dest / "a").is_symlink()

    def test_a_hoisted_link_cannot_point_outside(self, tmp_path):
        """``pkg/a -> ..`` is dest itself until the lone wrapper is hoisted away."""
        dest, secret = self._outside(tmp_path)
        archive = tmp_path / "wrapped.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            _tar_symlink(tf, "pkg/a", "..")
            _tar_symlink(tf, "pkg/tool", "tool-1.2")
            tf.addfile(tarfile.TarInfo("pkg/tool-1.2"))
        extract(archive, dest)

        flatten_single_dir(dest)

        assert not (dest / "a" / secret.name).exists()
        assert (dest / "tool").is_symlink() and (dest / "tool").is_file()

    def test_honest_relative_links_survive(self, tmp_path):
        """Shared-library style links, including one resolved through another
        link, stay in place."""
        archive = tmp_path / "libs.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            _add_file(zf, "lib/libfoo.so.1.2", b"elf")
            _add_symlink(zf, "lib/libfoo.so.1", "libfoo.so.1.2")
            _add_symlink(zf, "lib/libfoo.so", "libfoo.so.1")
            _add_symlink(zf, "current", "lib")
        dest = tmp_path / "dest"

        extract(archive, dest)

        assert (dest / "lib" / "libfoo.so").read_bytes() == b"elf"
        assert (dest / "current" / "libfoo.so.1").read_bytes() == b"elf"

        tar_archive = tmp_path / "libs.tar.gz"
        with tarfile.open(tar_archive, "w:gz") as tf:
            data = b"elf"
            entry = tarfile.TarInfo("lib/libfoo.so.1.2")
            entry.size = len(data)
            tf.addfile(entry, io.BytesIO(data))
            _tar_symlink(tf, "lib/libfoo.so.1", "libfoo.so.1.2")
            _tar_symlink(tf, "lib/libfoo.so", "libfoo.so.1")
            _tar_symlink(tf, "current", "lib")
        tar_dest = tmp_path / "tar-dest"

        extract(tar_archive, tar_dest)

        assert (tar_dest / "current" / "libfoo.so").read_bytes() == b"elf"


class TestZipModeHandling:
    def test_a_traversing_entry_cannot_touch_a_file_outside(self, tmp_path):
        """The exec-bit restore must chmod the path zipfile actually
        wrote, never the raw (traversing) entry name."""
        victim = tmp_path / "victim.txt"
        victim.write_text("untouched")
        victim.chmod(0o644)

        archive = tmp_path / "chmod.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            info = zipfile.ZipInfo("../../victim.txt")
            info.external_attr = 0o777 << 16
            zf.writestr(info, "x")

        extract(archive, tmp_path / "sub" / "dest")

        assert victim.read_text() == "untouched"
        if sys.platform != "win32":
            assert victim.stat().st_mode & 0o777 == 0o644

    @posix_only
    def test_the_executable_bit_is_still_restored_for_real_entries(self, tmp_path):
        """zip drops the exec bit; an un-executable binary is a broken
        install, so the restore loop must keep working for honest entries."""
        archive = tmp_path / "exec.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            info = zipfile.ZipInfo("uv")
            info.external_attr = 0o755 << 16
            zf.writestr(info, "#!/bin/sh\n")

        dest = tmp_path / "dest"
        extract(archive, dest)

        assert (dest / "uv").stat().st_mode & 0o111


class TestCollisionsAndClobbering:
    def test_duplicate_entry_names_stay_inside_dest(self, tmp_path):
        """Colliding entry names are resolved inside dest (last wins);
        nothing leaks out and extraction does not crash."""
        archive = tmp_path / "dupe.zip"
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("bin/tool", "first")
            zf.writestr("bin/tool", "second")

        dest = tmp_path / "dest"
        extract(archive, dest)

        assert (dest / "bin" / "tool").read_text() == "second"
        assert list(dest.iterdir()) == [dest / "bin"]

    def test_a_hidden_top_level_file_is_not_replaced_by_flatten(self, tmp_path):
        """{".config", "wrapper/.config"} must not look like a bare
        wrapper: hoisting would silently replace the outer dotfile."""
        archive = _tar(
            tmp_path / "hidden.tar.gz",
            {
                ".config": b"TOP LEVEL ORIGINAL",
                "wrapper/.config": b"FROM WRAPPER",
                "wrapper/bin/tool": b"x",
            },
        )
        dest = tmp_path / "dest"
        extract(archive, dest)

        flatten_single_dir(dest)

        assert (dest / ".config").read_bytes() == b"TOP LEVEL ORIGINAL"

    def test_a_child_named_like_its_wrapper_refuses_rather_than_clobbers(
        self, tmp_path
    ):
        """An unflattened tree is merely ugly; a clobbered file is data
        loss. pm refuses the hoist and leaves the tree intact."""
        archive = _tar(tmp_path / "same.tar.gz", {"gh/gh": b"inner"})
        dest = tmp_path / "dest"
        extract(archive, dest)

        flatten_single_dir(dest)

        assert (dest / "gh" / "gh").read_bytes() == b"inner"

    def test_a_real_wrapper_still_unwraps(self, tmp_path):
        archive = _tar(
            tmp_path / "wrapped.tar.gz", {"gh_2.97.0_linux_amd64/bin/gh": b"x"}
        )
        dest = tmp_path / "dest"
        extract(archive, dest)

        flatten_single_dir(dest)

        assert (dest / "bin" / "gh").is_file()

    def test_a_lone_layout_dir_is_left_alone(self, tmp_path):
        """A bare bin/ IS the tool's layout, not a wrapper."""
        archive = _tar(tmp_path / "flat.tar.gz", {"bin/gh": b"x"})
        dest = tmp_path / "dest"
        extract(archive, dest)

        flatten_single_dir(dest)

        assert (dest / "bin" / "gh").is_file()


class TestTransientHolds:
    """A Windows scanner holds a just-extracted tree, so the hoist's rename fails ``[WinError 5]``
    (EACCES) for a moment; ffmpeg and agent-browser installs died on ``package/bin`` (#131884)."""

    @pytest.fixture(autouse=True)
    def instant_backoff(self, monkeypatch):
        from pm import filesystem

        monkeypatch.setattr(filesystem, "_HELD_RETRY_DELAYS", (0,) * len(filesystem._HELD_RETRY_DELAYS))

    def _held_rename(self, monkeypatch, error: OSError, failures: float):
        calls = []
        real = Path.rename

        def rename(self, target):
            if self.name == "bin":
                calls.append(self.name)
                if len(calls) <= failures:
                    raise error
            return real(self, target)

        monkeypatch.setattr(Path, "rename", rename)
        return calls

    def test_the_hoist_waits_out_a_scanner_hold(self, tmp_path, monkeypatch):
        dest = tmp_path / "dest"
        extract(_tar(tmp_path / "wrapped.tar.gz", {"pkg/bin/tool": b"x", "pkg/README.md": b"docs"}), dest)
        calls = self._held_rename(monkeypatch, PermissionError(13, "Access is denied"), failures=2)

        flatten_single_dir(dest)

        assert len(calls) == 3
        assert (dest / "bin" / "tool").is_file() and (dest / "README.md").is_file()

    @pytest.mark.parametrize("error", [PermissionError(13, "Access is denied"), OSError(18, "cross-device")])
    def test_a_refusal_waiting_cannot_fix_still_raises(self, tmp_path, monkeypatch, error):
        dest = tmp_path / "dest"
        extract(_tar(tmp_path / "wrapped.tar.gz", {"pkg/bin/tool": b"x"}), dest)
        calls = self._held_rename(monkeypatch, error, failures=float("inf"))

        with pytest.raises(type(error)):
            flatten_single_dir(dest)
        from pm import filesystem

        assert len(calls) == (1 if error.errno == 18 else len(filesystem._HELD_RETRY_DELAYS) + 1)

    def test_a_held_duplicate_metadata_unlink_is_retried(self, tmp_path, monkeypatch):
        dest = tmp_path / "dest"
        members = {".DS_Store": b"outer", "pkg/.DS_Store": b"inner", "pkg/bin/tool": b"x"}
        extract(_tar(tmp_path / "meta.tar.gz", members), dest)
        calls = []
        real = Path.unlink

        def unlink(self, *args, **kwargs):
            if self.name == ".DS_Store":
                calls.append(self)
                if len(calls) == 1:
                    raise PermissionError(13, "Access is denied")
            return real(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", unlink)
        flatten_single_dir(dest)

        assert len(calls) == 2
        assert (dest / ".DS_Store").read_bytes() == b"inner" and (dest / "bin" / "tool").is_file()


class TestStoreIsolation:
    def test_extract_replaces_only_its_own_entry_directory(self, tmp_path):
        """Each staged entry owns exactly its dest dir. Neighbouring
        store entries and unrelated files must survive a re-stage."""
        store = tmp_path / "store"
        (store / "node-abc" / "bin").mkdir(parents=True)
        (store / "node-abc" / "bin" / "node").write_text("other entry")
        keep = store / "downloads" / "important.bin"
        keep.parent.mkdir(parents=True)
        keep.write_text("KEEP")

        archive = _tar(tmp_path / "gh.tar.gz", {"bin/gh": b"x"})
        extract(archive, store / "gh-def")

        assert (store / "node-abc" / "bin" / "node").read_text() == "other entry"
        assert keep.read_text() == "KEEP"

    def test_restaging_clears_a_stale_tree_first(self, tmp_path):
        """A file from an older version must not linger inside the
        entry's own directory and shadow the new layout."""
        dest = tmp_path / "gh"
        dest.mkdir()
        (dest / "STALE").write_text("from an older version")

        archive = _tar(tmp_path / "gh.tar.gz", {"bin/gh": b"x"})
        extract(archive, dest)

        assert not (dest / "STALE").exists()
        assert (dest / "bin" / "gh").is_file()

    def test_unsupported_archive_names_are_refused(self, tmp_path):
        weird = tmp_path / "tool.rar"
        weird.write_bytes(b"not really")
        with pytest.raises(ValueError, match="unsupported archive"):
            extract(weird, tmp_path / "dest")
