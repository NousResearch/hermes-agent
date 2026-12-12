"""Ffmpeg pin resolution and BtbN shared-build staging contracts."""
from __future__ import annotations

import pytest

from pm import paths, update
from pm.lock import Lockfile
from pm.package import InstallError
from pm.packages import Ffmpeg
from pm.store import Store


@pytest.fixture
def indexes(monkeypatch):
    tag = "autobuild-2026-09-30-12-00"  # last September build: the only retained tag
    version = "9.1.2"
    assets = [
        f"ffmpeg-n{version}-1-gabcdef-linux64-gpl-9.1.tar.xz",
        f"ffmpeg-n{version}-1-gabcdef-linuxarm64-gpl-9.1.tar.xz",
        f"ffmpeg-n{version}-1-gabcdef-linux64-gpl-shared-9.1.tar.xz",
        f"ffmpeg-n{version}-1-gabcdef-linuxarm64-gpl-shared-9.1.tar.xz",
        f"ffmpeg-n{version}-1-gabcdef-linux64-lgpl-9.1.tar.xz",
        f"ffmpeg-n{version}-1-gabcdef-linux64-lgpl-shared-9.1.tar.xz",
        f"ffmpeg-n{version}-1-gabcdef-win64-gpl-shared-9.1.zip",
        f"ffmpeg-n{version}-1-gabcdef-winarm64-gpl-shared-9.1.zip",
        f"ffmpeg-n{version}-1-gabcdef-win64-lgpl-9.1.zip",
        f"ffmpeg-n{version}-1-gabcdef-win64-lgpl-shared-9.1.zip",
        f"ffmpeg-n{version}-1-gabcdef-win64-gpl-9.1.zip",
        f"ffmpeg-n{version}-1-gabcdef-winarm64-gpl-9.1.zip",
    ]

    def release(release_version, tag_date):
        name = f"ffmpeg-n{release_version}-1-gabcdef-win64-gpl-shared-9.1.zip"
        return {"tag_name": f"autobuild-{tag_date}", "assets": [{"name": name}]}

    monkeypatch.setattr(update, "_get_json", lambda url: [
        release("9.1.3", "2026-10-02-12-00"),
        {"tag_name": tag, "assets": [{"name": name} for name in assets]},
        release("9.1.1", "2026-09-10-12-00"),
    ])
    paths_map = {
        f"{osname}-{arch}": f"{source_os}/{source_arch}/1788300000_{version}/ffmpeg.zip"
        for osname, source_os in (("linux", "linux"), ("darwin", "macos"))
        for arch, source_arch in (("x64", "amd64"), ("arm64", "arm64"))
    }
    monkeypatch.setattr(update, "_get_text", lambda url: "\n".join(
        f'<a href="/download/{path}">Ffmpeg</a>' for path in paths_map.values()
    ))
    return version, tag, paths_map


@pytest.mark.parametrize("target", [
    "win32-x64", "win32-arm64", "linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64",
])
def test_resolved_version_fetches_its_exact_target_asset(indexes, target):
    version, tag, paths_map = indexes
    package = Ffmpeg()
    url = package.fetch_url(version, target)
    assert version in package.latest_versions(target)
    if target.startswith(("win32", "linux")):
        arch = "64" if target.endswith("-x64") else "arm64"
        if target.startswith("win32"):
            expected = f"ffmpeg-n{version}-1-gabcdef-win{arch}-gpl-shared-9.1.zip"
        else:
            expected = f"ffmpeg-n{version}-1-gabcdef-linux{arch}-gpl-shared-9.1.tar.xz"
        assert url == f"https://github.com/BtbN/FFmpeg-Builds/releases/download/{tag}/{expected}"
    else:
        assert url == f"https://ffmpeg.martin-riedl.de/download/{paths_map[target]}"


@pytest.mark.parametrize("target", ["win32-x64", "win32-arm64", "linux-x64", "darwin-arm64"])
def test_unadvertised_version_refuses_instead_of_relabelling_old_bytes(indexes, target):
    with pytest.raises(InstallError, match="9.9.9"):
        Ffmpeg().fetch_url("9.9.9", target)


def test_only_retained_month_end_builds_are_pinned(indexes):
    versions = Ffmpeg().latest_versions("win32-x64")
    assert "9.1.2" in versions
    assert "9.1.3" not in versions
    assert "9.1.1" not in versions


def test_btbn_lockfile_pins_shared_gpl_archives():
    lock = Lockfile(paths.lockfile_path())
    for target in ("win32-x64", "win32-arm64", "linux-x64", "linux-arm64"):
        rows = lock.artifacts("ffmpeg", target)
        assert len(rows) == 1
        assert "-gpl-shared-" in rows[0]["url"]
    for target in ("darwin-x64", "darwin-arm64"):
        rows = lock.artifacts("ffmpeg", target)
        assert len(rows) == 1
        assert "ffmpeg.martin-riedl.de" in rows[0]["url"]
    bionic = lock.artifacts("ffmpeg", "linux-arm64-bionic")
    assert len(bionic) == 1
    assert bionic[0]["url"].endswith(".deb")


@pytest.mark.parametrize("target", ["win32-x64", "win32-arm64"])
def test_stage_prunes_windows_btbn_dev_and_doc_files_keeping_runtime(tmp_path, target):
    staged = tmp_path / "staged"
    wrapper = staged / "ffmpeg-n9.0.1-11-ge47273f4d9-win64-gpl-shared-9.0"
    for rel in (
        "bin/ffmpeg.exe",
        "bin/ffprobe.exe",
        "bin/ffplay.exe",
        "bin/avcodec-63.dll",
        "doc/ffmpeg.html",
        "include/libavcodec/avcodec.h",
        "lib/avcodec.lib",
        "lib/avcodec-63.def",
        "lib/libavcodec.dll.a",
        "lib/pkgconfig/libavcodec.pc",
        "presets/libvpx-720p.ffpreset",
        "LICENSE.txt",
    ):
        file_path = wrapper / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"data")

    Ffmpeg().stage(Store(tmp_path / "store"), staged, "9.0.1", target)

    for kept in (
        "bin/ffmpeg.exe",
        "bin/ffprobe.exe",
        "bin/ffplay.exe",
        "bin/avcodec-63.dll",
        "presets/libvpx-720p.ffpreset",
        "LICENSE.txt",
    ):
        assert (staged / kept).is_file(), f"expected {kept} to survive staging"
    for removed in ("doc", "include", "lib"):
        assert not (staged / removed).exists(), f"expected {removed} to be pruned"


def test_stage_keeps_unexpected_dll_in_windows_lib_dir(tmp_path):
    staged = tmp_path / "staged"
    for rel in ("bin/ffmpeg.exe", "lib/avcodec.lib", "lib/extra-runtime.dll"):
        file_path = staged / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"data")

    Ffmpeg().stage(Store(tmp_path / "store"), staged, "9.0.1", "win32-x64")

    assert not (staged / "lib/avcodec.lib").exists()
    assert (staged / "lib/extra-runtime.dll").is_file()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("target", ["linux-x64", "linux-arm64"])
def test_stage_prunes_linux_btbn_docs_headers_and_dev_symlinks(tmp_path, target):
    staged = tmp_path / "staged"
    wrapper = staged / "ffmpeg-n9.0.1-11-ge47273f4d9-linux64-gpl-shared-9.0"
    for rel in (
        "bin/ffmpeg",
        "bin/ffprobe",
        "bin/ffplay",
        "doc/ffmpeg.html",
        "man/man1/ffmpeg.1",
        "include/libavcodec/avcodec.h",
        "lib/libavcodec.so.63.1.101",
        "lib/pkgconfig/libavcodec.pc",
        "presets/libvpx-720p.ffpreset",
        "LICENSE.txt",
    ):
        file_path = wrapper / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"data")
    (wrapper / "lib/libavcodec.so.63").symlink_to("libavcodec.so.63.1.101")
    (wrapper / "lib/libavcodec.so").symlink_to("libavcodec.so.63.1.101")

    Ffmpeg().stage(Store(tmp_path / "store"), staged, "9.0.1", target)

    for kept in (
        "bin/ffmpeg",
        "bin/ffprobe",
        "bin/ffplay",
        "lib/libavcodec.so.63.1.101",
        "presets/libvpx-720p.ffpreset",
        "LICENSE.txt",
    ):
        assert (staged / kept).is_file(), f"expected {kept} to survive staging"
    assert (staged / "lib/libavcodec.so.63").is_symlink()
    assert not (staged / "lib/libavcodec.so").exists()
    assert not (staged / "lib/libavcodec.so").is_symlink()
    for removed in ("doc", "man", "include", "lib/pkgconfig"):
        assert not (staged / removed).exists(), f"expected {removed} to be pruned"


@pytest.mark.platforms("posix")
def test_stage_does_not_follow_doc_symlink_outside_staged_tree(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    sentinel = outside / "keep.txt"
    sentinel.write_text("safe", encoding="utf-8")

    staged = tmp_path / "staged"
    (staged / "bin").mkdir(parents=True)
    (staged / "bin/ffmpeg").write_bytes(b"bin")
    (staged / "doc").symlink_to(outside, target_is_directory=True)

    Ffmpeg().stage(Store(tmp_path / "store"), staged, "9.0.1", "linux-x64")

    assert sentinel.read_text(encoding="utf-8") == "safe"


@pytest.mark.parametrize("target", ["darwin-arm64", "linux-arm64-bionic"])
def test_stage_leaves_non_btbn_targets_untouched(tmp_path, target):
    staged = tmp_path / "staged"
    for rel in ("ffmpeg", "doc/readme.html", "include/x.h"):
        file_path = staged / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(b"data")

    Ffmpeg().stage(Store(tmp_path / "store"), staged, "9.0.1", target)

    assert (staged / "doc/readme.html").is_file()
    assert (staged / "include/x.h").is_file()
