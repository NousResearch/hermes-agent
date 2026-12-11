"""Import conflicts and unsafe archives must fail before replacing data."""

import lzma
import tarfile
from io import BytesIO

import import_stages
import pytest
from archives import DATA, unpack
from dump import stage_snapshot


def test_escaping_link(tmp_path):
    stream = BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        link = tarfile.TarInfo("home/link")
        link.type = tarfile.SYMTYPE
        link.linkname = "../../outside"
        archive.addfile(link)
    with pytest.raises(tarfile.LinkOutsideDestinationError):
        unpack(stream.getvalue(), tmp_path / "dest")
    assert not (tmp_path / "outside").exists()


def test_import_conflict(tmp_path, monkeypatch):
    release = "0.20.0"
    source = tmp_path / "lineages"
    stage = source / release / release
    stage.mkdir(parents=True)
    (source / "SUMMARY.md").write_text(f"|Seed / stage|{release}|", encoding="utf-8")
    tar = lzma.decompress((DATA / release / f"{release}.tar.xz").read_bytes())
    (stage / "home.tar").write_bytes(tar)
    (stage / "snapshot.json").write_bytes(
        import_stages.original(stage_snapshot(unpack(tar, tmp_path / "dest"), tar))
    )
    (source / "coverage.json").write_bytes(b'{"yes": []}')
    (source / "COVERAGE.md").touch()
    fresh = source / f"fresh-{release}" / release
    fresh.mkdir(parents=True)
    for name in ("home.tar", "snapshot.json"):
        (fresh / name).write_bytes((stage / name).read_bytes())
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setattr(import_stages, "DATA", output)
    manifest = output / "manifest.json"
    manifest.write_bytes(b"old")
    with pytest.raises(FileExistsError, match="--overwrite"):
        import_stages.rebuild(source, overwrite=False)
    assert manifest.read_bytes() == b"old" and not (output / release).exists()
    import_stages.rebuild(source, overwrite=True)
    assert lzma.decompress((output / release / f"{release}.tar.xz").read_bytes()) == tar
