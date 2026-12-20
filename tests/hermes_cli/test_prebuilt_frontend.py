"""Release frontends install from a verified archive, and a 1 GB host does not compile."""

from __future__ import annotations

import hashlib
import io
import tarfile
from pathlib import Path

import pytest

from hermes_cli import prebuilt_frontend
from tests.hermes_cli.test_source_build import source_checkout, source_products


def test_one_gigabyte_host_cannot_compile_the_dashboard():
    assert prebuilt_frontend.web_compile_supported(1024) is False
    assert prebuilt_frontend.web_compile_supported(2048) is True
    reason = prebuilt_frontend.refuse_web_compile_reason(980)
    assert reason is not None
    assert "980 MB" in reason
    assert "prebuilt web UI" in reason


def test_release_tag_and_asset_names():
    assert prebuilt_frontend.frontend_asset_name("v1.0.8") == "hermes-frontend-v1.0.8.tar.gz"
    assert prebuilt_frontend._TAG.fullmatch("v1.0.8")
    assert prebuilt_frontend._TAG.fullmatch("canary.20261220T080916Z-v1.0.8")
    assert prebuilt_frontend._TAG.fullmatch("main") is None


def test_archive_extract_refuses_a_path_escape(tmp_path):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        payload = b"nope"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(payload)
        tar.addfile(info, fileobj=io.BytesIO(payload))
    with pytest.raises(ValueError, match="escapes"):
        prebuilt_frontend._safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_install_prebuilt_frontend_unpacks_a_matching_archive(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    web = root / "hermes_cli" / "web_dist"
    tui = root / "ui-tui" / "dist"
    packed_web = tmp_path / "pack" / "hermes_cli" / "web_dist"
    packed_tui = tmp_path / "pack" / "ui-tui" / "dist"
    packed_web.mkdir(parents=True)
    packed_tui.mkdir(parents=True)
    (packed_web / "index.html").write_text("dashboard", encoding="utf-8")
    (packed_web / "hermes-build.json").write_text("{}", encoding="utf-8")
    (packed_tui / "entry.js").write_text("tui", encoding="utf-8")
    (packed_tui / "hermes-build.json").write_text("{}", encoding="utf-8")

    archive = tmp_path / "hermes-frontend-v1.0.8.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(packed_web, arcname="hermes_cli/web_dist")
        tar.add(packed_tui, arcname="ui-tui/dist")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    monkeypatch.setattr(prebuilt_frontend, "exact_release_tag", lambda _root: "v1.0.8")
    monkeypatch.setattr(prebuilt_frontend, "origin_repository", lambda _root: "NousResearch/hermes-agent")
    monkeypatch.setattr(
        "hermes_cli.source_build.source_product_current",
        lambda _root, product, out: (out / ("index.html" if product == "web" else "entry.js")).is_file(),
    )

    def fake_download(url: str, dest: Path) -> None:
        if url.endswith(".sha256"):
            dest.write_text(f"{digest}  {archive.name}\n", encoding="utf-8")
        else:
            dest.write_bytes(archive.read_bytes())

    monkeypatch.setattr(prebuilt_frontend, "_download", fake_download)
    root.mkdir()
    assert prebuilt_frontend.install_prebuilt_frontend(root) is True
    assert (web / "index.html").read_text(encoding="utf-8") == "dashboard"
    assert (tui / "entry.js").read_text(encoding="utf-8") == "tui"


def test_low_memory_update_does_not_start_the_dashboard_compile(source_products, monkeypatch):
    from hermes_cli.source_build import ProductBuildError, build_update_products
    from tests.hermes_cli.test_source_build import _events

    root, _acquired = source_products
    monkeypatch.setattr(prebuilt_frontend, "install_prebuilt_frontend", lambda _root: False)
    monkeypatch.setattr(prebuilt_frontend, "refuse_web_compile_reason", lambda memory_mb=None: "too small")
    with pytest.raises(ProductBuildError, match="too small"):
        build_update_products(root, desktop=False)
    steps = [event["step"] for event in _events(root)]
    assert "tui" in steps
    assert "web" not in steps
    assert not (root / "hermes_cli/web_dist/index.html").exists()
