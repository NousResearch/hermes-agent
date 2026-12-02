"""Behavior contracts for scripts/releases/signature_cache.py and its workflow wiring."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import hermes_yaml
import pytest

from scripts.releases import r2, signature_cache

pytest_plugins = ("tests.scripts.test_release_r2",)

ROOT = Path(__file__).resolve().parents[2]


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _seed_win_entry(root: Path, policy: str, key: str, body: bytes) -> Path:
    entry = root / policy / key
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "signed.exe").write_bytes(body)
    (entry / "receipt.json").write_text(
        json.dumps({"signedHash": hashlib.sha256(body).hexdigest()}),
        encoding="utf-8",
    )
    return entry


def _seed_mac_entry(root: Path, policy: str, key: str, body: bytes) -> Path:
    entry = root / policy / key
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "signed").write_bytes(body)
    return entry


def test_windows_save_delta_and_restore_roundtrip(r2_server, tmp_path):
    creds, base, bucket = r2.credentials()
    src = tmp_path / "src"
    policy = _sha("win-policy-1")
    k1, k2 = _sha("exe-1"), _sha("exe-2")
    _seed_win_entry(src, policy, k1, b"MZ-signed-binary-1")
    # Stray temp dirs and non-hex directories must never be uploaded.
    (src / policy / ".tmp-partial").mkdir(parents=True)
    (src / policy / ".tmp-partial" / "signed.exe").write_bytes(b"incomplete")
    (src / "not-a-policy" / k1).mkdir(parents=True)
    (src / "not-a-policy" / k1 / "signed.exe").write_bytes(b"ignored")

    s1 = signature_cache.save_cache("win32-x64", src, creds=creds, base=base, bucket=bucket)
    assert s1.transferred == 1
    assert s1.skipped == 0
    prefix = f"ci-cache/signatures/v1/win32-x64/{policy}/{k1}/"
    assert f"{prefix}signed.exe" in r2_server.store
    assert f"{prefix}receipt.json" in r2_server.store
    assert len(r2_server.store) == 2

    # Upload order puts signed.exe before receipt.json so readers never see a half-written pair.
    put_paths = [urlsplit(url).path for method, url, _ in r2_server.requests if method == "PUT"]
    assert put_paths.index(f"/{bucket}/{prefix}signed.exe") < put_paths.index(f"/{bucket}/{prefix}receipt.json")

    # Second save with one added entry uploads ONLY the new entry (delta).
    _seed_win_entry(src, policy, k2, b"MZ-signed-binary-2")
    r2_server.requests.clear()
    s2 = signature_cache.save_cache("win32-x64", src, creds=creds, base=base, bucket=bucket)
    assert s2.transferred == 1
    assert s2.skipped == 1
    put_paths_2 = [urlsplit(url).path for method, url, _ in r2_server.requests if method == "PUT"]
    assert len(put_paths_2) == 2
    assert all(k2 in path for path in put_paths_2)

    # Restore into an empty dir recovers both entries; restoring again downloads nothing.
    dst = tmp_path / "dst"
    r1 = signature_cache.restore_cache("win32-x64", dst, creds=creds, base=base, bucket=bucket)
    assert r1.remote_entries == 2
    assert r1.transferred == 2
    assert r1.skipped == 0
    assert (dst / policy / k1 / "signed.exe").read_bytes() == b"MZ-signed-binary-1"
    assert (dst / policy / k2 / "signed.exe").read_bytes() == b"MZ-signed-binary-2"

    # L1-already-populated restore skips every entry already on disk (0 object GETs).
    r2_server.requests.clear()
    r2_res = signature_cache.restore_cache("win32-x64", dst, creds=creds, base=base, bucket=bucket)
    assert r2_res.transferred == 0
    assert r2_res.skipped == 2
    object_gets = [
        url for method, url, _ in r2_server.requests
        if method == "GET" and "list-type" not in url
    ]
    assert object_gets == []


def test_macos_save_restore_and_ignores_incomplete_windows_entries(r2_server, tmp_path):
    creds, base, bucket = r2.credentials()
    src = tmp_path / "mac-src"
    policy = _sha("mac-policy-1")
    k1 = _sha("macho-1")
    _seed_mac_entry(src, policy, k1, b"\xcf\xfa\xed\xfe-signed-macho")

    saved = signature_cache.save_cache("darwin-arm64", src, creds=creds, base=base, bucket=bucket)
    assert saved.transferred == 1
    assert f"ci-cache/signatures/v1/darwin-arm64/{policy}/{k1}/signed" in r2_server.store

    # Seed an incomplete Windows entry (missing receipt.json): restore must skip it.
    bad_key = _sha("win-incomplete")
    r2_server.store[f"ci-cache/signatures/v1/win32-x64/{policy}/{bad_key}/signed.exe"] = (b"MZ", '"etag"')
    win_dst = tmp_path / "win-dst"
    win_res = signature_cache.restore_cache("win32-x64", win_dst, creds=creds, base=base, bucket=bucket)
    assert win_res.remote_entries == 0
    assert win_res.transferred == 0
    assert not (win_dst / policy / bad_key).exists()

    mac_dst = tmp_path / "mac-dst"
    mac_res = signature_cache.restore_cache("darwin-arm64", mac_dst, creds=creds, base=base, bucket=bucket)
    assert mac_res.transferred == 1
    assert (mac_dst / policy / k1 / "signed").read_bytes() == b"\xcf\xfa\xed\xfe-signed-macho"


def test_disposable_run_reads_production_cache_but_refuses_writes(r2_server, tmp_path, monkeypatch):
    creds, base, bucket = r2.credentials()
    policy = _sha("prod-policy")
    k1 = _sha("prod-bin")
    prod_src = tmp_path / "prod-src"
    _seed_mac_entry(prod_src, policy, k1, b"verified-prod-signed")
    signature_cache.save_cache("darwin-arm64", prod_src, creds=creds, base=base, bucket=bucket)

    monkeypatch.setenv("R2_DISPOSABLE_RUN", "98765")
    monkeypatch.setenv("GITHUB_REPOSITORY_ID", "12345")

    # Restore still reads production ci-cache/signatures/v1/ read-only.
    disp_dst = tmp_path / "disp-dst"
    restored = signature_cache.restore_cache("darwin-arm64", disp_dst, creds=creds, base=base, bucket=bucket)
    assert restored.transferred == 1
    assert (disp_dst / policy / k1 / "signed").read_bytes() == b"verified-prod-signed"

    # Save refuses to write during a disposable run.
    with pytest.raises(ValueError, match="disposable"):
        signature_cache.save_cache("darwin-arm64", disp_dst, creds=creds, base=base, bucket=bucket)
    assert signature_cache.main(["save", "--target", "darwin-arm64", "--dir", str(disp_dst)]) == 0


def test_rejects_invalid_targets_and_sets_private_cache_control():
    for bad in ("linux-x64", "../win32-x64", "win32_x64", ""):
        with pytest.raises(ValueError, match="Unsupported signature cache target"):
            signature_cache.required_files_for_target(bad)
    assert r2.cache_control_for("ci-cache/signatures/v1/win32-x64/a/b/signed.exe") == "private, no-store"


def test_workflow_wires_r2_signature_cache_and_gates_untrusted_saves():
    jobs = hermes_yaml.safe_load(
        (ROOT / ".github/workflows/desktop-bundled-release.yml").read_text(encoding="utf-8")
    )["jobs"]

    found_restore: set[str] = set()
    found_save: set[str] = set()
    for job_name, job in jobs.items():
        for step in job.get("steps", []):
            name = step.get("name", "")
            run = str(step.get("run", ""))
            if "scripts.releases.signature_cache restore" in run:
                found_restore.add(job_name)
                assert "--best-effort" in run
            if "scripts.releases.signature_cache save" in run:
                found_save.add(job_name)
                expr = str(step.get("if", ""))
                for guard in (
                    "inputs.build_commit == ''",
                    "inputs.channel == ''",
                    "!startsWith(inputs.tag, 'commit.')",
                    "!startsWith(inputs.tag, 'channel.')",
                    "inputs.disposable_run == ''",
                    "inputs.disposable_channel == ''",
                ):
                    assert guard in expr, f"{job_name}/{name} missing guard {guard!r}"
            if name == "Restore verified payload signatures":
                assert "github.run_id" not in str((step.get("with") or {}).get("key", ""))
            if name == "Save verified payload signatures":
                key = str((step.get("with") or {}).get("key", ""))
                assert "hashFiles('.cache/electron-builder-payload-signatures/**')" in key
                assert "cache-matched-key" in str(step.get("if", ""))

    assert any("win32" in job_name for job_name in found_restore), found_restore
    assert any("darwin" in job_name for job_name in found_restore), found_restore
    assert found_restore == found_save
