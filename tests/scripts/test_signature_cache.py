"""Behavior contracts for scripts/releases/signature_cache.py and its workflow wiring."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import hermes_yaml
import pytest

from scripts.releases import r2, signature_cache
from tests.ci import _gha_expr as gha
from tests.ci import workflow_steps
from tests.ci.desktop_release_roles import DOWNLOADABLE_DISPATCHES, admitted

pytest_plugins = ("tests.scripts.test_release_r2",)

ROOT = Path(__file__).resolve().parents[2]
_NO_DISPOSABLE = {"skip-signed": False, "disposable_run": "", "disposable_channel": ""}
_TRUSTED_CANDIDATE = {**DOWNLOADABLE_DISPATCHES["candidate"], **_NO_DISPOSABLE}
# Dispatches whose admitted commit is unreviewed code: the build runner must not hold the R2 writer.
_UNTRUSTED_DISPATCHES = {
    "commit-claim": {**_TRUSTED_CANDIDATE, "tag": "commit.20261026T180000Z-v0.33.0"},
    "channel-claim": {**_TRUSTED_CANDIDATE, "tag": "channel.20261026T180000Z-v0.33.0"},
    "build-commit": {**DOWNLOADABLE_DISPATCHES["commit"], **_NO_DISPOSABLE},
    "channel": {**DOWNLOADABLE_DISPATCHES["channel"], **_NO_DISPOSABLE},
    "disposable-channel": {**DOWNLOADABLE_DISPATCHES["channel"], "channel": "", "skip-signed": False,
                           "disposable_run": "98765", "disposable_channel": "preview"},
}


def _signature_cache_steps() -> list[tuple[str, dict]]:
    jobs = hermes_yaml.safe_load(
        (ROOT / ".github/workflows/desktop-bundled-release.yml").read_text(encoding="utf-8")
    )["jobs"]
    return [(job_name, step) for job_name, job in jobs.items() for step in job.get("steps", [])
            if "scripts.releases.signature_cache" in str(step.get("run", ""))]


def _step_ctx(inputs: dict, target: str) -> dict:
    return {
        "inputs": inputs,
        "needs": admitted(["validate"], channel=bool(inputs.get("channel") or inputs.get("disposable_channel"))),
        "vars": {"CLOUDFLARE_R2_BUCKET": "hermes-releases"},
        "matrix": {"target": {"label": target}},
        "__status__": {"success": True, "always": True, "failure": False, "cancelled": False},
    }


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
    # One object per entry: a put lands whole, so no reader sees half an entry.
    assert list(r2_server.store) == [f"ci-cache/signatures/v1/win32-x64/{policy}/{k1}/signed.exe"]

    # Second save with one added entry uploads ONLY the new entry (delta).
    _seed_win_entry(src, policy, k2, b"MZ-signed-binary-2")
    r2_server.requests.clear()
    s2 = signature_cache.save_cache("win32-x64", src, creds=creds, base=base, bucket=bucket)
    assert s2.transferred == 1
    assert s2.skipped == 1
    put_paths_2 = [urlsplit(url).path for method, url, _ in r2_server.requests if method == "PUT"]
    assert put_paths_2 == [f"/{bucket}/ci-cache/signatures/v1/win32-x64/{policy}/{k2}/signed.exe"]

    # Restore into an empty dir recovers both entries; restoring again downloads nothing.
    dst = tmp_path / "dst"
    r1 = signature_cache.restore_cache("win32-x64", dst, creds=creds, base=base, bucket=bucket)
    assert r1.remote_entries == 2
    assert r1.transferred == 2
    assert r1.skipped == 0
    # Restore rebuilds each receipt payload-sign-cache.mjs reads beside the binary.
    for key, body in ((k1, b"MZ-signed-binary-1"), (k2, b"MZ-signed-binary-2")):
        assert (dst / policy / key / "signed.exe").read_bytes() == body
        receipt = json.loads((dst / policy / key / "receipt.json").read_text(encoding="utf-8"))
        assert receipt == {"signedHash": hashlib.sha256(body).hexdigest()}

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


def test_interrupted_windows_save_never_pairs_a_receipt_with_other_bytes(r2_server, tmp_path):
    creds, base, bucket = r2.credentials()
    policy, key = _sha("win-policy-1"), _sha("exe-1")
    # A save stopped after the binary; the next build signed the same input again,
    # and the new timestamp made new bytes.
    r2_server.store[f"ci-cache/signatures/v1/win32-x64/{policy}/{key}/signed.exe"] = (b"MZ-signed-run-1", '"run-1"')
    src = tmp_path / "src"
    _seed_win_entry(src, policy, key, b"MZ-signed-run-2")
    signature_cache.save_cache("win32-x64", src, creds=creds, base=base, bucket=bucket)

    dst = tmp_path / "dst"
    signature_cache.restore_cache("win32-x64", dst, creds=creds, base=base, bucket=bucket)
    entry = dst / policy / key
    receipt = json.loads((entry / "receipt.json").read_text(encoding="utf-8"))
    assert receipt["signedHash"] == hashlib.sha256((entry / "signed.exe").read_bytes()).hexdigest()


def test_save_counts_an_entry_another_build_stored_first_as_present(r2_server, tmp_path):
    policy, key = _sha("win-policy-1"), _sha("exe-1")
    stored = f"ci-cache/signatures/v1/win32-x64/{policy}/{key}/signed.exe"
    # A concurrent candidate signed the same input (another timestamp, other bytes)
    # and stored it after this save listed R2.
    r2_server.store[stored] = (b"MZ-signed-by-the-other-build", '"other"')
    r2_server.listing_xml = lambda _query: "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>"
    src = tmp_path / "src"
    _seed_win_entry(src, policy, key, b"MZ-signed-by-this-build")

    assert signature_cache.main(["save", "--target", "win32-x64", "--dir", str(src), "--best-effort"]) == 0
    assert r2_server.store[stored][0] == b"MZ-signed-by-the-other-build"


def test_macos_save_restore_and_ignores_objects_that_are_not_entry_binaries(r2_server, tmp_path):
    creds, base, bucket = r2.credentials()
    src = tmp_path / "mac-src"
    policy = _sha("mac-policy-1")
    k1 = _sha("macho-1")
    _seed_mac_entry(src, policy, k1, b"\xcf\xfa\xed\xfe-signed-macho")

    saved = signature_cache.save_cache("darwin-arm64", src, creds=creds, base=base, bucket=bucket)
    assert saved.transferred == 1
    assert f"ci-cache/signatures/v1/darwin-arm64/{policy}/{k1}/signed" in r2_server.store

    # A receipt with no binary, or a binary under a non-hex key, is not an entry.
    bad_key = _sha("win-incomplete")
    r2_server.store[f"ci-cache/signatures/v1/win32-x64/{policy}/{bad_key}/receipt.json"] = (b"{}", '"etag"')
    r2_server.store[f"ci-cache/signatures/v1/win32-x64/{policy}/not-hex/signed.exe"] = (b"MZ", '"etag"')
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


@pytest.mark.parametrize("dispatch", sorted(_UNTRUSTED_DISPATCHES))
def test_r2_signature_cache_steps_never_run_for_unreviewed_commits(dispatch):
    """Restore and save carry the production R2 writer, so neither may run on a runner building unreviewed code."""
    steps = _signature_cache_steps()
    assert {("restore" if " restore " in step["run"] else "save") for _job, step in steps} == {"restore", "save"}
    for job_name, step in steps:
        for target in ("win32-x64", "darwin-arm64"):
            ctx = _step_ctx(_UNTRUSTED_DISPATCHES[dispatch], target)
            assert not gha.condition(step.get("if"), ctx), (job_name, step["name"], dispatch)
        # A trusted release candidate still restores and saves.
        assert gha.condition(step.get("if"), _step_ctx(_TRUSTED_CANDIDATE, "win32-x64")), (job_name, step["name"])


@pytest.mark.parametrize("has_helper", [False, True], ids=["commit-predates-helper", "commit-has-helper"])
def test_r2_signature_cache_steps_skip_an_admitted_commit_without_the_helper(tmp_path, has_helper):
    """A release can build a commit cut before the helper existed; its cache steps must not fail the leg."""
    if has_helper:
        helper = tmp_path / "scripts/releases/signature_cache.py"
        helper.parent.mkdir(parents=True)
        helper.write_text(
            "import json, os, sys\n"
            "with open(os.environ['GITHUB_OUTPUT'], 'a', encoding='utf-8') as out:\n"
            "    out.write('argv=' + json.dumps(sys.argv[1:]) + '\\n')\n",
            encoding="utf-8",
        )
    ctx = {**_step_ctx(_TRUSTED_CANDIDATE, "win32-x64"), "secrets": {}}
    for job_name, step in _signature_cache_steps():
        # The script itself must skip cleanly; the darwin steps' continue-on-error (a 5 min
        # backstop for a dead R2 link) must not be what keeps the leg green.
        script = {key: value for key, value in step.items() if key != "continue-on-error"}
        outputs = workflow_steps.outputs(script, ctx, tmp_path)
        if has_helper:
            assert json.loads(outputs["argv"])[0] in ("restore", "save"), (job_name, step["name"])
        else:
            assert "argv" not in outputs, (job_name, step["name"])


def test_workflow_wires_r2_signature_cache_and_l1_keys():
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
            if name == "Restore verified payload signatures":
                assert "github.run_id" not in str((step.get("with") or {}).get("key", ""))
            if name == "Save verified payload signatures":
                key = str((step.get("with") or {}).get("key", ""))
                assert "hashFiles('.cache/electron-builder-payload-signatures/**')" in key
                assert "cache-matched-key" in str(step.get("if", ""))

    assert any("win32" in job_name for job_name in found_restore), found_restore
    assert any("darwin" in job_name for job_name in found_restore), found_restore
    assert found_restore == found_save
