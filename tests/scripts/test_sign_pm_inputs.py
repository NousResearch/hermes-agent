"""CI signs on-demand Windows llama.cpp archives and updates the sidecar manifest."""
from __future__ import annotations

import hashlib
import http.server
import io
import json
from pathlib import Path
import threading
import tomllib
import zipfile

import pytest
from ruamel.yaml import YAML

from scripts.releases import r2
from tests.ci.desktop_release_roles import gate
from tests.scripts.test_release_r2 import r2_server as r2_server  # noqa: PLC0414

ROOT = Path(__file__).resolve().parents[2]


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _write_repo(repo: Path, packages: dict, *, signed: dict | None = None) -> None:
    pm_dir = repo / "pm"
    pm_dir.mkdir(parents=True, exist_ok=True)
    (pm_dir / "lock.json").write_text(json.dumps({"schema": 1, "packages": packages}), encoding="utf-8")
    (pm_dir / "termux_runtime_libs.json").write_text(json.dumps({"libs": {}}), encoding="utf-8")
    if signed is not None:
        (pm_dir / "signed-artifacts.json").write_text(json.dumps(signed, indent=2) + "\n", encoding="utf-8")


class _PublicMirror:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self.payloads = dict(payloads)
        self.requests: list[tuple[str, str]] = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                owner.requests.append(("HEAD", self.path))
                body = owner.payloads.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def test_real_repo_selects_only_windows_llamacpp_zips_and_excludes_vc_vsix():
    from scripts.ci.sign_pm_inputs import SIGNED_PACKAGES, signable_windows_pins

    lock = json.loads((ROOT / "pm/lock.json").read_text(encoding="utf-8"))
    expected: set[str] = set()
    for pkg_name in SIGNED_PACKAGES:
        artifacts = lock["packages"].get(pkg_name, {}).get("artifacts", {})
        for target, entry in artifacts.items():
            if not target.startswith("win32-"):
                continue
            items = entry if isinstance(entry, list) else [entry]
            for item in items:
                if item["url"].endswith(".zip"):
                    expected.add(item["sha256"])

    pins = signable_windows_pins(ROOT)
    assert pins
    assert all(p.url.endswith(".zip") for p in pins)
    assert all(p.name.startswith("llamacpp-") for p in pins)
    assert all("@win32-" in p.name for p in pins)
    assert not any(".vsix" in p.url for p in pins)
    assert not any("darwin" in p.name or "linux" in p.name for p in pins)
    assert len({p.sha256 for p in pins}) == len(pins)
    assert {p.sha256 for p in pins} == expected


def test_sync_signs_missing_reuses_present_prunes_stale_and_is_deterministic(tmp_path, r2_server):
    from pm.artifact_mirror import object_key, signed_object_key
    from scripts.ci.archive_inputs import Archive
    from scripts.ci.sign_pm_inputs import sync_signed_artifacts

    raw_a = _make_zip({"llama-server.exe": b"MZ-unsigned-a", "ggml.dll": b"MZ-dll-a", "README.txt": b"keep me"})
    raw_b = _make_zip({"llama-server.exe": b"MZ-unsigned-b", "README.txt": b"keep b"})
    sha_a = hashlib.sha256(raw_a).hexdigest()
    sha_b = hashlib.sha256(raw_b).hexdigest()
    r2_server.store[object_key(sha_a)] = (raw_a, '"etag-a"')
    r2_server.store[object_key(sha_b)] = (raw_b, '"etag-b"')

    existing_signed_b = b"already-signed-zip-b"
    signed_sha_b = hashlib.sha256(existing_signed_b).hexdigest()
    r2_server.store[signed_object_key(signed_sha_b)] = (existing_signed_b, '"etag-sb"')
    stale_sha = "f" * 64
    stale_signed = "e" * 64
    r2_server.store[signed_object_key(stale_signed)] = (b"old-release-bytes", '"etag-stale"')

    repo = tmp_path / "repo"
    _write_repo(
        repo,
        {
            "llamacpp-cpu": {
                "version": "1",
                "artifacts": {
                    "win32-x64": [
                        {"url": "https://upstream.test/llama-x64.zip", "sha256": sha_a},
                        {"url": "https://upstream.test/vc.vsix", "sha256": "1" * 64},
                    ],
                    "win32-arm64": {"url": "https://upstream.test/llama-arm64.zip", "sha256": sha_b},
                    "linux-x64": {"url": "https://upstream.test/llama-linux.tar.gz", "sha256": "2" * 64},
                },
            },
            "ripgrep": {
                "version": "1",
                "artifacts": {"win32-x64": {"url": "https://upstream.test/rg.zip", "sha256": "3" * 64}},
            },
        },
        signed={"schema": 1, "win32": {sha_b: signed_sha_b, stale_sha: stale_signed}},
    )

    signed_dirs: list[Path] = []

    def fake_signer(directory: Path) -> None:
        signed_dirs.append(directory)
        for path in sorted(directory.rglob("*")):
            if path.is_file() and path.suffix.lower() in (".exe", ".dll", ".pyd", ".node"):
                path.write_bytes(path.read_bytes() + b"-SIGNED")

    archive = Archive(*r2.credentials())
    first = sync_signed_artifacts(repo, archive=archive, signer=fake_signer)
    assert len(signed_dirs) == 1
    assert first.changed is True
    assert first.signed == 1
    assert first.reused == 1
    assert first.pruned == 1
    assert set(first.mapping) == {sha_a, sha_b}
    assert first.mapping[sha_b] == signed_sha_b
    signed_sha_a = first.mapping[sha_a]
    assert signed_sha_a != sha_a
    # Immutable PUT with readback; stale R2 object is never deleted.
    puts = [r for r in r2_server.requests if r[0] == "PUT"]
    assert len(puts) == 1
    assert puts[0][2]["If-None-Match"] == "*"
    assert signed_object_key(signed_sha_a) in r2_server.store
    assert signed_object_key(stale_signed) in r2_server.store

    uploaded_bytes = r2_server.store[signed_object_key(signed_sha_a)][0]
    with zipfile.ZipFile(io.BytesIO(uploaded_bytes)) as zf:
        assert zf.namelist() == ["README.txt", "ggml.dll", "llama-server.exe"]
        assert zf.read("README.txt") == b"keep me"
        assert zf.read("llama-server.exe") == b"MZ-unsigned-a-SIGNED"
        assert zf.read("ggml.dll") == b"MZ-dll-a-SIGNED"
        assert all(info.date_time == (2026, 1, 1, 0, 0, 0) for info in zf.infolist())

    # Second run with the updated manifest written does no signing and no PUTs.
    (repo / "pm/signed-artifacts.json").write_text(
        json.dumps({"schema": 1, "win32": first.mapping}, indent=2) + "\n",
        encoding="utf-8",
    )
    r2_server.requests.clear()
    second = sync_signed_artifacts(repo, archive=archive, signer=fake_signer)
    assert second.changed is False
    assert second.signed == 0
    assert second.reused == 2
    assert second.pruned == 0
    assert not any(r[0] == "PUT" for r in r2_server.requests)

    # Re-signing with force reproduces the exact same deterministic zip digest.
    forced = sync_signed_artifacts(repo, archive=archive, signer=fake_signer, force=True)
    assert forced.mapping[sha_a] == signed_sha_a


def test_sync_resigns_when_recorded_signed_object_is_missing_from_r2(tmp_path, r2_server):
    from pm.artifact_mirror import object_key, signed_object_key
    from scripts.ci.archive_inputs import Archive
    from scripts.ci.sign_pm_inputs import sync_signed_artifacts

    raw = _make_zip({"llama-server.exe": b"MZ-raw"})
    sha = hashlib.sha256(raw).hexdigest()
    r2_server.store[object_key(sha)] = (raw, '"etag"')
    repo = tmp_path / "repo"
    _write_repo(
        repo,
        {"llamacpp-cpu": {"version": "1", "artifacts": {"win32-x64": {"url": "https://u.test/a.zip", "sha256": sha}}}},
        signed={"schema": 1, "win32": {sha: "d" * 64}},
    )

    def fake_signer(directory: Path) -> None:
        (directory / "llama-server.exe").write_bytes(b"MZ-raw-SIGNED")

    result = sync_signed_artifacts(repo, archive=Archive(*r2.credentials()), signer=fake_signer)
    assert result.changed is True
    assert result.signed == 1
    assert result.reused == 0
    assert signed_object_key(result.mapping[sha]) in r2_server.store


@pytest.mark.parametrize("tamper", ["modify-non-pe", "add-file", "drop-file", "no-op"])
def test_sync_refuses_unexpected_signer_mutation_without_uploading(tmp_path, r2_server, tamper):
    from pm.artifact_mirror import object_key
    from scripts.ci.archive_inputs import Archive
    from scripts.ci.sign_pm_inputs import sync_signed_artifacts

    raw = _make_zip({"llama-server.exe": b"MZ-raw", "README.txt": b"original"})
    sha = hashlib.sha256(raw).hexdigest()
    r2_server.store[object_key(sha)] = (raw, '"etag"')
    repo = tmp_path / "repo"
    _write_repo(
        repo,
        {"llamacpp-cpu": {"version": "1", "artifacts": {"win32-x64": {"url": "https://u.test/a.zip", "sha256": sha}}}},
    )

    def bad_signer(directory: Path) -> None:
        if tamper == "modify-non-pe":
            (directory / "llama-server.exe").write_bytes(b"MZ-raw-SIGNED")
            (directory / "README.txt").write_bytes(b"tampered")
        elif tamper == "add-file":
            (directory / "llama-server.exe").write_bytes(b"MZ-raw-SIGNED")
            (directory / "extra.txt").write_bytes(b"surprise")
        elif tamper == "drop-file":
            (directory / "README.txt").unlink()
        # no-op leaves all files untouched

    with pytest.raises(ValueError):
        sync_signed_artifacts(repo, archive=Archive(*r2.credentials()), signer=bad_signer)
    assert not any(r[0] == "PUT" for r in r2_server.requests)


@pytest.mark.parametrize("kind", ["traversal", "symlink", "duplicate"])
def test_sync_refuses_unsafe_zip_members(tmp_path, r2_server, kind):
    from pm.artifact_mirror import object_key
    from scripts.ci.archive_inputs import Archive
    from scripts.ci.sign_pm_inputs import sync_signed_artifacts

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        if kind == "traversal":
            zf.writestr("../escape.dll", b"MZ-bad")
        elif kind == "symlink":
            info = zipfile.ZipInfo("link.dll")
            info.external_attr = (0o120777 << 16)
            zf.writestr(info, "target.dll")
        else:
            zf.writestr("llama-server.exe", b"MZ-1")
            zf.writestr("llama-server.exe", b"MZ-2")
    raw = buf.getvalue()
    sha = hashlib.sha256(raw).hexdigest()
    r2_server.store[object_key(sha)] = (raw, '"etag"')
    repo = tmp_path / "repo"
    _write_repo(
        repo,
        {"llamacpp-cpu": {"version": "1", "artifacts": {"win32-x64": {"url": "https://u.test/a.zip", "sha256": sha}}}},
    )
    with pytest.raises(ValueError):
        sync_signed_artifacts(repo, archive=Archive(*r2.credentials()), signer=lambda _d: None)
    assert not any(r[0] == "PUT" for r in r2_server.requests)


def test_check_and_verify_public_detects_missing_and_unreachable_entries(tmp_path, monkeypatch):
    from pm import artifact_mirror
    from scripts.ci.sign_pm_inputs import check_signed_artifacts, main

    sha = "a" * 64
    signed_sha = "b" * 64
    repo = tmp_path / "repo"
    _write_repo(
        repo,
        {"llamacpp-cpu": {"version": "1", "artifacts": {"win32-x64": {"url": "https://u.test/a.zip", "sha256": sha}}}},
        signed={"schema": 1, "win32": {}},
    )
    assert check_signed_artifacts(repo) == [f"missing signed mapping for llamacpp-cpu@win32-x64 ({sha})"]

    manifest = tmp_path / "candidate.json"
    manifest.write_text(json.dumps({"schema": 1, "win32": {sha: signed_sha}}), encoding="utf-8")
    mirror = _PublicMirror({f"/signed/{signed_sha}": b"signed-bytes"})
    try:
        monkeypatch.setattr(artifact_mirror, "SIGNED_PUBLIC_PREFIX", f"{mirror.url}/signed/")
        assert check_signed_artifacts(repo, manifest_path=manifest, verify_public=True) == []
        assert mirror.requests == [("HEAD", f"/signed/{signed_sha}")]

        del mirror.payloads[f"/signed/{signed_sha}"]
        problems = check_signed_artifacts(repo, manifest_path=manifest, verify_public=True)
        assert len(problems) == 1 and signed_sha in problems[0]

        from pm import paths

        monkeypatch.setattr(paths, "repo_root", lambda: repo)
        assert main(["--check", "--manifest", str(manifest), "--verify-public"]) == 1
    finally:
        mirror.stop()


def test_manifest_packaging_codeowners_and_workflow_isolation(tmp_path):
    import subprocess
    from pm.artifact_mirror import load_signed_artifacts

    empty_manifest = tmp_path / "empty.json"
    empty_manifest.write_text(json.dumps({"schema": 1, "win32": {}}), encoding="utf-8")
    assert load_signed_artifacts(empty_manifest) == {}
    # Repository manifest must validate cleanly both empty (initial) and once populated by the bot PR.
    assert isinstance(load_signed_artifacts(), dict)
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "signed-artifacts.json" in pyproject["tool"]["setuptools"]["package-data"]["pm"]
    codeowners = (ROOT / ".github/CODEOWNERS").read_text(encoding="utf-8")
    assert "/pm/signed-artifacts.json" in codeowners

    workflow = YAML(typ="base").load((ROOT / ".github/workflows/sign-pm-inputs.yml").read_text(encoding="utf-8"))
    assert not {"pull_request", "pull_request_target"} & workflow["on"].keys()
    assert "push" in workflow["on"] and "workflow_dispatch" in workflow["on"]
    assert workflow["on"]["push"]["branches"] == ["main"]
    assert workflow["on"]["workflow_call"]["inputs"]["reusable"]["type"] == "boolean"
    assert workflow["on"]["workflow_call"]["inputs"]["reusable"]["default"] == "true"

    sign = workflow["jobs"]["sign"]
    assert sign["environment"] == "release-signing"
    assert "windows" in sign["runs-on"]
    check_step = next(s for s in sign["steps"] if s.get("id") == "env-check")
    full_env = {
        "CLOUDFLARE_R2_ACCOUNT_ID": "acct",
        "CLOUDFLARE_R2_ACCESS_KEY_ID": "key",
        "CLOUDFLARE_R2_SECRET_ACCESS_KEY": "secret",
        "CLOUDFLARE_R2_BUCKET": "bucket",
        "AZURE_CLIENT_ID": "cid",
        "AZURE_TENANT_ID": "tid",
        "AZURE_SIGN_ENDPOINT": "https://ep",
        "AZURE_SIGN_ACCOUNT": "acc",
        "AZURE_SIGN_PROFILE": "prof",
        "AZURE_SIGN_PUBLISHER": "CN=Nous",
    }
    gh_out = tmp_path / "env-check.out"
    subprocess.run(["bash", "-c", check_step["run"]], env={**full_env, "GITHUB_OUTPUT": str(gh_out)}, check=True)
    assert gh_out.read_text(encoding="utf-8").strip() == "ready=true"
    for key in full_env:
        gh_out.write_text("", encoding="utf-8")
        proc = subprocess.run(
            ["bash", "-c", check_step["run"]],
            env={**full_env, key: "", "GITHUB_OUTPUT": str(gh_out)},
            check=True,
            capture_output=True,
            text=True,
        )
        assert gh_out.read_text(encoding="utf-8").strip() == "ready=false", key
        assert "::notice::" in proc.stdout and key in proc.stdout

    sign_idx = next(i for i, s in enumerate(sign["steps"]) if s.get("id") == "env-check")
    ready_steps = {"env-check": {"outputs": {"ready": "true"}}}
    unready_steps = {"env-check": {"outputs": {"ready": "false"}}}
    for step in sign["steps"][sign_idx + 1 :]:
        if "upload-artifact" in step.get("uses", ""):
            assert gate(step["if"], {}, {}, job_if=False, steps={"sign": {"outputs": {"changed": "true"}}})
            assert not gate(step["if"], {}, {}, job_if=False, steps={"sign": {"outputs": {"changed": ""}}})
        else:
            assert gate(step["if"], {}, {}, job_if=False, steps=ready_steps), step.get("name")
            assert not gate(step["if"], {}, {}, job_if=False, steps=unready_steps), step.get("name")

    open_pr = workflow["jobs"]["open-pr"]
    assert open_pr["environment"] == "trusted-automation"
    assert open_pr["needs"] == ["sign"]
    assert "CLOUDFLARE_R2_SECRET_ACCESS_KEY" not in str(open_pr)
    assert "AZURE_CLIENT_ID" not in str(open_pr)
    assert any("--verify-public" in s.get("run", "") for s in open_pr["steps"])
    open_if = open_pr["if"]
    changed_needs = {"sign": {"result": "success", "outputs": {"changed": "true"}}}
    assert gate(open_if, {}, changed_needs, github={"event_name": "push"})
    assert gate(open_if, {"force": False}, changed_needs, github={"event_name": "workflow_dispatch"})
    assert not gate(open_if, {"reusable": True}, changed_needs, github={"event_name": "push"})


def test_sync_propagates_non_404_head_errors_and_signed_keys_survive_canary_gc(tmp_path, r2_server, monkeypatch):
    from pm.artifact_mirror import signed_object_key
    from scripts.ci.archive_inputs import Archive
    from scripts.ci.sign_pm_inputs import sync_signed_artifacts

    sha = "a" * 64
    signed_sha = "b" * 64
    assert r2.canary_doomed_keys([signed_object_key(signed_sha)], "99999999") == []
    repo = tmp_path / "repo"
    _write_repo(
        repo,
        {"llamacpp-cpu": {"version": "1", "artifacts": {"win32-x64": {"url": "https://u.test/a.zip", "sha256": sha}}}},
        signed={"schema": 1, "win32": {sha: signed_sha}},
    )
    original = r2.signed_request

    def deny(method, url, **kwargs):
        if method == "HEAD":
            raise r2.R2RequestError(method, url, 403)
        return original(method, url, **kwargs)

    monkeypatch.setattr(r2, "signed_request", deny)
    with pytest.raises(r2.R2RequestError):
        sync_signed_artifacts(repo, archive=Archive(*r2.credentials()), signer=lambda _d: None)


def test_cli_writes_output_manifest_and_github_output(tmp_path, r2_server, monkeypatch):
    from pm import paths
    from pm.artifact_mirror import signed_object_key
    from scripts.ci.sign_pm_inputs import main

    sha = "a" * 64
    signed_sha = "b" * 64
    r2_server.store[signed_object_key(signed_sha)] = (b"signed", '"etag"')
    repo = tmp_path / "repo"
    _write_repo(
        repo,
        {"llamacpp-cpu": {"version": "1", "artifacts": {"win32-x64": {"url": "https://u.test/a.zip", "sha256": sha}}}},
        signed={"schema": 1, "win32": {sha: signed_sha}},
    )
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    out = tmp_path / "out/signed.json"
    gh_out = tmp_path / "gh.out"
    assert main(["--output", str(out), "--github-output", str(gh_out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {"schema": 1, "win32": {sha: signed_sha}}
    assert gh_out.read_text(encoding="utf-8").splitlines() == [
        "changed=false",
        "signed=0",
        "reused=1",
        "pruned=0",
    ]


def test_default_signer_invokes_node_script_with_timeout(tmp_path, monkeypatch):
    import shutil
    import subprocess
    from scripts.ci.sign_pm_inputs import _SIGN_TIMEOUT, _default_signer

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(FileNotFoundError):
        _default_signer(tmp_path)

    calls: list[tuple[list[str], dict[str, object]]] = []
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None)
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: calls.append((argv, kwargs)))
    target = tmp_path / "extracted"
    _default_signer(tmp_path)(target)
    assert calls == [(
        ["/usr/bin/node", str(tmp_path / "apps/desktop/scripts/sign-pm-directory.mjs"), str(target)],
        {"cwd": tmp_path, "check": True, "timeout": _SIGN_TIMEOUT},
    )]
