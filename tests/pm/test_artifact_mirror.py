"""PM installation and cross-target staging consume the public pinned mirror."""
import contextlib
import hashlib
from http.server import HTTPServer
import importlib
import io
import os
import threading
import zipfile

import pytest

from pm import paths
from pm.lock import Facts, Lockfile
from pm.package import Package
from pm.store import Store, current_target
from tests.pm._range_server import RangeHandler, url
from tests.pm._range_server import dl_server as dl_server  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


@pytest.mark.parametrize("mode", ["install", "stage", "library"])
def test_cold_consumers_recover_after_upstream_removal(tmp_path, dl_server, monkeypatch, mode):
    from pm import artifact_mirror

    engine = importlib.import_module("pm.install")
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("tool.txt", b"pinned and preserved")
    body = data.getvalue()
    if mode == "library":
        from tests.scripts.test_termux_runtime_libs import _build_deb
        deb = tmp_path / "test.deb"
        _build_deb(deb, "libmirror.so", b"pinned and preserved")
        body = deb.read_bytes()
    digest = hashlib.sha256(body).hexdigest()
    monkeypatch.setattr(artifact_mirror, "PUBLIC_PREFIX", url(dl_server, "/archive/"))
    RangeHandler.payloads["/archive/" + digest] = body
    row = {"url": url(dl_server, "/removed.zip"), "sha256": digest}
    monkeypatch.setattr(paths, "partials_root", lambda: tmp_path / "partials")
    if mode == "library":
        from scripts.termux.stage_runtime_libs import stage
        result = stage(tmp_path / "payload", {"libmirror": {**row, "version": "1.0"}})
        assert (result / "libmirror.so").read_bytes().endswith(b"pinned and preserved")
    else:
        package = Package()
        package.name = "mirror-tool"
        store = Store(tmp_path / "store")
        facts = Facts(store.root / "facts.json")
        lock = Lockfile(tmp_path / "lock.json")
        lock.set_pin(package.name, "1.0", {"any": row})
        if mode == "install":
            engine._install(package, lock, facts, store, current_target())
            result = store.entry(facts.get(package.name)["entry"])
        else:
            monkeypatch.setattr(engine, "_lockfile", lambda: lock)
            monkeypatch.setattr(engine, "_store", lambda: store)
            monkeypatch.setattr(engine, "get_package", lambda _: package)
            result = engine.stage_only(package.name, "linux-arm64-bionic")
        assert (result / "tool.txt").read_bytes() == b"pinned and preserved"
    assert any(path == "/archive/" + digest for path, *_ in RangeHandler.ranges_seen)


def test_npm_artifacts_follow_the_users_npm_registry(tmp_path, monkeypatch):
    """#123132: lock URLs name registry.npmjs.org; ~/.npmrc or npm_config_registry picks the mirror."""
    from pm.artifact_mirror import pinned_source

    digest = "a" * 64
    lock_url = "https://registry.npmjs.org/npm/-/npm-10.9.2.tgz"
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    for key in [k for k in os.environ if k.lower().startswith("npm_config_")]:
        monkeypatch.delenv(key)
    assert pinned_source(lock_url, tmp_path / "npm.tgz", digest).url == lock_url
    (tmp_path / ".npmrc").write_text("; corp\nregistry = https://npm.corp.example/npm/\n", encoding="utf-8")
    assert pinned_source(lock_url, tmp_path / "npm.tgz", digest).url == "https://npm.corp.example/npm/npm/-/npm-10.9.2.tgz"
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://env.corp.example")
    assert pinned_source(lock_url, tmp_path / "npm.tgz", digest).url == "https://env.corp.example/npm/-/npm-10.9.2.tgz"
    # An http-scheme mirror line must not produce an http tarball URL: the
    # downloader's https-only policy would refuse it and updates would fail
    # forever (#146742). Mirrors serve the same pinned bytes over https.
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "http://registry.npmmirror.com")
    assert pinned_source(lock_url, tmp_path / "npm.tgz", digest).url == "https://registry.npmmirror.com/npm/-/npm-10.9.2.tgz"
    (tmp_path / ".npmrc").write_text("registry=http://mirror.corp.example/npm/\n", encoding="utf-8")
    monkeypatch.delenv("NPM_CONFIG_REGISTRY")
    assert pinned_source(lock_url, tmp_path / "npm.tgz", digest).url == "https://mirror.corp.example/npm/npm/-/npm-10.9.2.tgz"
    other = "https://github.com/x/y/releases/download/v1/y.tgz"
    assert pinned_source(other, tmp_path / "y.tgz", digest).url == other


def test_both_pnpm_archives_follow_the_users_npm_registry(tmp_path, monkeypatch):
    """pnpm's executable (a scoped @pnpm/exe.* package) and its launcher both come from the mirror."""
    from pm.artifact_mirror import pinned_source
    from pm.lock import Lockfile
    from pm.paths import lockfile_path

    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "https://npm.corp.example/npm/")
    artifacts = [a for target in ("linux-x64", "win32-arm64", "linux-arm64-bionic")
                 for a in Lockfile(lockfile_path()).artifacts("pnpm", target)]
    assert artifacts
    for artifact in artifacts:
        path = artifact["url"].removeprefix("https://registry.npmjs.org/")
        assert path != artifact["url"]
        source = pinned_source(artifact["url"], tmp_path / "pnpm.tgz", artifact["sha256"])
        assert source.url == "https://npm.corp.example/npm/" + path


_PNPM_PATH = "/@pnpm/exe.linux-x64/-/exe.linux-x64-12.15.0.tgz"
_PNPM_LOCK_URL = "https://registry.npmjs.org" + _PNPM_PATH


@pytest.fixture
def no_proxy_env(monkeypatch):
    """urllib honours proxy variables in any case; a developer's proxy must not carry 127.0.0.2."""
    for key in [k for k in os.environ if k.lower() in ("http_proxy", "https_proxy", "all_proxy", "no_proxy")]:
        monkeypatch.delenv(key)


@contextlib.contextmanager
def _lan_mirror(handler=RangeHandler):
    """A plain-http npm registry on an address the downloader does not treat as loopback."""
    server = HTTPServer(("127.0.0.2", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.2:{server.server_port}/"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.platforms("linux")  # all of 127/8 answers on Linux; macOS binds only 127.0.0.1
@pytest.mark.parametrize("tampered", [False, True])
def test_plain_http_npm_mirror_serves_pinned_bytes(tmp_path, monkeypatch, dl_server, no_proxy_env, tampered):
    """#150032: an http LAN registry in ~/.npmrc may serve a pinned artifact; the pin still decides."""
    from pm.artifact_mirror import pinned_source
    from pm.downloader import Download, HashError

    body = b"pinned pnpm tarball"
    RangeHandler.payloads[_PNPM_PATH] = b"tampered with mirror" if tampered else body
    with _lan_mirror() as lan_mirror:
        monkeypatch.setenv("NPM_CONFIG_REGISTRY", lan_mirror)
        source = pinned_source(_PNPM_LOCK_URL, tmp_path / "pnpm.tgz", hashlib.sha256(body).hexdigest())
        assert source.url.startswith(lan_mirror)
        download = Download([source], partials_dir=tmp_path / "partials")
        if tampered:
            with pytest.raises(HashError):
                download.run()
            assert not source.dest.exists()
        else:
            assert download.run() == [source.dest]
            assert source.dest.read_bytes() == body


class _Dialed(Exception):
    pass


@pytest.mark.parametrize("config,refused", [
    ("{}\n", False),
    ("security:\n  require_https_downloads: true\n", True),
    ("security: [\n", True),  # a broken security policy must not widen transport
])
def test_require_https_downloads_refuses_the_http_npm_mirror(tmp_path, monkeypatch, config, refused):
    """security.require_https_downloads opts out of the http npm mirror: its pinned URL is refused before any dial."""
    from hermes_cli.config import get_config_path
    from pm.downloader import Download, Source

    get_config_path().write_text(config, encoding="utf-8")
    mirror = "http://127.0.0.2:9/"
    source = Source(mirror + "tool.tgz", tmp_path / "t", "a" * 64, http_mirror=mirror)

    def dial(*_args, **_kwargs):
        raise _Dialed

    monkeypatch.setattr(Download, "_probe", dial)
    expected = (pytest.raises(ValueError, match=r"refusing non-https url: .*\(security.require_https_downloads is on\)")
                if refused else pytest.raises(_Dialed))
    with expected:
        Download([source], partials_dir=tmp_path / "p").run()


_STRICT = "security:\n  require_https_downloads: true\n"


def test_require_https_downloads_accepts_verified_cached_bytes(tmp_path, monkeypatch):
    """A cache hit is local bytes the pin already verified: strict mode refuses transport, not those."""
    from hermes_cli.config import get_config_path
    from pm.artifact_mirror import pinned_source
    from pm.downloader import Download

    get_config_path().write_text(_STRICT, encoding="utf-8")
    monkeypatch.setenv("NPM_CONFIG_REGISTRY", "http://127.0.0.2:9/")
    body = b"pinned pnpm tarball"
    source = pinned_source(_PNPM_LOCK_URL, tmp_path / "pnpm.tgz", hashlib.sha256(body).hexdigest())
    assert source.plain_http()
    monkeypatch.setattr(Download, "_probe", lambda *_a, **_k: pytest.fail("a cache hit dialed the mirror"))

    source.dest.write_bytes(body)
    assert Download([source], partials_dir=tmp_path / "p").run() == [source.dest]
    source.dest.write_bytes(b"stale")  # a miss is still refused before any request
    with pytest.raises(ValueError, match="security.require_https_downloads is on"):
        Download([source], partials_dir=tmp_path / "p").run()


def test_require_https_downloads_keeps_the_loopback_mirror_size_cap(tmp_path, monkeypatch):
    """Strict mode leaves a loopback http registry allowed, and still capped like any http mirror."""
    from hermes_cli.config import get_config_path
    from pm.downloader import _HTTP_MIRROR_MAX_BYTES, Download, Source

    get_config_path().write_text(_STRICT, encoding="utf-8")
    mirror = "http://localhost:4873/"
    source = Source(mirror + "tool.tgz", tmp_path / "t", "a" * 64, http_mirror=mirror)
    limits = []

    def dial(_self, _url, limit=None):
        limits.append(limit)
        raise _Dialed

    monkeypatch.setattr(Download, "_probe", dial)
    with pytest.raises(_Dialed):
        Download([source], partials_dir=tmp_path / "p").run()
    assert limits == [_HTTP_MIRROR_MAX_BYTES]


@pytest.mark.parametrize("source", ["lock row", "fallback"])
def test_plain_http_is_only_for_the_users_npm_mirror(tmp_path, source):
    """A pinned lock row or archive on http stays refused: only the npmrc registry chose http."""
    from pm.downloader import Download, Source

    digest = "a" * 64
    http_url = "http://127.0.0.2:9/tool.tgz"  # refuses at once if the policy ever dials it
    plan = (Source(http_url, tmp_path / "t", digest) if source == "lock row"
            else Source("https://example.invalid/tool.tgz", tmp_path / "t", digest, fallbacks=(http_url,)))
    with pytest.raises(ValueError, match="non-https"):
        Download([plan], partials_dir=tmp_path / "p").run()


def test_plain_http_stays_refused_without_a_pin(tmp_path):
    """Unpinned downloads (model catalog) have no hash to fall back on, so http is still refused."""
    from pm.downloader import Download, Source

    with pytest.raises(ValueError, match="non-https"):
        Download([Source("http://192.168.1.20:4873/model.gguf", tmp_path / "m")], partials_dir=tmp_path / "p").run()


def _zip_bytes(entries: dict[str, bytes]) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return data.getvalue()


def test_windows_install_prefers_signed_mirror_and_upgrades_unsigned_facts(tmp_path, dl_server, monkeypatch):
    """#159730/#170260: win32 installs use signed/sha256/<signed> when mapped and replace old unsigned installs."""
    import json
    from pm import artifact_mirror
    from pm.store import fetch_entry_name

    engine = importlib.import_module("pm.install")
    unsigned_zip = _zip_bytes({"llama-server.exe": b"unsigned"})
    signed_zip = _zip_bytes({"llama-server.exe": b"signed"})
    vc_zip = _zip_bytes({"vcruntime.dll": b"ms-signed"})
    unsigned_sha = hashlib.sha256(unsigned_zip).hexdigest()
    signed_sha = hashlib.sha256(signed_zip).hexdigest()
    vc_sha = hashlib.sha256(vc_zip).hexdigest()

    RangeHandler.payloads["/upstream/llama.zip"] = unsigned_zip
    RangeHandler.payloads["/upstream/vc.zip"] = vc_zip
    RangeHandler.payloads["/signed/" + signed_sha] = signed_zip
    monkeypatch.setattr(artifact_mirror, "SIGNED_PUBLIC_PREFIX", url(dl_server, "/signed/"))
    manifest = tmp_path / "signed-artifacts.json"
    manifest.write_text(json.dumps({"schema": 1, "win32": {}}), encoding="utf-8")
    monkeypatch.setattr(artifact_mirror, "SIGNED_ARTIFACTS_PATH", manifest)
    monkeypatch.setattr(paths, "partials_root", lambda: tmp_path / "partials")

    package = Package()
    package.name = "signed-tool"
    store = Store(tmp_path / "store")
    facts = Facts(store.root / "facts.json")
    lock = Lockfile(tmp_path / "lock.json")
    rows = [
        {"url": url(dl_server, "/upstream/llama.zip"), "sha256": unsigned_sha},
        {"url": url(dl_server, "/upstream/vc.zip"), "sha256": vc_sha},
    ]
    from typing import Any
    lock_rows: dict[str, Any] = {"win32-x64": rows, "linux-x64": rows[0]}
    lock.set_pin(package.name, "12969", lock_rows)

    # Before a signed mapping exists, install uses upstream.
    engine._install(package, lock, facts, store, "win32-x64")
    before_fact = facts.get(package.name)
    assert before_fact is not None
    entry = store.entry(before_fact["entry"])
    assert (entry / "llama-server.exe").read_bytes() == b"unsigned"
    assert before_fact["artifacts"] == [unsigned_sha, vc_sha]

    # Once mapped, a subsequent install replaces the unsigned entry without hitting upstream llama.zip.
    manifest.write_text(json.dumps({"schema": 1, "win32": {unsigned_sha: signed_sha}}), encoding="utf-8")
    RangeHandler.ranges_seen.clear()
    progress_urls: list[str] = []
    engine._install(
        package, lock, facts, store, "win32-x64",
        progress=lambda _stage, _done, _total, _label: None,
        download_progress=lambda _done, _total, ranges: progress_urls.extend(ranges),
    )
    after_fact = facts.get(package.name)
    assert after_fact is not None
    assert (entry / "llama-server.exe").read_bytes() == b"signed"
    assert (entry / "vcruntime.dll").read_bytes() == b"ms-signed"
    assert after_fact["artifacts"] == [signed_sha, vc_sha]
    assert not store.entry(fetch_entry_name(signed_sha)).exists()
    seen_paths = {path for path, *_ in RangeHandler.ranges_seen}
    assert "/signed/" + signed_sha in seen_paths
    assert "/upstream/llama.zip" not in seen_paths
    # Progress keeps the lockfile URL so multi-archive label matching stays intact.
    assert url(dl_server, "/upstream/llama.zip") in progress_urls

    # Non-Windows targets ignore the win32 signed mapping even for an identical digest.
    RangeHandler.ranges_seen.clear()
    linux_entry = engine._install(package, lock, facts, store, "linux-x64")
    assert (linux_entry / "llama-server.exe").read_bytes() == b"unsigned"
    assert not any(path.startswith("/signed/") for path, *_ in RangeHandler.ranges_seen)


@pytest.mark.parametrize("failure", ["missing", "tampered"])
def test_mapped_signed_artifact_fails_closed_without_unsigned_downgrade(tmp_path, dl_server, monkeypatch, failure):
    import json
    from pm import artifact_mirror
    from pm.package import InstallError

    engine = importlib.import_module("pm.install")
    unsigned_zip = _zip_bytes({"llama-server.exe": b"unsigned"})
    signed_zip = _zip_bytes({"llama-server.exe": b"signed"})
    unsigned_sha = hashlib.sha256(unsigned_zip).hexdigest()
    signed_sha = hashlib.sha256(signed_zip).hexdigest()

    RangeHandler.payloads["/upstream/llama.zip"] = unsigned_zip
    if failure == "tampered":
        RangeHandler.payloads["/signed/" + signed_sha] = b"not-the-signed-zip"
    monkeypatch.setattr(artifact_mirror, "SIGNED_PUBLIC_PREFIX", url(dl_server, "/signed/"))
    manifest = tmp_path / "signed-artifacts.json"
    manifest.write_text(json.dumps({"schema": 1, "win32": {unsigned_sha: signed_sha}}), encoding="utf-8")
    monkeypatch.setattr(artifact_mirror, "SIGNED_ARTIFACTS_PATH", manifest)
    monkeypatch.setattr(paths, "partials_root", lambda: tmp_path / "partials")

    package = Package()
    package.name = "fail-closed-tool"
    store = Store(tmp_path / "store")
    facts = Facts(store.root / "facts.json")
    lock = Lockfile(tmp_path / "lock.json")
    lock.set_pin(package.name, "1", {"win32-x64": {"url": url(dl_server, "/upstream/llama.zip"), "sha256": unsigned_sha}})

    with pytest.raises(InstallError):
        engine._install(package, lock, facts, store, "win32-x64")
    assert facts.get(package.name) is None
    assert not any(path == "/upstream/llama.zip" for path, *_ in RangeHandler.ranges_seen)


@pytest.mark.parametrize("bad", ['{"schema": 2, "win32": {}}', '{"schema": 1, "win32": {"bad": "x"}}', '{"schema": 1}'])
def test_malformed_signed_artifacts_manifest_raises(tmp_path, bad):
    from pm.artifact_mirror import load_signed_artifacts

    manifest = tmp_path / "signed-artifacts.json"
    manifest.write_text(bad, encoding="utf-8")
    with pytest.raises(ValueError):
        load_signed_artifacts(manifest)


@pytest.mark.parametrize(
    ("target", "reason", "expected"),
    [
        ("win32-x64", "llama-server.exe --version exited 3236495362", True),
        ("win32-x64", "llama-server.exe --version exited -1058471934", True),
        ("win32-arm64", "could not exec llama-server.exe: [WinError 4551] blocked", True),
        ("win32-x64", "llama-server.exe --version exited 1", False),
        ("linux-x64", "llama-server --version exited 3236495362", False),
    ],
)
def test_application_control_remedy_and_probe_reason(tmp_path, target, reason, expected):
    import subprocess
    from pm.package import Package, _probe_reason, application_control_remedy

    remedy = application_control_remedy(target, reason)
    assert ("Smart App Control" in remedy) is expected
    assert Package().repair_staged_verification(tmp_path, target, reason) == (reason, remedy)
    if expected and "exited" in reason:
        code = int(reason.rsplit(" ", 1)[-1])
        proc = subprocess.CompletedProcess(["llama-server.exe", "--version"], code, b"", b"")
        msg = _probe_reason(tmp_path / "llama-server.exe", proc)
        assert "0xC0E90002" in msg and "Smart App Control" in msg


def test_install_attaches_application_control_remedy_when_subclass_repair_returns_empty(tmp_path, dl_server, monkeypatch):
    from pm.package import InstallError

    engine = importlib.import_module("pm.install")
    body = _zip_bytes({"llama-server.exe": b"unsigned"})
    digest = hashlib.sha256(body).hexdigest()
    RangeHandler.payloads["/upstream/sac.zip"] = body
    monkeypatch.setattr(paths, "partials_root", lambda: tmp_path / "partials")

    class _BlockedPackage(Package):
        name = "sac-tool"

        def verify(self, entry, target):
            return "llama-server.exe --version exited 3236495362"

        def repair_staged_verification(self, entry, target, reason):
            return reason, ""

    store = Store(tmp_path / "store")
    facts = Facts(store.root / "facts.json")
    lock = Lockfile(tmp_path / "lock.json")
    lock.set_pin("sac-tool", "1", {"win32-x64": {"url": url(dl_server, "/upstream/sac.zip"), "sha256": digest}})
    with pytest.raises(InstallError) as exc_info:
        engine._install(_BlockedPackage(), lock, facts, store, "win32-x64")
    assert "Smart App Control" in exc_info.value.remedy


def test_publish_attaches_application_control_remedy_when_published_verify_fails(tmp_path):
    from pm.package import InstallError

    engine = importlib.import_module("pm.install")
    store = Store(tmp_path / "store")
    store.root.mkdir()
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "llama-server.exe").write_bytes(b"bin")
    entry = store.entry("sac-pub")
    prev = store.entry("sac-pub.prev")

    class _PublishedBlocked(Package):
        name = "sac-pub"

        def verify(self, _entry, _target):
            return "could not exec llama-server.exe: [WinError 4551] blocked"

    with pytest.raises(InstallError) as exc_info:
        with engine._publish_entry(_PublishedBlocked(), store, staged, entry, prev, "win32-x64"):
            pass
    assert "Smart App Control" in exc_info.value.remedy


def test_stage_only_and_payload_record_tools_use_signed_digest(tmp_path, dl_server, monkeypatch):
    import json
    from pm import artifact_mirror, build_operations
    from scripts.bundles import payload as bundle_payload

    engine = importlib.import_module("pm.install")
    signed_zip = _zip_bytes({"llama-server.exe": b"signed"})
    unsigned_sha = "a" * 64
    signed_sha = hashlib.sha256(signed_zip).hexdigest()
    RangeHandler.payloads["/signed/" + signed_sha] = signed_zip
    monkeypatch.setattr(artifact_mirror, "SIGNED_PUBLIC_PREFIX", url(dl_server, "/signed/"))
    manifest = tmp_path / "signed-artifacts.json"
    manifest.write_text(json.dumps({"schema": 1, "win32": {unsigned_sha: signed_sha}}), encoding="utf-8")
    monkeypatch.setattr(artifact_mirror, "SIGNED_ARTIFACTS_PATH", manifest)
    monkeypatch.setattr(paths, "partials_root", lambda: tmp_path / "partials")

    package = Package()
    package.name = "stage-signed"
    store = Store(tmp_path / "store")
    lock = Lockfile(tmp_path / "lock.json")
    lock.set_pin(package.name, "1", {"win32-x64": {"url": url(dl_server, "/upstream/x.zip"), "sha256": unsigned_sha}})
    lock.save()
    monkeypatch.setattr(engine, "_lockfile", lambda: lock)
    monkeypatch.setattr(engine, "_store", lambda: store)
    monkeypatch.setattr(engine, "get_package", lambda _: package)
    staged = engine.stage_only(package.name, "win32-x64")
    assert json.loads((staged / ".pm-stage-pin.json").read_text(encoding="utf-8")) == {
        "target": "win32-x64",
        "sha256": [signed_sha],
    }

    root = tmp_path / "bundle"
    entry = root / "tools" / staged.name
    entry.mkdir(parents=True)
    (entry / "llama-server.exe").write_bytes(b"signed")
    import pm.registry
    monkeypatch.setattr(pm.registry, "get_package", lambda _: package)
    bundle_payload.record_tools(root, lock.path, "win32-x64", {package.name: staged.name})
    recorded = Facts(root / "tools/facts.json").get(package.name)
    assert recorded is not None and recorded["artifacts"] == [signed_sha]

    # Two packages whose distinct upstream hashes collapse to the same signed hash cannot share a wave.
    other = Package()
    other.name = "stage-signed-2"
    other_unsigned = "c" * 64
    manifest.write_text(
        json.dumps({"schema": 1, "win32": {unsigned_sha: signed_sha, other_unsigned: signed_sha}}),
        encoding="utf-8",
    )
    lock.set_pin(other.name, "1", {"win32-x64": {"url": url(dl_server, "/upstream/y.zip"), "sha256": other_unsigned}})
    waves = build_operations._install_waves([package, other], lock, "win32-x64")
    assert len(waves) == 2
