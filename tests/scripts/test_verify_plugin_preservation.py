"""Unit tests for the plugin upgrade-preservation verifier.

tests/install/e2e-assets/verify-plugin-preservation.py is the standalone
hook the release E2E drivers call before and after a real upgrade. These
tests exercise it against a real temp HERMES_HOME (real files, real
symlinks) — no source-reading, no mocks of the filesystem.

The verifier must be read-only against the scanned home and must catch
deletion and modification of every recorded entry kind: regular files,
wrapper markers, directory trees, symlinks (identity + target), and the
externally-owned sidecar witness file a symlinked plugin runtime points at.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

from pm.filesystem import is_junction

_HERE = os.path.dirname(os.path.abspath(__file__))
VERIFIER = os.path.join(
    _HERE, "..", "install", "e2e-assets", "verify-plugin-preservation.py"
)

_spec = importlib.util.spec_from_file_location("verify_plugin_preservation", VERIFIER)
vpp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vpp)


def _make_link(target, link):
    try:
        os.symlink(str(target), str(link), target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        # Windows without symlink privilege: same reparse-point shape.
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


def _remove_link(link):
    if os.path.islink(str(link)):
        os.remove(str(link))
    else:  # NTFS junction
        os.rmdir(str(link))


@pytest.fixture()
def home(tmp_path):
    """A controlled temp HERMES_HOME with a non-dependency directory wrapper
    plugin: marker + payload + a symlink to an external runtime whose witness
    file lives OUTSIDE the home (externally-owned), plus a second plugin in a
    profile tree. No pyproject anywhere in the scanned root — the fixture is
    directory-only, so the scanner cannot recurse into a dependency graph and
    the test needs no network/Torch."""
    h = tmp_path / "hermes-home"
    if os.name != "nt":
        vpp.seed_fixtures(h, tmp_path / "external-mnemosyne-runtime")
        (h / "profiles/e2e-preserve").rename(h / "profiles/work")
        return h
    # Retained native NTFS fixture until the shared-seed successor runs on Windows.
    # active-home plugin: directory wrapper with marker + payload
    plugin = h / "plugins" / "mnemosyne-wrapper"
    plugin.mkdir(parents=True)
    (plugin / "mnemosyne-wrapper.json").write_text('{"wrapper": true}\n', encoding="utf-8")
    (plugin / "plugin.py").write_bytes(b"PAYLOAD-BYTES-0\n")
    # external runtime, owned outside the home, reached through a symlink
    external = tmp_path / "external-mnemosyne-runtime"
    external.mkdir()
    (external / "sidecar-witness.txt").write_text("external-witness-v1\n", encoding="utf-8")
    (external / "engine.bin").write_bytes(b"\x00\x01\x02")
    _make_link(external, plugin / "runtime")
    # profile plugin tree
    pplugin = h / "profiles" / "work" / "plugins" / "second-plugin"
    pplugin.mkdir(parents=True)
    (pplugin / "marker.json").write_text('{"p": 1}\n', encoding="utf-8")
    (pplugin / "data.bin").write_bytes(b"profile-bytes\n")
    return h


@pytest.mark.parametrize("relative,action,category", [
    ("plugins/mnemosyne-wrapper/plugin.py", "delete", "deleted"),
    ("plugins", "tree", "deleted"),
    ("plugins/mnemosyne-wrapper/mnemosyne-wrapper.json", "change", "modified"),
    ("plugins/mnemosyne-wrapper/runtime", "repoint", "modified"),
    ("plugins/mnemosyne-wrapper/runtime/sidecar-witness.txt", "change", "modified"),
    ("plugins/mnemosyne-wrapper/runtime/engine.bin", "delete", "modified"),
    ("profiles/work/plugins/second-plugin/data.bin", "delete", "deleted"),
    ("plugins/wrapper-b/empty-cache", "tree", "deleted"),
    ("plugins/fresh-from-upgrade/b.txt", "add", "added"),
])
def test_preservation_cli_fault_matrix(home, tmp_path, relative, action, category):
    empty = home / "plugins/wrapper-b/empty-cache"
    empty.mkdir(parents=True)
    snapshot = tmp_path / "snap.json"
    report = tmp_path / "report.json"
    command = [sys.executable, VERIFIER, "verify", "--home", str(home),
               "--snapshot", str(snapshot), "--report", str(report)]
    def fingerprint():
        return {str(p): (p.read_bytes() if p.is_file() else None, p.lstat().st_mtime_ns,
                         os.readlink(p) if p.is_symlink() or is_junction(p) else None)
                for root in (home, tmp_path / "external-mnemosyne-runtime") for p in root.rglob("*")}
    before = fingerprint()
    result = subprocess.run([sys.executable, VERIFIER, "snapshot", "--home", str(home), "--out", str(snapshot)],
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    entries = json.loads(snapshot.read_text(encoding="utf-8-sig"))["entries"]
    assert {"plugins/mnemosyne-wrapper/plugin.py", "profiles/work/plugins/second-plugin/data.bin",
            "plugins/mnemosyne-wrapper/mnemosyne-wrapper.json", "plugins/wrapper-b/empty-cache"} <= entries.keys()
    assert entries["plugins/wrapper-b/empty-cache"] == {"kind": "dir"}
    link = entries["plugins/mnemosyne-wrapper/runtime"]
    assert link["kind"] == "symlink" and link["target_resolves"] and link["target_kind"] == "dir"
    assert {"engine.bin", "sidecar-witness.txt"} <= link["target_tree"].keys()
    assert subprocess.run(command, capture_output=True, text=True, timeout=30, check=False).returncode == 0
    assert fingerprint() == before
    target = home / relative
    if action == "repoint":
        other = tmp_path / "other-runtime"
        other.mkdir()
        _remove_link(target)
        _make_link(other, target)
    elif action == "tree":
        shutil.rmtree(target)
    elif action == "delete":
        target.unlink()
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"tampered or added")
    before = fingerprint()
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == (0 if action == "add" else 1), result.stderr
    data = json.loads(report.read_text(encoding="utf-8-sig"))
    affected = "plugins/mnemosyne-wrapper/runtime" if "/runtime/" in relative else relative
    assert affected in data[category]
    assert data["ok"] == (action == "add")
    assert fingerprint() == before


def test_empty_snapshot_is_inconclusive(tmp_path):
    # Zero recorded entries cannot prove anything: the CLI refuses.
    empty_home = tmp_path / "bare-home"
    empty_home.mkdir()
    snap_file = tmp_path / "empty-snap.json"
    r1 = subprocess.run(
        [sys.executable, VERIFIER, "snapshot", "--home", str(empty_home),
         "--out", str(snap_file)],
        capture_output=True, text=True,
        check=False,
    )
    assert r1.returncode == 3
    assert "ZERO entries" in r1.stderr
    snap_file.write_text(json.dumps(vpp.snapshot_home(str(empty_home))), encoding="utf-8")
    r2 = subprocess.run(
        [sys.executable, VERIFIER, "verify", "--home", str(empty_home),
         "--snapshot", str(snap_file)],
        capture_output=True, text=True,
        check=False,
    )
    assert r2.returncode == 3
    assert "INCONCLUSIVE" in r2.stderr


@pytest.mark.platforms("posix")
def test_unreadable_path_is_hard_error(home, tmp_path):
    # A scanner that cannot see a path must fail loudly, not skip silently.
    # Skip where chmod-based unreadability is not enforceable (Windows).
    if os.geteuid() == 0:
        pytest.skip("root can read chmod-000 directories")
    secret = home / "plugins" / "mnemosyne-wrapper" / "locked"
    secret.mkdir()
    (secret / "x.txt").write_text("data", encoding="utf-8")
    os.chmod(secret, 0o000)
    try:
        with pytest.raises((OSError, vpp.ScanError)):
            vpp.snapshot_home(str(home))
    finally:
        os.chmod(secret, 0o755)


def test_missing_home_fails_snapshot(tmp_path):
    proc = subprocess.run(
        [sys.executable, VERIFIER, "snapshot", "--home", str(tmp_path / "nope"),
         "--out", str(tmp_path / "x.json")],
        capture_output=True, text=True,
        check=False,
    )
    assert proc.returncode == 2


def test_release_fixture_seed_is_shared_and_never_repairs_damage(tmp_path):
    home, external = tmp_path / "home", tmp_path / "external"
    args = [sys.executable, VERIFIER, "seed", "--home", str(home), "--external", str(external)]
    result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    snap = vpp.snapshot_home(str(home))
    runtime = snap["entries"]["plugins/mnemosyne-wrapper/runtime"]
    assert runtime["target_tree"]["engine.bin"]["kind"] == "file"
    witness = external / "sidecar-witness.txt"
    witness.unlink()
    retry = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
    assert retry.returncode != 0
    assert not witness.exists()
    assert not vpp.verify_home(str(home), snap)["ok"]


def _write_catalog_sidecar(plugin_dir, *, catalog_name="hermes-mobile-app-connector",
                           repo="https://github.com/NousResearch/hermes-official-plugins",
                           sha="4dd02de3c380f04ec8980f18dd3df14fbfb4028c",
                           tier="official", installed_at="2026-12-07T21:23:27Z", extra=None):
    payload = {
        "catalog_name": catalog_name,
        "repo": repo,
        "sha": sha,
        "tier": tier,
        "installed_at": installed_at,
    }
    if extra:
        payload.update(extra)
    (plugin_dir / ".hermes-catalog.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )


def test_staging_dirs_and_transient_root_files_ignored_while_user_paths_protected(home, tmp_path):
    e2e_plugins = home / "profiles" / "e2e-second" / "plugins"
    prev_uuid = ".previous-" + ("deadbeef" * 4)
    staging_paths = [
        e2e_plugins / ".install-tl0g1tpi" / "plugin" / ".git",
        e2e_plugins / ".update-abcd1234" / "plugin",
        e2e_plugins / ".repin-preview-9999abcd" / "plugin",
        e2e_plugins / prev_uuid,
        home / "plugins" / ".install-root1234" / "plugin",
    ]
    for path in staging_paths:
        path.mkdir(parents=True)
        (path / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    transient_files = [
        e2e_plugins / ".install-metadata.json.lock",
        e2e_plugins / ".install-metadata.json.tmp-abcd1234.tmp",
        e2e_plugins / ".publish-xyz12345",
        home / "plugins" / ".install-metadata.json.lock",
    ]
    for path in transient_files:
        path.write_text("transient", encoding="utf-8")

    user_similar_dir = home / "plugins" / ".previous-notes"
    user_similar_dir.mkdir()
    (user_similar_dir / "keep.txt").write_text("user-owned-root-dir\n", encoding="utf-8")
    user_similar_file = home / "plugins" / ".publish-user-notes"
    user_similar_file.write_text("user-owned-root-file\n", encoding="utf-8")

    nested_user = home / "plugins" / "mnemosyne-wrapper" / ".install-notes"
    nested_user.mkdir()
    (nested_user / "keep.txt").write_text("user-owned\n", encoding="utf-8")
    (home / "plugins" / "mnemosyne-wrapper" / ".publish-config").write_text("cfg=1\n", encoding="utf-8")
    (home / "plugins" / "mnemosyne-wrapper" / ".install-metadata.json.lock").write_text("user\n", encoding="utf-8")

    ext_link_target = tmp_path / "ext-staging-named"
    ext_link_target.mkdir()
    (ext_link_target / "witness.txt").write_text("linked\n", encoding="utf-8")
    _make_link(ext_link_target, home / "plugins" / ".install-userlink")

    snap = vpp.snapshot_home(str(home))
    entries = snap["entries"]
    assert not any(".install-tl0g1tpi" in k or ".update-abcd1234" in k
                   or ".repin-preview-9999abcd" in k or prev_uuid in k
                   or ".install-root1234" in k for k in entries)
    assert "profiles/e2e-second/plugins/.install-metadata.json.lock" not in entries
    assert "profiles/e2e-second/plugins/.install-metadata.json.tmp-abcd1234.tmp" not in entries
    assert "profiles/e2e-second/plugins/.publish-xyz12345" not in entries
    assert "plugins/.install-metadata.json.lock" not in entries
    assert "profiles/e2e-second/plugins" in entries
    assert "plugins/.previous-notes/keep.txt" in entries
    assert "plugins/.publish-user-notes" in entries
    assert "plugins/mnemosyne-wrapper/.install-notes/keep.txt" in entries
    assert "plugins/mnemosyne-wrapper/.publish-config" in entries
    assert "plugins/mnemosyne-wrapper/.install-metadata.json.lock" in entries
    assert "plugins/.install-userlink" in entries

    for path in (
        e2e_plugins / ".install-tl0g1tpi",
        e2e_plugins / ".update-abcd1234",
        e2e_plugins / ".repin-preview-9999abcd",
        e2e_plugins / prev_uuid,
        home / "plugins" / ".install-root1234",
    ):
        shutil.rmtree(path)
    for path in transient_files:
        path.unlink()

    finished = e2e_plugins / "hermes-mobile-app-connector"
    finished.mkdir(parents=True)
    (finished / "plugin.yaml").write_text("name: hermes-mobile-app-connector\n", encoding="utf-8")
    _write_catalog_sidecar(finished)

    report = vpp.verify_home(str(home), snap)
    assert report["ok"], report
    assert report["deleted"] == []
    assert report["modified"] == {}
    assert "profiles/e2e-second/plugins/hermes-mobile-app-connector/plugin.yaml" in report["added"]

    shutil.rmtree(user_similar_dir)
    user_similar_file.unlink()
    bad_similar = vpp.verify_home(str(home), snap)
    assert not bad_similar["ok"]
    assert "plugins/.previous-notes/keep.txt" in bad_similar["deleted"]
    assert "plugins/.publish-user-notes" in bad_similar["deleted"]

    user_similar_dir.mkdir()
    (user_similar_dir / "keep.txt").write_text("user-owned-root-dir\n", encoding="utf-8")
    user_similar_file.write_text("user-owned-root-file\n", encoding="utf-8")

    (nested_user / "keep.txt").unlink()
    bad_nested = vpp.verify_home(str(home), snap)
    assert not bad_nested["ok"]
    assert "plugins/mnemosyne-wrapper/.install-notes/keep.txt" in bad_nested["deleted"]

    (nested_user / "keep.txt").write_text("user-owned\n", encoding="utf-8")
    _remove_link(home / "plugins" / ".install-userlink")
    bad_link = vpp.verify_home(str(home), snap)
    assert not bad_link["ok"]
    assert "plugins/.install-userlink" in bad_link["deleted"]


@pytest.mark.parametrize("marker_name", [
    "default-plugins.installing-hermes-mobile-app-connector",
    "default-plugins.placed-hermes-mobile-app-connector",
    "left-core.installing-hermes-mobile-app-connector",
    "left-core.placed-hermes-mobile-app-connector",
])
def test_in_flight_auto_plugin_install_excluded_while_sibling_user_plugins_protected(home, marker_name):
    profile = home / "profiles" / "e2e-second"
    plugins = profile / "plugins"
    connector = plugins / "hermes-mobile-app-connector"
    connector.mkdir(parents=True)
    (connector / "plugin.yaml").write_text("name: hermes-mobile-app-connector\nversion: 2.0.2\n", encoding="utf-8")
    _write_catalog_sidecar(connector, installed_at="2026-12-07T21:23:27Z")

    user_plugin = plugins / "user-sibling"
    user_plugin.mkdir(parents=True)
    (user_plugin / "keep.txt").write_text("do-not-touch\n", encoding="utf-8")

    (plugins / ".install-metadata.json").write_text(json.dumps({
        "hermes-mobile-app-connector": {
            "pinned": True,
            "revision": "4dd02de3c380f04ec8980f18dd3df14fbfb4028c",
            "source": "https://github.com/NousResearch/hermes-official-plugins#hermes-mobile-app-connector",
            "catalog": {"name": "hermes-mobile-app-connector", "tier": "official"},
        },
        "user-sibling": {
            "pinned": True,
            "revision": "1" * 40,
            "source": "https://example.com/user-sibling",
        },
    }, indent=2) + "\n", encoding="utf-8")

    cache = profile / "cache"
    cache.mkdir(parents=True)
    marker = cache / marker_name
    marker.write_text("", encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    assert not any("hermes-mobile-app-connector" in k for k in snap["entries"])
    assert "profiles/e2e-second/plugins/user-sibling/keep.txt" in snap["entries"]

    shutil.rmtree(connector)
    connector.mkdir(parents=True)
    (connector / "plugin.yaml").write_text("name: hermes-mobile-app-connector\nversion: 2.0.3\n", encoding="utf-8")
    _write_catalog_sidecar(connector, sha="b" * 40, installed_at="2026-12-07T21:26:59Z")
    (plugins / ".install-metadata.json").write_text(json.dumps({
        "hermes-mobile-app-connector": {
            "pinned": True,
            "revision": "b" * 40,
            "source": "https://github.com/NousResearch/hermes-official-plugins#hermes-mobile-app-connector",
            "catalog": {"name": "hermes-mobile-app-connector", "tier": "official"},
        },
        "user-sibling": {
            "pinned": True,
            "revision": "1" * 40,
            "source": "https://example.com/user-sibling",
        },
    }, indent=2) + "\n", encoding="utf-8")
    marker.unlink()

    report = vpp.verify_home(str(home), snap)
    assert report["ok"], report
    assert report["deleted"] == []
    assert report["modified"] == {}

    (user_plugin / "keep.txt").write_text("corrupted\n", encoding="utf-8")
    bad = vpp.verify_home(str(home), snap)
    assert not bad["ok"]
    assert "profiles/e2e-second/plugins/user-sibling/keep.txt" in bad["modified"]


def test_in_flight_marker_maps_catalog_name_to_different_directory_and_never_hides_post_snapshot_damage(home):
    profile = home / "profiles" / "e2e-second"
    plugins = profile / "plugins"
    aliased = plugins / "mobile-connector-dir"
    aliased.mkdir(parents=True)
    (aliased / "plugin.yaml").write_text("name: mobile-connector-dir\n", encoding="utf-8")
    _write_catalog_sidecar(aliased, catalog_name="hermes-mobile-app-connector")
    (plugins / ".install-metadata.json").write_text(json.dumps({
        "mobile-connector-dir": {"catalog": {"name": "hermes-mobile-app-connector"}},
    }), encoding="utf-8")
    cache = profile / "cache"
    cache.mkdir(parents=True)
    marker = cache / "default-plugins.installing-hermes-mobile-app-connector"
    marker.write_text("", encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    assert not any("mobile-connector-dir" in k for k in snap["entries"])
    # Still marked in-flight during verify and absent from baseline: verify skips walking it
    # (so an active install discarding files mid-walk cannot fail verification).
    mid_verify = vpp.verify_home(str(home), snap)
    assert mid_verify["ok"], mid_verify
    assert not any("mobile-connector-dir" in k for k in mid_verify["added"])

    marker.unlink()
    _write_catalog_sidecar(aliased, catalog_name="hermes-mobile-app-connector", installed_at="2026-12-07T22:00:00Z")
    assert vpp.verify_home(str(home), snap)["ok"]

    settled_snap = vpp.snapshot_home(str(home))
    assert "profiles/e2e-second/plugins/mobile-connector-dir/plugin.yaml" in settled_snap["entries"]
    (home / "plugins" / ".install-metadata.json").write_text(
        json.dumps({"mnemosyne-wrapper": {"revision": "a" * 40}}),
        encoding="utf-8",
    )
    settled_snap = vpp.snapshot_home(str(home))
    (home / "cache").mkdir(parents=True, exist_ok=True)
    (home / "cache" / "default-plugins.installing-mnemosyne-wrapper").write_text("", encoding="utf-8")
    still_ok = vpp.verify_home(str(home), settled_snap)
    assert still_ok["ok"], still_ok
    assert still_ok["deleted"] == []
    assert still_ok["modified"] == {}

    (home / "plugins" / "mnemosyne-wrapper" / "plugin.py").unlink()
    (home / "plugins" / ".install-metadata.json").write_text("{}", encoding="utf-8")
    bad = vpp.verify_home(str(home), settled_snap)
    assert not bad["ok"]
    assert "plugins/mnemosyne-wrapper/plugin.py" in bad["deleted"]
    assert "plugins/.install-metadata.json" in bad["modified"]


def test_catalog_sidecar_timestamp_only_refresh_tolerated_but_semantic_tampering_fails(home):
    plugin = home / "profiles" / "work" / "plugins" / "hermes-mobile-app-connector"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: hermes-mobile-app-connector\n", encoding="utf-8")
    _write_catalog_sidecar(plugin, installed_at="2026-12-07T21:23:27Z")

    snap = vpp.snapshot_home(str(home))
    key = "profiles/work/plugins/hermes-mobile-app-connector/.hermes-catalog.json"
    assert key in snap["entries"]

    _write_catalog_sidecar(plugin, installed_at="2026-12-07T21:26:59Z")
    ok_report = vpp.verify_home(str(home), snap)
    assert ok_report["ok"], ok_report
    assert ok_report["modified"] == {}
    assert key in ok_report["tolerated_modified"]

    for mutation in (
        lambda: _write_catalog_sidecar(plugin, sha="f" * 40, installed_at="2026-12-07T21:26:59Z"),
        lambda: _write_catalog_sidecar(plugin, tier="community", installed_at="2026-12-07T21:26:59Z"),
        lambda: _write_catalog_sidecar(plugin, repo="https://evil.example/repo", installed_at="2026-12-07T21:26:59Z"),
        lambda: _write_catalog_sidecar(plugin, extra={"injected": True}, installed_at="2026-12-07T21:26:59Z"),
        lambda: (plugin / ".hermes-catalog.json").write_text("{not-json", encoding="utf-8"),
        lambda: (plugin / ".hermes-catalog.json").write_text(json.dumps({
            "catalog_name": "hermes-mobile-app-connector",
            "repo": "https://github.com/NousResearch/hermes-official-plugins",
            "sha": "4dd02de3c380f04ec8980f18dd3df14fbfb4028c",
            "tier": "official",
        }) + "\n", encoding="utf-8"),
    ):
        mutation()
        bad = vpp.verify_home(str(home), snap)
        assert not bad["ok"]
        assert key in bad["modified"]

    (plugin / ".hermes-catalog.json").unlink()
    deleted = vpp.verify_home(str(home), snap)
    assert not deleted["ok"]
    assert key in deleted["deleted"]


def test_metadata_tolerances_stay_strict_for_nested_non_catalog_and_symlink_files(home, tmp_path):
    nested_sidecar = home / "plugins" / "mnemosyne-wrapper" / "sub" / ".hermes-catalog.json"
    nested_sidecar.parent.mkdir(parents=True)
    _write_catalog_sidecar(nested_sidecar.parent, installed_at="2026-12-07T21:00:00Z")

    non_catalog_sidecar = home / "plugins" / "mnemosyne-wrapper" / ".hermes-catalog.json"
    non_catalog_sidecar.write_text(json.dumps({"custom": 1, "installed_at": "t1"}), encoding="utf-8")

    nested_meta = home / "plugins" / "mnemosyne-wrapper" / ".install-metadata.json"
    nested_meta.write_text(json.dumps({"a": 1}), encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    assert vpp.verify_home(str(home), snap)["tolerated_modified"] == []

    _write_catalog_sidecar(nested_sidecar.parent, installed_at="2026-12-07T22:00:00Z")
    non_catalog_sidecar.write_text(json.dumps({"custom": 1, "installed_at": "t2"}), encoding="utf-8")
    nested_meta.write_text(json.dumps({"a": 1, "b": 2}), encoding="utf-8")

    bad = vpp.verify_home(str(home), snap)
    assert not bad["ok"]
    assert "plugins/mnemosyne-wrapper/sub/.hermes-catalog.json" in bad["modified"]
    assert "plugins/mnemosyne-wrapper/.hermes-catalog.json" in bad["modified"]
    assert "plugins/mnemosyne-wrapper/.install-metadata.json" in bad["modified"]
    assert bad["tolerated_modified"] == []


@pytest.mark.platforms("posix")
def test_symlink_replacement_of_catalog_sidecar_or_install_metadata_fails(home, tmp_path):
    plugin = home / "plugins" / "hermes-mobile-app-connector"
    plugin.mkdir(parents=True)
    _write_catalog_sidecar(plugin, installed_at="2026-12-07T21:23:27Z")
    meta = home / "plugins" / ".install-metadata.json"
    meta.write_text(json.dumps({"user-plugin": {"revision": "a" * 40}}), encoding="utf-8")

    snap = vpp.snapshot_home(str(home))

    ext = tmp_path / "external-json"
    ext.mkdir()
    _write_catalog_sidecar(ext, installed_at="2026-12-07T21:26:59Z")
    (plugin / ".hermes-catalog.json").unlink()
    (plugin / ".hermes-catalog.json").symlink_to(ext / ".hermes-catalog.json")

    (ext / ".install-metadata.json").write_text(
        json.dumps({"user-plugin": {"revision": "a" * 40}, "extra": {"revision": "b" * 40}}),
        encoding="utf-8",
    )
    meta.unlink()
    meta.symlink_to(ext / ".install-metadata.json")

    bad = vpp.verify_home(str(home), snap)
    assert not bad["ok"]
    assert "plugins/hermes-mobile-app-connector/.hermes-catalog.json" in bad["modified"]
    assert "plugins/.install-metadata.json" in bad["modified"]
    assert bad["tolerated_modified"] == []


def test_external_profiles_dir_honors_staging_and_in_flight_rules(home, tmp_path):
    ext_profiles = tmp_path / "alt-profiles"
    p_home = ext_profiles / "e2e-ext"
    (p_home / "plugins" / ".install-abc12345" / "plugin").mkdir(parents=True)
    (p_home / "plugins" / ".install-abc12345" / "plugin" / "x.py").write_text("x\n", encoding="utf-8")
    (p_home / "plugins" / "hermes-mobile-app-connector").mkdir(parents=True)
    (p_home / "plugins" / "hermes-mobile-app-connector" / "plugin.yaml").write_text("name: x\n", encoding="utf-8")
    (p_home / "plugins" / "user-ext").mkdir(parents=True)
    (p_home / "plugins" / "user-ext" / "keep.txt").write_text("keep\n", encoding="utf-8")
    (p_home / "cache").mkdir(parents=True)
    marker = p_home / "cache" / "default-plugins.installing-hermes-mobile-app-connector"
    marker.write_text("", encoding="utf-8")

    snap = vpp.snapshot_home(str(home), str(ext_profiles))
    snap["_profiles_dir"] = str(ext_profiles)
    assert not any(".install-abc12345" in k or "hermes-mobile-app-connector" in k for k in snap["entries"])
    assert any(k.endswith("e2e-ext/plugins/user-ext/keep.txt") for k in snap["entries"])

    shutil.rmtree(p_home / "plugins" / ".install-abc12345")
    shutil.rmtree(p_home / "plugins" / "hermes-mobile-app-connector")
    marker.unlink()
    assert vpp.verify_home(str(home), snap)["ok"]

    (p_home / "plugins" / "user-ext" / "keep.txt").unlink()
    assert not vpp.verify_home(str(home), snap)["ok"]


@pytest.mark.parametrize(
    ("marker_name", "config_yaml", "plugin_name", "manifest_yaml"),
    [
        (
            "default-plugins.installing-langfuse",
            "plugins:\n  disabled:\n    - langfuse\n",
            "langfuse",
            "name: langfuse\n",
        ),
        (
            "default-plugins.placed-langfuse",
            "plugins:\n  enabled: [langfuse]\n",
            "langfuse",
            "name: langfuse\n",
        ),
        (
            "left-core.installing-weixin",
            "plugins:\n  enabled:\n    - weixin\n",
            "weixin",
            "name: weixin\n",
        ),
        (
            "left-core.placed-weixin",
            "plugins:\n  disabled: ['weixin']\n",
            "weixin",
            "name: weixin\n",
        ),
        (
            "default-plugins.installing-weixin",
            "plugins:\n  enabled: [platforms/weixin]\n",
            "weixin",
            "name: weixin\n",
        ),
        (
            "default-plugins.installing-weixin",
            "plugins: {disabled: [\"weixin-custom\"]}\n",
            "weixin",
            "name: weixin-custom\n",
        ),
        (
            "default-plugins.installing-hermes-mobile-app-connector",
            "_default_plugins_installed:\n  - hermes-mobile-app-connector\n",
            "hermes-mobile-app-connector",
            "name: hermes-mobile-app-connector\n",
        ),
        (
            "left-core.placed-weixin",
            "_left_core_installed: [weixin]\n",
            "weixin",
            "name: weixin\n",
        ),
    ],
)
def test_leftover_marker_never_hides_user_selected_or_recorded_plugin(
    home, marker_name, config_yaml, plugin_name, manifest_yaml
):
    profile = home / "profiles" / "user-picked"
    p_dir = profile / "plugins" / plugin_name
    p_dir.mkdir(parents=True)
    (p_dir / "plugin.yaml").write_text(manifest_yaml, encoding="utf-8")
    (p_dir / "keep.txt").write_text("user data\n", encoding="utf-8")
    meta = profile / "plugins" / ".install-metadata.json"
    meta.write_text(
        json.dumps({plugin_name: {"catalog": {"name": plugin_name}, "revision": "a" * 40}}),
        encoding="utf-8",
    )
    (profile / "cache").mkdir(parents=True)
    (profile / "cache" / marker_name).write_text("", encoding="utf-8")
    (profile / "config.yaml").write_text(config_yaml, encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    keep_key = f"profiles/user-picked/plugins/{plugin_name}/keep.txt"
    meta_key = "profiles/user-picked/plugins/.install-metadata.json"
    assert keep_key in snap["entries"]
    assert plugin_name in snap["entries"][meta_key]["install_metadata"]

    shutil.rmtree(p_dir)
    meta.write_text("{}", encoding="utf-8")
    report = vpp.verify_home(str(home), snap)
    assert not report["ok"]
    assert keep_key in report["deleted"]
    assert meta_key in report["modified"]


def test_leftover_marker_fails_closed_when_config_yaml_is_malformed_or_runs_under_stdlib_only(home, tmp_path):
    profile = home / "profiles" / "broken-cfg"
    p_dir = profile / "plugins" / "langfuse"
    p_dir.mkdir(parents=True)
    (p_dir / "keep.txt").write_text("keep\n", encoding="utf-8")
    (profile / "cache").mkdir(parents=True)
    (profile / "cache" / "default-plugins.installing-langfuse").write_text("", encoding="utf-8")
    (profile / "config.yaml").write_text("plugins: [unterminated\n", encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    assert "profiles/broken-cfg/plugins/langfuse/keep.txt" in snap["entries"]

    (profile / "config.yaml").write_text("plugins:\n  disabled:\n    - langfuse\n", encoding="utf-8")
    snap_path = tmp_path / "stdlib-snap.json"
    r = subprocess.run(
        [sys.executable, "-I", "-S", VERIFIER, "snapshot", "--home", str(home), "--out", str(snap_path)],
        cwd=str(tmp_path),
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert r.returncode == 0, r.stderr
    stdlib_snap = json.loads(snap_path.read_text(encoding="utf-8"))
    assert "profiles/broken-cfg/plugins/langfuse/keep.txt" in stdlib_snap["entries"]

    r_ver = subprocess.run(
        [sys.executable, "-I", "-S", VERIFIER, "verify", "--home", str(home), "--snapshot", str(snap_path)],
        cwd=str(tmp_path),
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert r_ver.returncode == 0, r_ver.stderr


@pytest.mark.parametrize(
    "config_yaml",
    [
        "  plugins:\n    disabled:\n      - weixin\n",
        "plugins: {<<: {disabled: [weixin]}}\n",
        "plugins:\n  <<: *defaults\n",
        "<<: *base\nplugins:\n  enabled: []\n",
        "model: [unterminated\n",
        "model: [ok] trailing\n",
        "model: [}\n",
        'model: "unclosed\n',
        "agent:\n  tags: [unterminated\n",
        "plugins:\n  disabled:\n    [weixin]\n",
        "plugins:\n  {disabled: [weixin]}\n",
        "_default_plugins_installed:\n  [weixin]\n",
    ],
)
def test_config_yaml_edge_cases_indented_root_merge_keys_and_malformed_unrelated_keys_protect_plugin(
    home, config_yaml
):
    profile = home / "profiles" / "yaml-edge"
    p_dir = profile / "plugins" / "weixin"
    p_dir.mkdir(parents=True)
    (p_dir / "keep.txt").write_text("user data\n", encoding="utf-8")
    (profile / "cache").mkdir(parents=True)
    (profile / "cache" / "default-plugins.installing-weixin").write_text("", encoding="utf-8")
    (profile / "config.yaml").write_text(config_yaml, encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    assert "profiles/yaml-edge/plugins/weixin/keep.txt" in snap["entries"]


def test_manifest_apostrophe_and_malformed_manifest_protect_plugin_and_metadata(home):
    profile = home / "profiles" / "manifest-edge"
    p_dir = profile / "plugins" / "mobile-dir"
    p_dir.mkdir(parents=True)
    (p_dir / "plugin.yaml").write_text(
        "description: It's a connector\nname: mobile-custom\n",
        encoding="utf-8",
    )
    (p_dir / "keep.txt").write_text("user\n", encoding="utf-8")
    meta = profile / "plugins" / ".install-metadata.json"
    meta.write_text(
        json.dumps({"mobile-dir": {"catalog": {"name": "hermes-mobile-app-connector"}}}),
        encoding="utf-8",
    )
    (profile / "cache").mkdir(parents=True)
    (profile / "cache" / "default-plugins.installing-hermes-mobile-app-connector").write_text("", encoding="utf-8")
    (profile / "config.yaml").write_text("plugins:\n  disabled:\n    - mobile-custom\n", encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    assert "profiles/manifest-edge/plugins/mobile-dir/keep.txt" in snap["entries"]
    assert "mobile-dir" in snap["entries"]["profiles/manifest-edge/plugins/.install-metadata.json"]["install_metadata"]

    (profile / "config.yaml").write_text("model: test\n", encoding="utf-8")
    (p_dir / "plugin.yaml").write_text("name: [unterminated\n", encoding="utf-8")
    snap_bad_yaml = vpp.snapshot_home(str(home))
    assert "profiles/manifest-edge/plugins/mobile-dir/keep.txt" in snap_bad_yaml["entries"]
    assert (
        "mobile-dir"
        in snap_bad_yaml["entries"]["profiles/manifest-edge/plugins/.install-metadata.json"]["install_metadata"]
    )

    (p_dir / "plugin.yaml").unlink()
    (p_dir / "plugin.json").write_text("{broken", encoding="utf-8")
    snap_bad_json = vpp.snapshot_home(str(home))
    assert "profiles/manifest-edge/plugins/mobile-dir/keep.txt" in snap_bad_json["entries"]


def test_unrelated_indentless_sequence_in_config_yaml_still_allows_in_flight_exclusion(home):
    profile = home / "profiles" / "indentless-seq"
    connector = profile / "plugins" / "hermes-mobile-app-connector"
    connector.mkdir(parents=True)
    (connector / "plugin.yaml").write_text("name: hermes-mobile-app-connector\n", encoding="utf-8")
    (profile / "cache").mkdir(parents=True)
    (profile / "cache" / "default-plugins.installing-hermes-mobile-app-connector").write_text("", encoding="utf-8")
    (profile / "config.yaml").write_text(
        "toolsets:\n- terminal\n- file\nmodel: anthropic/claude\n",
        encoding="utf-8",
    )

    snap = vpp.snapshot_home(str(home))
    assert not any("hermes-mobile-app-connector" in k for k in snap["entries"])


def test_install_metadata_additive_update_tolerated_but_loss_or_tampering_fails(home):
    meta = home / "plugins" / ".install-metadata.json"
    initial = {
        "user-plugin": {
            "pinned": True,
            "revision": "a" * 40,
            "source": "https://example.com/user-plugin",
        }
    }
    meta.write_text(json.dumps(initial, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    snap = vpp.snapshot_home(str(home))
    assert "plugins/.install-metadata.json" in snap["entries"]

    expanded = {
        **initial,
        "hermes-mobile-app-connector": {
            "pinned": True,
            "revision": "4dd02de3c380f04ec8980f18dd3df14fbfb4028c",
            "source": "https://github.com/NousResearch/hermes-official-plugins#hermes-mobile-app-connector",
        },
    }
    meta.write_text(json.dumps(expanded, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ok_report = vpp.verify_home(str(home), snap)
    assert ok_report["ok"], ok_report
    assert ok_report["modified"] == {}
    assert "plugins/.install-metadata.json" in ok_report["tolerated_modified"]

    tampered = {
        **expanded,
        "user-plugin": {**initial["user-plugin"], "revision": "b" * 40},
    }
    meta.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bad_tamper = vpp.verify_home(str(home), snap)
    assert not bad_tamper["ok"]
    assert "plugins/.install-metadata.json" in bad_tamper["modified"]

    dropped = {"hermes-mobile-app-connector": expanded["hermes-mobile-app-connector"]}
    meta.write_text(json.dumps(dropped, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bad_drop = vpp.verify_home(str(home), snap)
    assert not bad_drop["ok"]
    assert "plugins/.install-metadata.json" in bad_drop["modified"]

    meta.write_text("{corrupt", encoding="utf-8")
    bad_corrupt = vpp.verify_home(str(home), snap)
    assert not bad_corrupt["ok"]
    assert "plugins/.install-metadata.json" in bad_corrupt["modified"]

    meta.unlink()
    bad_delete = vpp.verify_home(str(home), snap)
    assert not bad_delete["ok"]
    assert "plugins/.install-metadata.json" in bad_delete["deleted"]


def test_metadata_comparison_rejects_json_type_coercions_like_bool_to_int(home):
    meta = home / "plugins" / ".install-metadata.json"
    initial = {
        "user-plugin": {
            "pinned": True,
            "disabled": False,
            "revision": "a" * 40,
            "nested": {"flags": [True, False], "count": 1},
        }
    }
    meta.write_text(json.dumps(initial), encoding="utf-8")

    plugin = home / "plugins" / "hermes-mobile-app-connector"
    plugin.mkdir(parents=True)
    _write_catalog_sidecar(
        plugin,
        installed_at="2026-12-07T21:23:27Z",
        extra={"verified": True, "nested": [False, 1]},
    )

    snap = vpp.snapshot_home(str(home))

    for mutated_record in (
        {**initial["user-plugin"], "pinned": 1},
        {**initial["user-plugin"], "disabled": 0},
        {**initial["user-plugin"], "nested": {"flags": [1, False], "count": 1}},
        {**initial["user-plugin"], "nested": {"flags": [True, 0], "count": 1}},
        {**initial["user-plugin"], "nested": {"flags": [True, False], "count": 1.0}},
    ):
        meta.write_text(
            json.dumps({"user-plugin": mutated_record, "added-plugin": {"revision": "b" * 40}}),
            encoding="utf-8",
        )
        bad = vpp.verify_home(str(home), snap)
        assert not bad["ok"], mutated_record
        assert "plugins/.install-metadata.json" in bad["modified"]

    meta.write_text(json.dumps(initial), encoding="utf-8")
    for mutated_extra in (
        {"verified": 1, "nested": [False, 1]},
        {"verified": True, "nested": [0, 1]},
        {"verified": True, "nested": [False, 1.0]},
    ):
        _write_catalog_sidecar(plugin, installed_at="2026-12-07T21:26:59Z", extra=mutated_extra)
        bad = vpp.verify_home(str(home), snap)
        assert not bad["ok"], mutated_extra
        assert "plugins/hermes-mobile-app-connector/.hermes-catalog.json" in bad["modified"]


def test_cli_survives_default_plugin_background_install_and_sidecar_timestamp_refresh(home, tmp_path):
    staging = home / "profiles" / "e2e-second" / "plugins" / ".install-tl0g1tpi" / "plugin" / ".git"
    staging.mkdir(parents=True)
    (staging / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")

    settled = home / "plugins" / "hermes-mobile-app-connector"
    settled.mkdir(parents=True)
    (settled / "plugin.yaml").write_text("name: hermes-mobile-app-connector\n", encoding="utf-8")
    _write_catalog_sidecar(settled, installed_at="2026-12-07T21:23:27Z")

    snapshot = tmp_path / "snap.json"
    report = tmp_path / "report.json"
    r_snap = subprocess.run(
        [sys.executable, VERIFIER, "snapshot", "--home", str(home), "--out", str(snapshot)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert r_snap.returncode == 0, r_snap.stderr

    shutil.rmtree(home / "profiles" / "e2e-second" / "plugins" / ".install-tl0g1tpi")
    landed = home / "profiles" / "e2e-second" / "plugins" / "hermes-mobile-app-connector"
    landed.mkdir(parents=True)
    (landed / "plugin.yaml").write_text("name: hermes-mobile-app-connector\n", encoding="utf-8")
    _write_catalog_sidecar(landed, installed_at="2026-12-07T21:26:59Z")
    _write_catalog_sidecar(settled, installed_at="2026-12-07T21:26:59Z")

    r_ver = subprocess.run(
        [sys.executable, VERIFIER, "verify", "--home", str(home),
         "--snapshot", str(snapshot), "--report", str(report)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert r_ver.returncode == 0, r_ver.stderr
    data = json.loads(report.read_text(encoding="utf-8-sig"))
    assert data["ok"] is True
    assert data["counts"]["deleted"] == 0
    assert data["counts"]["modified"] == 0
    assert data["counts"]["tolerated_modified"] == 1
    assert "tolerated" in r_ver.stdout

def test_bytecode_temp_that_vanishes_mid_walk_is_not_recorded(home, monkeypatch):
    """CPython writes ``<mod>.pyc.<id>`` then renames it over the ``.pyc``; a plugin imported
    while the snapshot walks can remove that temp between listing and hashing (Windows
    install-E2E: WinError 2). The temp is skipped; the real ``.pyc`` and look-alike user files
    are still recorded."""
    cache = home / "profiles" / "e2e-second" / "plugins" / "connector" / "push" / "__pycache__"
    cache.mkdir(parents=True)
    temp = cache / "privacy.cpython-314.pyc.2236826384656"
    temp.write_bytes(b"partial")
    (cache / "privacy.cpython-314.pyc").write_bytes(b"compiled")
    (cache.parent / "notes.pyc.123").write_bytes(b"user file outside __pycache__")

    original = vpp._entry_record

    def vanishing(abs_path, *args, **kwargs):
        if abs_path == str(temp):
            temp.unlink()  # the interpreter's rename lands between listing and hashing
        return original(abs_path, *args, **kwargs)

    monkeypatch.setattr(vpp, "_entry_record", vanishing)
    entries = vpp.snapshot_home(str(home))["entries"]
    keys = set(entries)
    assert "profiles/e2e-second/plugins/connector/push/__pycache__/privacy.cpython-314.pyc" in keys
    assert "profiles/e2e-second/plugins/connector/push/notes.pyc.123" in keys
    assert not any(k.endswith(".pyc.2236826384656") for k in keys)
