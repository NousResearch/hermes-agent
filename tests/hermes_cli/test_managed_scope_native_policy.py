"""Native machine policy (macOS configuration profile, Windows HKLM policy) feeds the managed layer.

Synthetic platform fixtures: the macOS reader gets a temp managed-preferences folder and the Windows
reader a fake ``winreg``; no real profile or registry is touched.
"""
import os
import plistlib
import sys
import types

import pytest


def _fake_winreg(value, kind):
    mod = types.SimpleNamespace(HKEY_LOCAL_MACHINE=object(), KEY_READ=1, KEY_WOW64_64KEY=256,
                                REG_SZ=1, REG_EXPAND_SZ=2, REG_MULTI_SZ=7)

    class _Key:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def open_key(root, path, reserved, access):
        assert path == r"SOFTWARE\Policies\NousResearch\Hermes" and access & 256
        if value is None:
            raise FileNotFoundError(path)
        return _Key()

    mod.OpenKey = open_key
    mod.QueryValueEx = lambda key, name: (value, kind) if name == "Config" else (_ for _ in ()).throw(FileNotFoundError(name))
    return mod


@pytest.fixture
def scope(tmp_path, monkeypatch):
    """User home + a managed dir pinning model.default; returns a helper to install native policy."""
    home, managed, prefs = tmp_path / "home", tmp_path / "managed", tmp_path / "prefs"
    for d in (home, managed, prefs):
        d.mkdir()
    prefs.chmod(0o755)  # /Library/Managed Preferences is root:wheel 0755
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    (home / "config.yaml").write_text("model:\n  default: user/model\nagent:\n  max_turns: 7\n", encoding="utf-8")
    (managed / "config.yaml").write_text("model:\n  default: folder/model\n", encoding="utf-8")
    import hermes_cli.config as cfg
    from hermes_cli import managed_scope

    def install(platform, payload, *, mode=0o644, owner_ok=True, kind=1):
        monkeypatch.setattr(managed_scope, "_native_policy_platform", lambda: platform)
        monkeypatch.setattr(managed_scope, "MACOS_MANAGED_PREFS_DIR", prefs)
        monkeypatch.setattr(managed_scope, "_TRUSTED_POLICY_OWNER_UIDS",
                            frozenset({os.getuid()} if owner_ok else {os.getuid() + 1}))
        if platform == "darwin" and payload is not None:
            plist = prefs / "com.nousresearch.hermes.plist"
            plist.write_bytes(plistlib.dumps(payload, fmt=plistlib.FMT_BINARY))
            plist.chmod(mode)
        if platform == "win32":
            monkeypatch.setitem(sys.modules, "winreg", _fake_winreg(payload, kind))
        cfg._LOAD_CONFIG_CACHE.clear()
        cfg._RAW_CONFIG_CACHE.clear()
        managed_scope.invalidate_managed_cache()
        return cfg, managed_scope

    return install


@pytest.mark.parametrize("platform,payload", [
    ("darwin", {"model": {"default": "policy/model"}, "security": {"redact_secrets": True}}),
    ("win32", "model:\n  default: policy/model\nsecurity:\n  redact_secrets: true\n"),
])
def test_native_policy_locks_key_over_user_and_folder(scope, platform, payload):
    """OS policy pins a key: it wins over the user's config AND the managed folder, the key is
    write-locked, refusals name the OS source, and unpinned user settings survive."""
    cfg, managed_scope = scope(platform, payload)
    from hermes_cli.config_store import managed_key_refusal

    loaded = cfg.load_config()
    assert loaded["model"]["default"] == "policy/model"
    assert loaded["security"]["redact_secrets"] is True
    assert loaded["agent"]["max_turns"] == 7
    assert managed_scope.is_key_managed("security.redact_secrets")
    source = "configuration profile" if platform == "darwin" else r"HKLM\SOFTWARE\Policies"
    assert source in managed_key_refusal("model.default")
    assert any(source in s for s in managed_scope.managed_policy_sources())


@pytest.mark.parametrize("platform,payload,kw", [
    ("darwin", {"model": {"default": "policy/model"}}, {"owner_ok": False}),
    ("darwin", {"model": {"default": "policy/model"}}, {"mode": 0o666}),
    ("darwin", {"model": {"default": b"bytes"}}, {}),
    ("win32", "- not\n- a mapping\n", {}),
    ("win32", "model:\n  default: policy/model\n", {"kind": 4}),
    ("win32", None, {}),
    ("linux", None, {}),
])
def test_untrusted_invalid_or_absent_policy_keeps_existing_behavior(scope, platform, payload, kw):
    """A policy file a non-admin could write, a malformed value, or no policy leaves the existing
    managed folder (and user config) exactly as before; strict reads fail on the bad cases."""
    cfg, managed_scope = scope(platform, payload, **kw)
    assert cfg.load_config()["model"]["default"] == "folder/model"
    assert managed_scope.managed_policy_sources() == [os.environ["HERMES_MANAGED_DIR"]]
    if payload is not None and platform != "linux":
        with pytest.raises(Exception):
            managed_scope.load_managed_config(strict=True)
    else:
        assert managed_scope.load_managed_config(strict=True) == {"model": {"default": "folder/model"}}
