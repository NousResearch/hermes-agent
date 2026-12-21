"""Behavior-contract tests for packaged Desktop channel refusal hints.

Verifies `set_install_channel` and `hermes update --set-channel` output,
exit code 2, refusal prefix preservation, and zero `config.yaml` mutation
across bundled Desktop Stable, Microsoft Store Stable, Canary, custom
channel-build (preview, stable-branded, missing-identity, malformed),
commit-build, Light, Termux/Nix/Docker/Homebrew/generic external stewards,
malformed unhashable stamps, and bootstrap Desktop installs.
"""

from __future__ import annotations

import json
import socket
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.update_channel import default_channel, set_install_channel


def _hermes_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / ".hermes"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def _write_stamp(root: Path, stamp: dict) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")
    return root


class TestPackagedChannelRefusalHints:
    @pytest.mark.parametrize(
        "stamp",
        [
            {
                "schemaVersion": 1,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": "electron-updater",
                "tag": "v1.0.0",
                "source": "ci",
            },
            {
                "schemaVersion": 1,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": "app-installer",
                "tag": "v1.0.0",
                "source": "ci",
            },
            {
                "schemaVersion": 2,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": "external",
                "tag": "v1.0.0",
                "source": "ci",
            },
        ],
        ids=["electron-updater-stable", "app-installer-stable", "external-bundled-desktop-stable"],
    )
    def test_standalone_stable_desktop_bundle_refuses_with_canary_hint(
        self, tmp_path, monkeypatch, stamp
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nmodel:\n  provider: fixture\n"
        cfg.write_bytes(before)
        root = _write_stamp(tmp_path / "desktop-stable", stamp)

        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        message = str(exc.value)
        assert message.startswith("channels don't apply here; updates are owned by desktop-app\n")
        assert "Hermes Agent Canary" in message
        assert "hermes-canary" in message
        assert "nightly preview builds" in message
        assert "https://hermes-assets.nousresearch.com/releases/canary/index.html" in message
        assert "hermesagent.com/docs/getting-started/updating#canary-nightly-builds" not in message
        assert cfg.read_bytes() == before

    @pytest.mark.parametrize(
        "stamp,expected_owner",
        [
            (
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "microsoft-store",
                    "tag": "v1.0.0",
                    "source": "ci",
                },
                "desktop-app",
            ),
            (
                {"schemaVersion": 2, "updateMechanism": "microsoft-store"},
                "an external steward",
            ),
        ],
        ids=["store-full-stamp", "store-minimal-stamp"],
    )
    def test_microsoft_store_stable_refuses_with_docs_hint_not_r2_installer(
        self, tmp_path, monkeypatch, stamp, expected_owner
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(tmp_path / "desktop-store", stamp)

        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        message = str(exc.value)
        assert message.startswith(f"channels don't apply here; updates are owned by {expected_owner}\n")
        assert "Microsoft Store" in message
        assert "side by side" in message
        assert "https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds" in message
        assert "hermes-assets.nousresearch.com" not in message
        assert cfg.read_bytes() == before

    @pytest.mark.parametrize("mechanism", ["electron-updater", "app-installer", "external"])
    def test_packaged_canary_desktop_bundle_refuses_with_stable_hint(
        self, tmp_path, monkeypatch, mechanism
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(
            tmp_path / f"desktop-canary-{mechanism}",
            {
                "schemaVersion": 1,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": mechanism,
                "tag": "canary.20261208T064730Z-v1.0.0",
                "source": "ci",
            },
        )

        with pytest.raises(ValueError) as exc:
            set_install_channel("stable", root)

        message = str(exc.value)
        assert message.startswith("channels don't apply here; updates are owned by desktop-app\n")
        assert "Canary" in message
        assert "nightly preview builds" in message
        assert "Hermes Agent Canary" in message
        assert "hermes-canary" in message
        assert "macOS/Windows" in message
        assert "Linux" in message
        assert "https://hermesagent.com/" in message
        assert "hermes-assets.nousresearch.com" not in message
        assert cfg.read_bytes() == before

    def test_packaged_custom_channel_bundle_refuses_with_stable_hint(self, tmp_path, monkeypatch):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(
            tmp_path / "desktop-custom-channel",
            {
                "schemaVersion": 1,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": "electron-updater",
                "source": "channel-build",
                "tag": None,
                "channelBuild": {
                    "channel": "r2-preview",
                    "identity": {
                        "token": "0123456789abcdef",
                        "displayName": "Hermes r2-preview",
                        "appId": "ai.hermes.channel.h0123456789abcdef",
                        "appNamePascal": "HermesChannel0123456789abcdef",
                        "artifactNamePascal": "HermesChannel0123456789abcdef",
                        "cliName": "hermes-r2-preview",
                        "windowsExecutableName": "HermesChannel0123456789abcdef",
                        "msixAppIdWithOrg": "NousResearch.HermesChannel0123456789abcdef",
                    },
                },
            },
        )

        with pytest.raises(ValueError) as exc:
            set_install_channel("stable", root)

        message = str(exc.value)
        assert message.startswith("channels don't apply here; updates are owned by desktop-app\n")
        assert "r2-preview" in message
        assert "side by side" in message
        assert "https://hermesagent.com/" in message
        assert "hermes-assets.nousresearch.com" not in message
        assert cfg.read_bytes() == before

    def test_packaged_stable_branded_custom_channel_does_not_promise_side_by_side_stable(
        self, tmp_path, monkeypatch
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(
            tmp_path / "desktop-stable-branded-channel",
            {
                "schemaVersion": 1,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": "electron-updater",
                "source": "channel-build",
                "tag": None,
                "channelBuild": {
                    "channel": "r2-stable-rehearsal",
                    "identity": {
                        "token": "fedcba9876543210",
                        "displayName": "Hermes Agent",
                        "appId": "com.nousresearch.hermes-bundled",
                        "appNamePascal": "HermesBundled",
                        "artifactNamePascal": "HermesBundled",
                        "cliName": "hermes",
                        "windowsExecutableName": "Hermes Agent",
                        "msixAppIdWithOrg": "NousResearch.HermesBundled",
                    },
                },
            },
        )

        with pytest.raises(ValueError) as exc:
            set_install_channel("stable", root)

        message = str(exc.value)
        assert message.startswith("channels don't apply here; updates are owned by desktop-app\n")
        assert "r2-stable-rehearsal" in message
        assert "shares the Stable" in message
        assert "side-by-side" not in message
        assert "side by side" not in message
        assert "https://hermesagent.com/" in message
        assert "hermes-assets.nousresearch.com" not in message
        assert cfg.read_bytes() == before

    def test_packaged_custom_channel_without_identity_avoids_side_by_side_claim(
        self, tmp_path, monkeypatch
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(
            tmp_path / "desktop-custom-no-identity",
            {
                "schemaVersion": 1,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": "electron-updater",
                "source": "channel-build",
                "tag": None,
                "channelBuild": {"channel": "r2-minimal"},
            },
        )

        with pytest.raises(ValueError) as exc:
            set_install_channel("stable", root)

        message = str(exc.value)
        assert message.startswith("channels don't apply here; updates are owned by desktop-app\n")
        assert "r2-minimal" in message
        assert "side-by-side" not in message
        assert "side by side" not in message
        assert "https://hermesagent.com/" in message
        assert cfg.read_bytes() == before

    def test_malformed_channel_build_bundle_falls_back_to_plain_refusal(self, tmp_path, monkeypatch):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        for name, extra in (
            ("missing-request", {}),
            ("invalid-channel", {"channelBuild": {"channel": "../bad"}}),
        ):
            root = _write_stamp(
                tmp_path / f"desktop-bad-channel-build-{name}",
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "source": "channel-build",
                    "tag": None,
                    **extra,
                },
            )

            with pytest.raises(ValueError) as exc:
                set_install_channel("stable", root)

            assert str(exc.value) == "channels don't apply here; updates are owned by desktop-app"
            assert cfg.read_bytes() == before

    def test_bundled_desktop_commit_build_preserves_commit_build_refusal(self, tmp_path, monkeypatch):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(
            tmp_path / "desktop-commit-build",
            {
                "schemaVersion": 1,
                "payload": "bundled",
                "distribution": "desktop-app",
                "updateMechanism": "external",
                "source": "commit-build",
                "tag": "commit.20261208T064730Z-v1.0.0",
            },
        )

        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        assert str(exc.value) == (
            "This build doesn't get updates. Ask the developer who gave it to you for a new build."
        )
        assert cfg.read_bytes() == before

    @pytest.mark.parametrize(
        "stamp,expected_owner",
        [
            (
                {
                    "schemaVersion": 2,
                    "payload": "runtime",
                    "distribution": "apt-termux",
                    "updateMechanism": "external",
                    "tag": "v1.0.0",
                    "source": "bundle",
                },
                "apt-termux",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "runtime",
                    "distribution": "apt-termux",
                    "updateMechanism": "external",
                    "tag": "canary.20261208T064730Z-v1.0.0",
                    "source": "bundle",
                },
                "apt-termux",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bootstrap",
                    "distribution": "nix",
                    "updateMechanism": "external",
                    "tag": None,
                    "source": "nix",
                },
                "nix",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bootstrap",
                    "distribution": "docker",
                    "updateMechanism": "external",
                    "tag": None,
                    "source": "ci",
                },
                "docker",
            ),
            (
                {"schemaVersion": 2, "distribution": "homebrew", "updateMechanism": "external"},
                "homebrew",
            ),
            (
                {"schemaVersion": 2, "updateMechanism": "external"},
                "an external steward",
            ),
        ],
        ids=["termux-stable", "termux-canary", "nix", "docker", "homebrew", "generic-external"],
    )
    def test_unrelated_external_stewards_preserve_plain_refusal_without_desktop_links(
        self, tmp_path, monkeypatch, stamp, expected_owner
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(tmp_path / "external-install", stamp)

        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        assert str(exc.value) == f"channels don't apply here; updates are owned by {expected_owner}"
        assert cfg.read_bytes() == before

    @pytest.mark.parametrize(
        "tag",
        ["v1.0.0", "canary.20261208T064730Z-v1.0.0"],
        ids=["light-stable", "light-canary"],
    )
    def test_light_desktop_payload_keeps_plain_refusal_without_bundled_app_names(
        self, tmp_path, monkeypatch, tag
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(
            tmp_path / "desktop-light",
            {
                "schemaVersion": 1,
                "payload": "light",
                "distribution": "desktop-app",
                "updateMechanism": "electron-updater",
                "tag": tag,
                "source": "ci",
            },
        )

        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        assert str(exc.value) == "channels don't apply here; updates are owned by desktop-app"
        assert cfg.read_bytes() == before

    @pytest.mark.parametrize(
        "stamp,expected_default,expected_refusal",
        [
            (
                {"schemaVersion": 2, "payload": [], "updateMechanism": "external"},
                "main",
                "channels don't apply here; updates are owned by an external steward",
            ),
            (
                {"schemaVersion": 2, "payload": "bundled", "updateMechanism": []},
                "stable",
                "channels don't apply here; updates are owned by an external steward",
            ),
            (
                {"schemaVersion": 2, "payload": [], "updateMechanism": "electron-updater"},
                "stable",
                "channels don't apply here; updates are owned by an external steward",
            ),
            (
                {"schemaVersion": 2, "payload": {}, "updateMechanism": "external"},
                "main",
                "channels don't apply here; updates are owned by an external steward",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bundled",
                    "distribution": ["apt-termux"],
                    "updateMechanism": "external",
                },
                "stable",
                "channels don't apply here; updates are owned by ['apt-termux']",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "tag": ["canary.20261208T064730Z-v1.0.0"],
                },
                "stable",
                "channels don't apply here; updates are owned by desktop-app",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "source": ["channel-build"],
                    "tag": "v1.0.0",
                },
                "stable",
                "channels don't apply here; updates are owned by desktop-app",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "source": "channel-build",
                    "tag": [],
                    "channelBuild": {"channel": "r2-preview"},
                },
                "r2-preview",
                "channels don't apply here; updates are owned by desktop-app",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "tag": "canary.bad",
                },
                "stable",
                "channels don't apply here; updates are owned by desktop-app",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "tag": "",
                },
                "stable",
                "channels don't apply here; updates are owned by desktop-app",
            ),
        ],
        ids=[
            "list-payload-external",
            "list-mechanism-bundled",
            "list-payload-electron-updater",
            "dict-payload-external",
            "list-distribution-bundled",
            "list-tag-bundled",
            "list-source-bundled",
            "list-tag-channel-build",
            "unrecognized-tag-bundled",
            "empty-tag-bundled",
        ],
    )
    def test_malformed_unhashable_stamp_fields_never_raise_type_error(
        self, tmp_path, monkeypatch, stamp, expected_default, expected_refusal
    ):
        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = _write_stamp(tmp_path / "malformed-stamp", stamp)

        assert default_channel(root) == expected_default
        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        assert str(exc.value) == expected_refusal
        assert cfg.read_bytes() == before

    def test_malformed_list_update_mechanism_does_not_break_default_channel(self, tmp_path):
        root = _write_stamp(
            tmp_path / "list-mechanism-only",
            {"schemaVersion": 2, "updateMechanism": []},
        )
        assert default_channel(root) == "main"

    def test_bootstrap_desktop_install_keeps_source_channel_switching(self, tmp_path, monkeypatch):
        import hermes_yaml as yaml

        home = _hermes_home(tmp_path, monkeypatch)
        root = _write_stamp(
            tmp_path / "bootstrap-desktop",
            {
                "schemaVersion": 1,
                "payload": "bootstrap",
                "distribution": "desktop-app",
                "updateMechanism": "self",
                "tag": None,
                "source": "ci",
            },
        )

        sha16 = set_install_channel("canary", root)
        written = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))
        assert written["update"]["installs"][sha16]["channel"] == "canary"


class TestPackagedChannelRefusalCLI:
    """CLI preflight refusal path for `hermes update --set-channel` on packaged installs."""

    @pytest.fixture(autouse=True)
    def _isolate_cli_preflight(self, monkeypatch, tmp_path):
        from hermes_cli import main, update_cmd

        def _denied(what: str):
            def _deny(*_args, **_kwargs):
                raise AssertionError(f"fail-fast guard: {what} attempted from a channel-flag test")

            return _deny

        monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(update_cmd, "_cmd_update_impl", _denied("_cmd_update_impl"))
        for name in ("Popen", "run", "call", "check_call", "check_output"):
            monkeypatch.setattr(subprocess, name, _denied(f"subprocess.{name}"))
        monkeypatch.setattr(socket, "create_connection", _denied("socket.create_connection"))
        monkeypatch.setattr(socket.socket, "connect", _denied("socket.connect"))
        monkeypatch.setenv("HERMES_INSTALL_ROOT", str(tmp_path))

    @staticmethod
    def _args(**kw) -> SimpleNamespace:
        base = dict(
            check=False,
            gateway=False,
            branch=None,
            channel=None,
            set_channel=None,
            install_id=False,
            plan=False,
        )
        base.update(kw)
        return SimpleNamespace(**base)

    @pytest.mark.parametrize(
        "stamp,requested,expected_url,forbidden_url",
        [
            (
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "tag": "v1.0.0",
                },
                "canary",
                "https://hermes-assets.nousresearch.com/releases/canary/index.html",
                "hermesagent.com/docs/getting-started/updating#canary-nightly-builds",
            ),
            (
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "microsoft-store",
                    "tag": "v1.0.0",
                },
                "canary",
                "https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds",
                "hermes-assets.nousresearch.com",
            ),
            (
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "app-installer",
                    "tag": "canary.20261208T064730Z-v1.0.0",
                },
                "stable",
                "https://hermesagent.com/",
                "hermes-assets.nousresearch.com",
            ),
            (
                {
                    "schemaVersion": 2,
                    "payload": "runtime",
                    "distribution": "apt-termux",
                    "updateMechanism": "external",
                    "tag": "v1.0.0",
                },
                "canary",
                None,
                "https://",
            ),
        ],
        ids=["desktop-stable-cli", "microsoft-store-cli", "desktop-canary-cli", "termux-external-cli"],
    )
    def test_packaged_set_channel_cli_exits_2_with_hint_and_preserves_config(
        self, tmp_path, monkeypatch, capsys, stamp, requested, expected_url, forbidden_url
    ):
        from hermes_cli.main import cmd_update

        home = _hermes_home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# retain user comment\nmodel:\n  provider: fixture\n"
        cfg.write_bytes(before)
        _write_stamp(tmp_path, stamp)

        with pytest.raises(SystemExit) as exc:
            cmd_update(self._args(set_channel=requested))

        assert exc.value.code == 2
        out = capsys.readouterr().out
        owner = stamp["distribution"]
        assert out.startswith(f"channels don't apply here; updates are owned by {owner}")
        if expected_url is not None:
            assert expected_url in out
        if forbidden_url is not None:
            assert forbidden_url not in out
        assert cfg.read_bytes() == before
        assert not (home / "logs" / "update_receipts").exists()
