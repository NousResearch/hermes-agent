"""Per-install update-channel records (hermes_cli/update_channel.py).

Channel is config, keyed by the install id (sha16 of the canonical
install-root path — inline helper, to be deduped with
boot_bootstrap._install_key at assembly), never home-global. Mechanism
comes from the stamp; external installs have no channel at all.
"""
import hashlib
import json
from pathlib import Path

import pytest

from hermes_cli.update_channel import (
    CHANNEL_MAIN,
    CHANNEL_CANARY,
    CHANNEL_STABLE,
    default_channel,
    install_id,
    resolve_update_channel,
    set_install_channel,
    stale_channel_records,
)


def _stamp(root: Path, mechanism: str, tag: str | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    stamp = {"schemaVersion": 2, "updateMechanism": mechanism}
    if tag is not None:
        stamp["tag"] = tag
    (root / "install-stamp.json").write_text(json.dumps(stamp))


def _config_for(root: Path, channel: str) -> dict:
    return {
        "update": {
            "installs": {
                install_id(root): {"path": str(root), "channel": channel}
            }
        }
    }


def test_dynamic_channel_parser_and_per_install_round_trip(tmp_path, monkeypatch):
    import argparse
    import hermes_yaml as yaml
    from hermes_cli.subcommands.update import build_update_parser

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    parser = argparse.ArgumentParser()
    build_update_parser(parser.add_subparsers(), cmd_update=lambda args: None)
    root = tmp_path / "source"
    root.mkdir()
    name = "new-preview-493"
    args = parser.parse_args(["update", "--set-channel", name])
    set_install_channel(args.set_channel, root)
    saved = yaml.safe_load((tmp_path / "home/config.yaml").read_text())
    assert resolve_update_channel(saved, root) == name
    assert parser.parse_args(["update", "--channel", name]).channel == name
    assert resolve_update_channel(saved, tmp_path / "other") == "main"
    for invalid in (" New-preview", "PREVIEW", "preview/other", "preview--other", ""):
        with pytest.raises(ValueError):
            set_install_channel(invalid, root)
        with pytest.raises(ValueError):
            resolve_update_channel(_config_for(root, invalid), root)
        with pytest.raises(SystemExit):
            parser.parse_args(["update", "--channel", invalid])


class TestInstallId:
    def test_path_derived_and_stable(self, tmp_path):
        """The id hashes the canonical PATH — same path, same id, no matter
        what the tree contains (survives electron-updater artifact swaps)."""
        root = tmp_path / "install"
        root.mkdir()
        before = install_id(root)
        _stamp(root, "electron-updater")  # contents change...
        assert install_id(root) == before  # ...id does not

    def test_two_installs_two_ids(self, tmp_path):
        a = tmp_path / "a"
        b = tmp_path / "b"
        a.mkdir()
        b.mkdir()
        assert install_id(a) != install_id(b)

    def test_matches_the_state_folder_key_derivation(self, tmp_path):
        """sha256(canonical path)[:16] — the boot_bootstrap._install_key
        contract, recomputed independently so the inline helper cannot
        drift before the assembly-time dedupe."""
        root = tmp_path / "install"
        root.mkdir()
        expected = hashlib.sha256(
            str(root.resolve()).encode("utf-8")
        ).hexdigest()[:16]
        assert install_id(root) == expected


class TestResolve:

    def test_channel_bundle_keeps_baked_subscription_in_its_cli(self, tmp_path):
        (tmp_path / 'install-stamp.json').write_text(json.dumps({
            'payload': 'bundled', 'source': 'channel-build',
            'updateMechanism': 'electron-updater', 'tag': None,
            'channelBuild': {'channel': 'r2-preview'},
        }), encoding='utf-8')
        assert default_channel(tmp_path) == 'r2-preview'
        assert resolve_update_channel(_config_for(tmp_path, 'stable'), tmp_path) == 'r2-preview'

    def test_multi_install_isolation(self, tmp_path):
        """Two installs, one config: each resolves its own record and a
        missing record falls to the mechanism default — never the sibling's."""
        a = tmp_path / "a"
        b = tmp_path / "b"
        _stamp(a, "self")
        _stamp(b, "self")
        config = _config_for(a, "stable")
        assert resolve_update_channel(config, a) == CHANNEL_STABLE
        assert resolve_update_channel(config, b) == CHANNEL_MAIN

    @pytest.mark.parametrize('mechanism,tag,payload,record,expected', [
        ('self', None, None, None, 'main'),
        ('self', 'v1.2.3-canary.20260818', None, None, 'main'),
        (None, None, None, None, 'main'),
        ('self', None, None, 'canary', 'canary'),
        ('self', None, None, 'yolo', 'yolo'),
        ('electron-updater', 'v1.2.3', None, None, 'stable'),
        ('electron-updater', 'canary.20260819T171926Z-v1.2.3', None, 'stable', 'canary'),
        ('app-installer', 'canary.20260819T171926Z-v1.2.3', None, None, 'canary'),
        ('microsoft-store', 'canary.20260819T171926Z-v1.2.3', None, None, 'canary'),
        ('electron-updater', 'v1.2.3-canary.20260818', None, None, 'stable'),
        ('electron-updater', None, None, 'canary', 'stable'),
        ('external', 'v1.2.3', 'bundled', 'main', 'stable'),
        ('external', 'v1.2.3', 'light', 'main', 'stable'),
        ('external', 'canary.20260911T125822Z-v1.2.4', 'bundled', 'main', 'canary'),
        ('external', 'canary.20260911T125822Z-v1.2.4', 'light', 'main', 'canary'),
    ])
    def test_channel_policy(self, tmp_path, mechanism, tag, payload, record, expected):
        if mechanism is not None:
            stamp = {'updateMechanism': mechanism, 'tag': tag}
            if payload:
                stamp['payload'] = payload
            (tmp_path / 'install-stamp.json').write_text(json.dumps(stamp), encoding='utf-8')
        config = _config_for(tmp_path, record) if record else {}
        assert resolve_update_channel(config, tmp_path) == expected
        if record is None or mechanism != 'self':
            assert default_channel(tmp_path) == expected


class TestSetChannel:
    def _home(self, tmp_path, monkeypatch):
        home = tmp_path / ".hermes"
        home.mkdir(exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(home))
        return home

    @pytest.mark.parametrize("channel", ["stable", "canary", "main"])
    def test_set_resolve_round_trip(self, tmp_path, monkeypatch, channel):
        import hermes_yaml as yaml

        home = self._home(tmp_path, monkeypatch)
        root = tmp_path / "install"
        _stamp(root, "self")

        sha16 = set_install_channel(channel, root)
        assert sha16 == install_id(root)

        written = yaml.safe_load((home / "config.yaml").read_text())
        record = written["update"]["installs"][sha16]
        assert record["channel"] == channel
        assert record["path"] == str(root)
        assert resolve_update_channel(written, root) == channel



    @pytest.mark.parametrize("mechanism", ["external", "electron-updater", "app-installer", "microsoft-store"])
    def test_os_owned_mechanism_refuses_channel_writes(self, tmp_path, monkeypatch, mechanism):
        self._home(tmp_path, monkeypatch)
        root = tmp_path / "os-owned-tree"
        _stamp(root, mechanism)
        with pytest.raises(ValueError, match="owned by"):
            set_install_channel("stable", root)

    @pytest.mark.parametrize("channel", ["main", "stable", "canary"])
    def test_commit_build_channel_refusal_keeps_existing_config(self, tmp_path, monkeypatch, channel):
        home = self._home(tmp_path, monkeypatch)
        config = home / "config.yaml"
        config.write_text("# preserve\nupdate: {}\n")
        before = config.read_bytes()
        root = tmp_path / "commit-build"
        root.mkdir()
        (root / "install-stamp.json").write_text(json.dumps({
            "source": "commit-build", "updateMechanism": "external",
        }))
        message = "This build doesn't get updates. Ask the developer who gave it to you for a new build."
        with pytest.raises(ValueError) as error:
            set_install_channel(channel, root)
        assert str(error.value) == message
        assert config.read_bytes() == before

    def test_bad_channel_refuses(self, tmp_path, monkeypatch):
        self._home(tmp_path, monkeypatch)
        root = tmp_path / "install"
        _stamp(root, "self")
        with pytest.raises(ValueError, match="Invalid channel name"):
            set_install_channel("../beta", root)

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
    def test_standalone_stable_desktop_bundle_refuses_with_canary_hint(self, tmp_path, monkeypatch, stamp):
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nmodel:\n  provider: fixture\n"
        cfg.write_bytes(before)
        root = tmp_path / "desktop-stable"
        root.mkdir()
        (root / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")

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
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "desktop-store"
        root.mkdir()
        (root / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")

        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        message = str(exc.value)
        assert message.startswith(f"channels don't apply here; updates are owned by {expected_owner}\n")
        assert "Microsoft Store" in message
        assert "side by side" in message
        assert "https://hermesagent.com/docs/getting-started/updating#canary-nightly-builds" in message
        assert "hermes-assets.nousresearch.com" not in message
        assert cfg.read_bytes() == before

    @pytest.mark.parametrize(
        "mechanism",
        ["electron-updater", "app-installer", "external"],
    )
    def test_packaged_canary_desktop_bundle_refuses_with_stable_hint(self, tmp_path, monkeypatch, mechanism):
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / f"desktop-canary-{mechanism}"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": mechanism,
                    "tag": "canary.20261208T064730Z-v1.0.0",
                    "source": "ci",
                }
            ),
            encoding="utf-8",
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
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "desktop-custom-channel"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps(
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
                }
            ),
            encoding="utf-8",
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
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "desktop-stable-branded-channel"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps(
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
                }
            ),
            encoding="utf-8",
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
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "desktop-custom-no-identity"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "source": "channel-build",
                    "tag": None,
                    "channelBuild": {"channel": "r2-minimal"},
                }
            ),
            encoding="utf-8",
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
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        for name, extra in (
            ("missing-request", {}),
            ("invalid-channel", {"channelBuild": {"channel": "../bad"}}),
        ):
            root = tmp_path / f"desktop-bad-channel-build-{name}"
            root.mkdir()
            (root / "install-stamp.json").write_text(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "payload": "bundled",
                        "distribution": "desktop-app",
                        "updateMechanism": "electron-updater",
                        "source": "channel-build",
                        "tag": None,
                        **extra,
                    }
                ),
                encoding="utf-8",
            )

            with pytest.raises(ValueError) as exc:
                set_install_channel("stable", root)

            assert str(exc.value) == "channels don't apply here; updates are owned by desktop-app"
            assert cfg.read_bytes() == before

    def test_bundled_desktop_commit_build_preserves_commit_build_refusal(self, tmp_path, monkeypatch):
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "desktop-commit-build"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "payload": "bundled",
                    "distribution": "desktop-app",
                    "updateMechanism": "external",
                    "source": "commit-build",
                    "tag": "commit.20261208T064730Z-v1.0.0",
                }
            ),
            encoding="utf-8",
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
                {
                    "schemaVersion": 2,
                    "distribution": "homebrew",
                    "updateMechanism": "external",
                },
                "homebrew",
            ),
            (
                {"schemaVersion": 2, "updateMechanism": "external"},
                "an external steward",
            ),
        ],
        ids=[
            "termux-stable",
            "termux-canary",
            "nix",
            "docker",
            "homebrew",
            "generic-external",
        ],
    )
    def test_unrelated_external_stewards_preserve_plain_refusal_without_desktop_links(
        self, tmp_path, monkeypatch, stamp, expected_owner
    ):
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "external-install"
        root.mkdir()
        (root / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")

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
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "desktop-light"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "payload": "light",
                    "distribution": "desktop-app",
                    "updateMechanism": "electron-updater",
                    "tag": tag,
                    "source": "ci",
                }
            ),
            encoding="utf-8",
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
        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# preserve\nupdate: {}\n"
        cfg.write_bytes(before)
        root = tmp_path / "malformed-stamp"
        root.mkdir()
        (root / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")

        assert default_channel(root) == expected_default
        with pytest.raises(ValueError) as exc:
            set_install_channel("canary", root)

        assert str(exc.value) == expected_refusal
        assert cfg.read_bytes() == before

    def test_malformed_list_update_mechanism_does_not_break_default_channel(self, tmp_path):
        root = tmp_path / "list-mechanism-only"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps({"schemaVersion": 2, "updateMechanism": []}),
            encoding="utf-8",
        )
        assert default_channel(root) == "main"

    def test_bootstrap_desktop_install_keeps_source_channel_switching(self, tmp_path, monkeypatch):
        import hermes_yaml as yaml

        home = self._home(tmp_path, monkeypatch)
        root = tmp_path / "bootstrap-desktop"
        root.mkdir()
        (root / "install-stamp.json").write_text(
            json.dumps(
                {
                    "schemaVersion": 1,
                    "payload": "bootstrap",
                    "distribution": "desktop-app",
                    "updateMechanism": "self",
                    "tag": None,
                    "source": "ci",
                }
            ),
            encoding="utf-8",
        )

        sha16 = set_install_channel("canary", root)
        written = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))
        assert written["update"]["installs"][sha16]["channel"] == "canary"


class TestSetChannelCLI:
    """cmd_update --set-channel: the switch texts (design record)."""

    @pytest.fixture(autouse=True)
    def _fail_fast_updater_sentinel(self, monkeypatch, tmp_path):
        """Isolation harness (C03 revalidation).

        If the informational flags were ever unhandled in preflight,
        ``cmd_update`` would enter the real updater (lock, git, backups,
        process pause) — that must fail HERE, at a ``_cmd_update_impl``
        sentinel, instead of mutating anything. Subprocess and network
        are denied outright, and the install root is pinned to ``tmp_path``
        (a real root, never this checkout) so stamp reads cannot touch the
        worktree either.
        """
        import socket
        import subprocess

        def _sentinel(*_a, **_kw):
            raise AssertionError(
                "fail-fast sentinel: _cmd_update_impl entered — channel "
                "flags were not handled by the update preflight"
            )

        def _denied(what):
            def _deny(*_a, **_kw):
                raise AssertionError(
                    f"fail-fast guard: {what} attempted from a channel-flag test"
                )

            return _deny

        monkeypatch.setattr(
            "hermes_cli.update_cmd._cmd_update_impl", _sentinel
        )
        for name in ("Popen", "run", "call", "check_call", "check_output"):
            monkeypatch.setattr(subprocess, name, _denied(f"subprocess.{name}"))
        monkeypatch.setattr(
            socket, "create_connection", _denied("socket.create_connection")
        )
        monkeypatch.setattr(socket.socket, "connect", _denied("socket.connect"))
        # Real root, real filesystem — but a temp one, never the checkout.
        monkeypatch.setenv("HERMES_INSTALL_ROOT", str(tmp_path))

    def _home(self, tmp_path, monkeypatch):
        home = tmp_path / ".hermes"
        home.mkdir(exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(home))
        return home

    def test_malformed_update_section_refused_not_normalized(self, tmp_path, monkeypatch):
        """A scalar/malformed ``update`` (or ``update.installs``) is refused —
        the dotted writer would silently turn it into a mapping and destroy
        the user's value. The file is left byte-identical."""
        for bad in ("update: not-a-mapping\n", "update:\n  installs: 7\n"):
            home = self._home(tmp_path, monkeypatch)
            cfg = home / "config.yaml"
            cfg.write_text("# user header\n" + bad)
            root = tmp_path / "install"
            _stamp(root, "self")
            with pytest.raises(ValueError, match="not a mapping"):
                set_install_channel("stable", root)
            assert cfg.read_text() == "# user header\n" + bad
            # cleanup between loop iterations
            import shutil

            shutil.rmtree(home)

    def test_metadata_commands_precede_managed_refusal_and_write_once(
        self, tmp_path, monkeypatch, capsys
    ):
        import hermes_yaml as yaml
        import utils
        from hermes_cli import config, main

        home = self._home(tmp_path, monkeypatch)
        monkeypatch.setenv("HERMES_MANAGED", "nix")
        assert config.is_managed()
        root, other = tmp_path, tmp_path / "sibling"
        _stamp(root, "self")
        initial = {"model": {"provider": "fixture"}, **_config_for(other, "stable")}
        cfg = home / "config.yaml"
        cfg.write_text("# retain user comment\n" + yaml.safe_dump(initial), encoding="utf-8")
        before = cfg.read_bytes()

        with pytest.raises(SystemExit) as exc:
            main.cmd_update(self._args(install_id=True))
        assert exc.value.code == 0
        assert capsys.readouterr().out.strip() == install_id(root)
        assert cfg.read_bytes() == before

        writes = []
        original = utils.atomic_roundtrip_yaml_update

        def write(path, key, value):
            writes.append((path, key))
            return original(path, key, value)

        monkeypatch.setattr(utils, "atomic_roundtrip_yaml_update", write)
        with pytest.raises(SystemExit) as exc:
            main.cmd_update(self._args(set_channel="canary"))
        assert exc.value.code == 0
        assert writes == [(cfg, f"update.installs.{install_id(root)}")]
        expected = initial
        expected["update"]["installs"][install_id(root)] = {"path": str(root), "channel": "canary"}
        assert yaml.safe_load(cfg.read_text(encoding="utf-8")) == expected
        assert cfg.read_text(encoding="utf-8").startswith("# retain user comment\n")
        output = capsys.readouterr().out
        assert f"Update channel for {install_id(root)}: canary" in output
        assert "forward-incompatible" in output
        assert not (home / "logs" / "update_receipts").exists()

    def test_metadata_refusals_leave_config_unchanged(self, tmp_path, monkeypatch, capsys):
        from hermes_cli import main

        home = self._home(tmp_path, monkeypatch)
        monkeypatch.setenv("HERMES_MANAGED", "nix")
        cfg = home / "config.yaml"
        before = b"# retain user comment\nmodel:\n  provider: fixture\n"
        cfg.write_bytes(before)
        for mechanism, channel, message in (
            ("self", "../bogus", "Invalid channel name"),
            ("external", "stable", "owned by"),
            ("app-installer", "canary", "owned by"),
        ):
            _stamp(tmp_path, mechanism)
            with pytest.raises(SystemExit) as exc:
                main.cmd_update(self._args(set_channel=channel))
            assert exc.value.code == 2
            assert message in capsys.readouterr().out
            assert cfg.read_bytes() == before
        assert not (home / "logs" / "update_receipts").exists()

    def _args(self, **kw):
        from types import SimpleNamespace

        base = dict(check=False, gateway=False, branch=None, channel=None,
                    set_channel=None, install_id=False, plan=False)
        base.update(kw)
        return SimpleNamespace(**base)

    @pytest.fixture(autouse=True)
    def _no_real_updater(self, monkeypatch, tmp_path):
        """Metadata commands must not enter the code-update pipeline."""
        from hermes_cli import main, update_cmd

        monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
        def unexpected_update(*args, **kwargs):
            pytest.fail("metadata command entered the real updater")
        monkeypatch.setattr(update_cmd, "_cmd_update_impl", unexpected_update)

    def test_stable_switch_warns_about_state_without_requiring_a_newer_release(self, tmp_path, monkeypatch, capsys):
        from hermes_cli.main import cmd_update

        self._home(tmp_path, monkeypatch)
        _stamp(tmp_path, "self", "canary.20260818T000000Z-v0.28.0")
        with pytest.raises(SystemExit) as exc:
            cmd_update(self._args(set_channel="stable"))
        assert exc.value.code == 0
        out = capsys.readouterr().out
        assert "Back up your data" in out
        assert "older stable release" in out
        assert "Wait" not in out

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

        home = self._home(tmp_path, monkeypatch)
        cfg = home / "config.yaml"
        before = b"# retain user comment\nmodel:\n  provider: fixture\n"
        cfg.write_bytes(before)
        (tmp_path / "install-stamp.json").write_text(json.dumps(stamp), encoding="utf-8")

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



@pytest.mark.parametrize('kind,expected', [('missing', 'missing'), ('replaced', 'replaced'),
                                             ('unclaimed', 'unclaimed'), ('healthy', None)])
def test_doctor_channel_records_are_read_only(tmp_path, monkeypatch, kind, expected):
    from copy import deepcopy
    home, root = tmp_path / '.hermes', tmp_path / 'install'
    monkeypatch.setenv('HERMES_HOME', str(home))
    if kind != 'missing':
        root.mkdir()
    key = '0' * 16 if kind == 'replaced' else install_id(root)
    config = {'update': {'installs': {key: {'path': str(root), 'channel': 'main'}}}}
    if kind == 'healthy':
        state = home / 'installs' / key
        state.mkdir(parents=True)
        (state / 'facts.json').write_text(json.dumps({'root': str(root)}), encoding='utf-8')
    before = deepcopy(config)
    assert [(key, reason) for key, _, reason in stale_channel_records(config)] == (
        [(key, expected)] if expected else [])
    assert config == before


def test_facts_json_is_the_live_install_marker(tmp_path, monkeypatch):
    """Pin the live-install marker switchover, both directions.

    Source installs write ``installs/<sha16>/facts.json``
    (``pm.environments.runtime_facts_path``); nothing writes an
    ``install.json`` there. A record claimed by a legacy ``install.json``
    alone must still be reported unclaimed; ``facts.json`` must clear it.
    """
    home, root = tmp_path / '.hermes', tmp_path / 'install'
    monkeypatch.setenv('HERMES_HOME', str(home))
    root.mkdir()
    key = install_id(root)
    config = {'update': {'installs': {key: {'path': str(root), 'channel': 'main'}}}}

    state = home / 'installs' / key
    state.mkdir(parents=True)
    (state / 'install.json').write_text(json.dumps({'root': str(root)}), encoding='utf-8')
    assert stale_channel_records(config) == [(key, config['update']['installs'][key], 'unclaimed')]

    (state / 'facts.json').write_text(json.dumps({'root': str(root)}), encoding='utf-8')
    assert stale_channel_records(config) == []


@pytest.mark.parametrize('version,expected', [
    ('1.0.0', '1.0.0'),
    ('0.23.6+canary.20261208T031250Z', '0.23.6_canary.20261208T031250Z'),
    ('0.23.6+commit.20261208T031250Z', '0.23.6_commit.20261208T031250Z'),
])
def test_artifact_version_sanitizes_semver_plus_for_filenames(version, expected):
    from hermes_cli.update_channel import artifact_version

    assert artifact_version(version) == expected
