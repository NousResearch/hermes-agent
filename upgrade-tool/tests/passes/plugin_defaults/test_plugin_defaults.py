"""Tagged offline update tail; DRIVER excludes live plugin work at every target."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import plan, plugin_defaults
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

NAME = "plugin-defaults"
TARGETS = RELEASES[RELEASES.index("0.23.2") :]


def execute(root: Path, target="1.0.2", *, hold=False, later=False, **facts):
    machine = replace(
        Machine.current(),
        platform=POSIX,
        host_file=lambda _: None,
        hermes_env=lambda _: None,
        managed_file=lambda _: None,
        umask=0o022,
    )
    binding = replace(plugin_defaults.BINDING, machine=replace(machine, **facts))
    only = Registry(
        {t: {NAME: plan.PLANS[t][NAME]} for t in TARGETS},
        plan.PASSES,
        {NAME: binding},
        plugin_defaults.VARIANTS,
    )
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, only.steps(target))
    if hold:
        migration = replace(
            migration, holds=(api.Hold("test", lambda h: "held" if h.profile == "bad" else None),)
        )
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    evidence = detect(installation)
    if later:
        evidence = Mock(wraps=evidence, later_than=Mock(return_value=True))
    result = run(installation, [migration], reporter=reporter, evidence=evidence)
    assert [entry.kind for entry in result.owed] == (["held"] if hold else [])
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


@pytest.mark.parametrize("target", TARGETS)
def test_checkout_inventory(tmp_path, target):
    root = tmp_path / "home"
    for name in ("google", "qqbot", "weixin", "hermes-mobile-app-connector", "other"):
        (root / "plugins" / name).mkdir(parents=True)
    path = root / "config.yaml"
    assert execute(root, target, umask=0o077) == [target.startswith("0.")]
    if target.startswith("0."):
        assert not path.exists()
    else:
        assert path.read_bytes() == (
            b"_default_plugins_installed:\n  - google\n  - hermes-mobile-app-connector\n"
            b"  - qqbot\n  - weixin\n_config_version: 57\n"
        )
        if harness.compare_modes():
            assert path.stat().st_mode & 0o777 == 0o600
    assert not (root / "cache").exists()
    assert execute(root, target) == [True]


@pytest.mark.parametrize(
    "body",
    [
        b"null",
        b"[]",
        b"",
        b"bad: [",
        b"x: a\nx: b\n",
        b"security: {allow_lazy_installs: false}",
        b"security: {allow_lazy_installs: 1}",
        b"security: {allow_lazy_installs: 'true'}",
        b"security: ${MISSING}",
        b"security:\n  allow_lazy_installs: ${MISSING}\n",
    ],
)
def test_unknown_or_denied(tmp_path, body):
    (tmp_path / "plugins/google").mkdir(parents=True)
    path = tmp_path / "config.yaml"
    path.write_bytes(body)
    assert execute(tmp_path) == [True]
    assert path.read_bytes() == body


@pytest.mark.parametrize(
    "switch,value",
    [
        ("HERMES_DISABLE_LAZY_INSTALLS", " Yes "),
        ("HERMES_CONFIG_BACKEND", "other"),
        ("HERMES_IGNORE_USER_CONFIG", "1"),
    ],
)
def test_process_policy(tmp_path, switch, value):
    (tmp_path / "plugins/google").mkdir(parents=True)
    assert execute(tmp_path, hermes_env={switch: value}.get) == [True]
    assert not (tmp_path / "config.yaml").exists()


def test_managed_and_dotenv(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    path = tmp_path / "config.yaml"
    path.write_bytes(b"x: 1\n")
    admin = {"config.yaml": b"security: {allow_lazy_installs: false}\n"}
    assert execute(tmp_path, managed_file=admin.get) == [True]
    (tmp_path / ".env").write_bytes(b"HERMES_DISABLE_LAZY_INSTALLS=yes\n")
    assert execute(tmp_path) == [True]
    (tmp_path / ".env").unlink()
    admin["config.yaml"] = b"plugins: {disabled: [weixin-platform]}\n"
    assert execute(tmp_path, managed_file=admin.get) == [False]
    assert path.read_bytes() == b"x: 1\n_default_plugins_installed:\n  - google\n  - weixin\n"
    assert execute(tmp_path, managed_file=admin.get) == [True]


def test_first_stamp(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    (tmp_path / ".env").write_bytes(b"CAMOFOX_URL=x\nAGENT_BROWSER_HEADED=1\n")
    assert execute(tmp_path) == [False]
    assert (tmp_path / "config.yaml").read_bytes() == (
        b"_default_plugins_installed:\n  - google\n_config_version: 57\n"
        b"_left_core_used:\n  - camofox\nbrowser:\n  headed: true\n"
    )


def test_held_profile_and_level(tmp_path):
    for home in (tmp_path, tmp_path / "profiles/bad", tmp_path / "profiles/ok"):
        (home / "plugins/google").mkdir(parents=True)
        (home / "config.yaml").write_bytes(b"# original\nx: 1\n")
    assert execute(tmp_path, later=True) == [True] * 3
    assert execute(tmp_path, hold=True).count(False) == 2
    assert (tmp_path / "profiles/bad/config.yaml").read_bytes() == b"# original\nx: 1\n"
    assert (tmp_path / "profiles/ok/config.yaml").read_bytes() == (tmp_path / "config.yaml").read_bytes()
    assert execute(tmp_path, hold=True).count(False) == 0


@pytest.mark.parametrize("managed", [False, True])
def test_update_cache_discard_and_modes(tmp_path, managed):
    cache = tmp_path / "cache/plugin-catalog.json"
    cache.parent.mkdir()
    cache.write_text(
        '{"entries":[{"name":"other","tier":"official","default":true,'
        '"repo":"https://example.invalid/x","sha":"' + "a" * 40 + '"}]}'
    )
    before = cache.read_bytes()
    for name in ("google", "other"):
        (tmp_path / "plugins" / name).mkdir(parents=True)
    if managed:
        (tmp_path / ".managed").touch()
    path = tmp_path / "config.yaml"
    path.write_bytes(
        b"# keep\nmodel: x\n_left_core_installed: [qqbot]\n_default_plugins_installed: [z, z, 3]\n"
    )
    path.chmod(0o644)
    assert execute(tmp_path) == [False]
    assert path.read_bytes() == (
        b"# keep\nmodel: x\n_left_core_installed: [qqbot]\n"
        b"_default_plugins_installed:\n  - '3'\n  - google\n  - z\n"
    )
    if harness.compare_modes():
        assert path.stat().st_mode & 0o777 == (0o644 if managed else 0o640)
    assert cache.read_bytes() == before
    assert execute(tmp_path) == [True]


def test_windows(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    assert execute(tmp_path, platform=WINDOWS, family="win32") == [False]
    assert (
        tmp_path / "config.yaml"
    ).read_bytes() == b"_default_plugins_installed:\r\n  - google\r\n_config_version: 57\r\n"


@pytest.mark.parametrize("lineage", ["0.20.0", "0.23.0", "fresh-0.21.1"])
@pytest.mark.parametrize("release", TARGETS)
def test_levels(tmp_path, lineage, release):
    with TemporaryDirectory(dir=tmp_path) as dest:
        root = harness.stage(lineage, release, Path(dest))
        paths = [root / "config.yaml", *root.glob("profiles/*/config.yaml")]

        def snapshot():
            return [(p.read_bytes(), p.stat().st_mtime_ns) if p.exists() else None for p in paths]

        before = snapshot()
        for target in TARGETS[: TARGETS.index(release) + 1]:
            assert execute(root, target) == [True] * len(discover(root).homes)
            assert snapshot() == before


def test_recovery(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_plugin_defaults import execute,Path,sys; execute(Path(sys.argv[1]))",
            str(tmp_path),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    result = recover(discover(tmp_path), reporter=Mock(spec=api.Reporter))
    assert result and result.outcome == "completed"
    assert (
        tmp_path / "config.yaml"
    ).read_bytes() == b"_default_plugins_installed:\n  - google\n_config_version: 57\n"
    assert execute(tmp_path) == [True]


@pytest.mark.parametrize("target,selected", [("1.0.0", True), ("1.0.1", False), ("1.0.2", False)])
def test_nested_collision(tmp_path, target, selected):
    plugins = tmp_path / "plugins"
    (plugins / "repo/tree").mkdir(parents=True)
    (plugins / "repo/tree/plugin.yaml").write_text("name: alias\n")
    (plugins / "flat").mkdir()
    (plugins / "flat/plugin.json").write_text('{"name":"alias"}')
    (plugins / ".install-metadata.json").write_text('{"repo/tree":{"catalog":{"name":"google"}}}')
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/default-plugins.installing-google").touch()
    path = tmp_path / "config.yaml"
    original = b"plugins:\n  disabled: [alias]\n"
    path.write_bytes(original)
    assert execute(tmp_path, target) == [not selected]
    assert path.read_bytes() == original + (b"_default_plugins_installed:\n  - google\n" if selected else b"")
    assert (tmp_path / "cache/default-plugins.installing-google").exists()
    assert execute(tmp_path, target) == [True]


def test_sidecar_and_manifest(tmp_path):
    plugins = tmp_path / "plugins"
    (plugins / "copy").mkdir(parents=True)
    (plugins / "copy/plugin.yml").write_text("name: custom\n")
    (plugins / "other").mkdir()
    rows = b'{"copy":{"catalog_name":"google"},"other":{"catalog":{},"catalog_name":"weixin"}}'
    (plugins / ".install-metadata.json").write_bytes(rows)
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache/left-core-default-google.failed").touch()
    path = tmp_path / "config.yaml"
    path.write_bytes(b"plugins: {enabled: [google]}\n")
    assert execute(tmp_path) == [True]
    path.write_bytes(b"plugins: {enabled: [custom]}\n")
    assert execute(tmp_path) == [False]
    assert path.read_bytes() == b"plugins: {enabled: [custom]}\n_default_plugins_installed:\n  - google\n"
    assert (plugins / ".install-metadata.json").read_bytes() == rows
    assert execute(tmp_path) == [True]


@pytest.mark.parametrize(
    "unsafe",
    [
        b"AGENT_BROWSER_PROFILE=relative\n",
        b"AGENT_BROWSER_ARGS=x # comment\n",
        b"AGENT_BROWSER_ENGINE=${MISSING}\n",
        b"AGENT_BROWSER_EXECUTABLE_PATH=/bin/x\n",
    ],
)
def test_unresolved_stamp(tmp_path, unsafe):
    (tmp_path / "plugins/google").mkdir(parents=True)
    (tmp_path / ".env").write_bytes(unsafe)
    assert execute(tmp_path) == [True]
    assert not (tmp_path / "config.yaml").exists()


def test_first_stamp_safe_layers(tmp_path):
    (tmp_path / "plugins/qqbot").mkdir(parents=True)
    (tmp_path / ".env").write_bytes(
        b"CAMOFOX_URL=x\nBROWSER_CDP_URL=x\nCHOICE=chrome\nAGENT_BROWSER_ENGINE=${CHOICE}\n"
        b"AGENT_BROWSER_ARGS=one,two\nAGENT_BROWSER_PROFILE=/profile\n"
    )
    path = tmp_path / "config.yaml"
    admin = {".env": b"AGENT_BROWSER_ENGINE=chrome\n"}
    assert execute(tmp_path, managed_file=admin.get) == [True]
    assert not path.exists()
    assert execute(tmp_path, family="linux") == [False]
    assert path.read_bytes() == (
        b"_default_plugins_installed:\n  - qqbot\n_config_version: 57\nbrowser:\n  user_data_dir: /profile\n"
        b"  chromium_args:\n    - one\n    - two\n  engine: chrome\n"
    )


def test_invalid_managed_policy(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    assert execute(tmp_path, managed_file={"config.yaml": b"security: ["}.get) == [True]
    assert not (tmp_path / "config.yaml").exists()


def test_unknown_directory_not_a_choice(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    (tmp_path / "plugins/.install-metadata.json").write_bytes(b'{"../x":{"catalog_name":"google"}}')
    assert execute(tmp_path) == [True]
    assert not (tmp_path / "config.yaml").exists()
