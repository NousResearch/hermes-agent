import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import plan
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

TARGETS = RELEASES[RELEASES.index("0.21.6") :]


def execute(root, target="0.21.6", holds=(), admin=None):
    # The unit under test is every implemented variant, published or not (see test_publication).
    from hermes_upgrade.passes.left_core import BINDING
    from hermes_upgrade.passes.left_core import CANDIDATES as VARIANTS

    machine = replace(
        Machine.current(),
        umask=0o027,
        managed_file=lambda k: admin if k == ".env" else None,
        hermes_env=lambda _: None,
        host_file=lambda _: None,
    )
    selected = {t: {"left-core": plan.PLANS[t]["left-core"]} for t in TARGETS}
    registry = Registry(selected, plan.PASSES, {"left-core": replace(BINDING, machine=machine)}, VARIANTS)
    migration = api.Migration(
        RELEASES[RELEASES.index(target) - 1], target, registry.steps(target), holds=holds
    )
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    run(installation, [migration], reporter=reporter, evidence=detect(installation))
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


@pytest.mark.parametrize("target", TARGETS)
def test_scope_and_adoption(tmp_path, target):
    home = tmp_path / "home"
    (home / "plugins/homeassistant").mkdir(parents=True)
    (home / ".env").write_text("HASS_TOKEN=x\n")
    path = home / "config.yaml"
    path.write_text("# retained\nuser: 3\n")
    assert execute(home, target) == [False]
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert before[0].startswith(b"# retained\n")
    assert yaml.safe_load(before[0]) == {
        "user": 3,
        "_left_core_installed": ["homeassistant"],
        "_left_core_scoped": ["homeassistant"],
        "known_plugin_toolsets": {"acp": ["homeassistant"], "webhook": ["homeassistant"]},
    }
    assert execute(home, target) == [True]
    assert before == (path.read_bytes(), path.stat().st_mtime_ns)
    assert (home / ".env").read_bytes() == b"HASS_TOKEN=x\n"


@pytest.mark.parametrize(
    "target,config,provider,expected",
    [
        ("0.22.6", "{}", "github", True),
        ("0.22.6", "{}", "notgithub", False),
        ("0.23.6", "{}", "gemini", False),
        ("1.0.0", "{}", "gemini", True),
        ("1.0.1", "custom_providers: [{name: gemini, base_url: local}]", "gemini", False),
        ("1.0.2", "model: {base_url: 'https://generativelanguage.googleapis.com/openai'}", "", False),
        ("1.0.2", "model: {base_url: 'https://aiplatform.googleapis.com'}", "", True),
    ],
)
def test_routes(tmp_path, target, config, provider, expected):
    root = tmp_path / "home"
    plugin = "github-copilot" if "github" in provider else "google"
    (root / "plugins" / plugin).mkdir(parents=True)
    (root / "cron").mkdir()
    jobs = root / "cron/jobs.json"
    jobs.write_text('{"jobs":[{"provider":"' + provider + '"}]}')
    before = jobs.read_bytes()
    file = root / "config.yaml"
    file.write_text(config + "\n")
    assert execute(root, target) == [not expected]
    assert yaml.safe_load(file.read_bytes()).get("_left_core_installed") == ([plugin] if expected else None)
    assert jobs.read_bytes() == before
    assert execute(root, target) == [True]


@pytest.mark.parametrize("lineage", ["0.20.0", "0.21.5", "fresh-0.21.1"])
@pytest.mark.parametrize("release", TARGETS)
def test_later(tmp_path, lineage, release):
    from tempfile import TemporaryDirectory

    import harness

    with TemporaryDirectory(dir=tmp_path) as dest:
        root = harness.stage(lineage, release, Path(dest))
        paths = list(root.rglob("config.yaml"))
        before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
        assert execute(root) == [True] * len(discover(root).homes)
        assert before == [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]


def test_held(tmp_path):
    root = tmp_path / "home"
    profile = root / "profiles/test"
    profile.mkdir(parents=True)
    for home in (root, profile):
        (home / "config.yaml").write_text("{}\n")
        (home / ".env").write_text("HASS_TOKEN=x\n")
    execute(root, holds=(api.Hold("test", lambda h: None if h.is_root else "held"),))
    assert (profile / "config.yaml").read_bytes() == b"{}\n"
    assert "_left_core_scoped" in (root / "config.yaml").read_text()


def test_recovery(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / ".env").write_text("HASS_TOKEN=x\n")
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from test_left_core import execute,Path,sys; execute(Path(sys.argv[1]))",
            str(root),
        ],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={**os.environ, "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    path = root / "config.yaml"
    assert (
        path.read_bytes()
        == b"known_plugin_toolsets:\n  acp:\n    - homeassistant\n  webhook:\n    - homeassistant\n"
        b"_left_core_scoped:\n  - homeassistant\n"
    )
    assert path.stat().st_mode & 0o777 == 0o640
    assert execute(root) == [True]


@pytest.mark.parametrize(
    "config",
    ["bad: [", "[]", "plugins: {}\nplugins: {}", "gateway: {homeassistant: {enabled: '${MISSING}'}}"],
)
def test_unknown(tmp_path, config):
    root = tmp_path / "home"
    root.mkdir()
    file = root / "config.yaml"
    file.write_text(config)
    (root / ".env").write_text("HASS_TOKEN=${MISSING}\n")
    assert execute(root) == [True]
    assert file.read_text() == config


def test_first_stamp(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / ".env").write_text("CAMOFOX_URL=x\n")
    assert execute(root, "0.22.6") == [False]
    config = yaml.safe_load((root / "config.yaml").read_bytes())
    assert config["_config_version"] == 52
    assert config["_left_core_used"] == config["_left_core_scoped"] == ["camofox"]
    assert execute(root, "0.22.6") == [True]


def test_notices():
    from hermes_upgrade.passes.left_core import NOTICES

    home = Mock(spec=api.HomeView)
    data = {
        "workspace/meetings/.active.json": b'{"meeting_id":"m"}',
        "weixin/accounts/a.json": b'{"token":"x"}',
    }
    home.is_file.side_effect = data.__contains__
    home.read_bytes.side_effect = data.__getitem__
    home.glob.side_effect = lambda pattern: [k for k in data if Path(k).match(pattern)]
    for key in ("credentials-adapter-grants", "home-layout-meet-pointer"):
        assert NOTICES[key].applies(home)
    data.clear()
    assert not any(n.applies(home) for n in NOTICES.values() if n.applies)


def test_first_stamp_settings_and_order(tmp_path):
    root = tmp_path / "home"
    (root / "plugins/camofox").mkdir(parents=True)
    (root / ".env").write_text("CAMOFOX_URL=x\nAGENT_BROWSER_HEADED=1\nAGENT_BROWSER_ENGINE=chrome\n")
    assert execute(root, "0.22.6") == [False]
    result = yaml.safe_load((root / "config.yaml").read_bytes())
    assert list(result) == [
        "_left_core_installed",
        "known_plugin_toolsets",
        "agent",
        "_left_core_scoped",
        "_config_version",
        "_left_core_used",
        "browser",
    ]
    assert result["browser"] == {"headed": True, "engine": "chrome"}


def test_managed_precedence(tmp_path):
    root = tmp_path / "home"
    (root / "plugins/singularity").mkdir(parents=True)
    (root / ".env").write_text("TERMINAL_ENV=local\n")
    assert execute(root, "0.22.5", admin=b"TERMINAL_ENV=singularity\nHASS_TOKEN=x\n") == [False]
    assert yaml.safe_load((root / "config.yaml").read_bytes()) == {"_left_core_installed": ["singularity"]}


def test_level_veto():
    from hermes_upgrade.passes.registry import steps

    ctx = Mock(spec=api.StepContext)
    ctx.held = frozenset()
    ctx.home = Mock(spec=api.HomeView)
    ctx.home.id = "root"
    ctx.evidence.later_than.return_value = True
    step = next(s for s in steps("0.21.6") if s.id == "left-core")
    assert not step.needed(ctx)
    ctx.evidence.later_than.assert_called_with("root", "config.yaml", "0.21.6")
    ctx.home.read_bytes.assert_not_called()


def test_old_notices():
    from hermes_upgrade.passes.left_core import NOTICES

    ctx = Mock(spec=api.StepContext)
    ctx.target = "0.21.4"
    home = ctx.home = Mock(spec=api.HomeView)
    files = {
        "config.yaml": b"memory: {provider: hindsight}",
        "hindsight/config.json": b'{"mode":"local"}',
        "honcho.json": b'{"hosts":{"a":{"pinPeerName":false}}}',
    }
    home.is_file.side_effect = files.__contains__
    home.exists.side_effect = files.__contains__
    home.read_bytes.side_effect = files.__getitem__
    assert NOTICES["other-stores-honcho-pin"].applies(home)
    assert list(NOTICES["other-stores-hindsight-mode"].entries(ctx)) == ["hindsight/config.json"]
    files["honcho.json"] = b'{"pinPeerName":false,"pinUserPeer":false}'
    files["hindsight/config.json"] = b'{"mode":"local_embedded"}'
    assert not NOTICES["other-stores-honcho-pin"].applies(home)
    assert not list(NOTICES["other-stores-hindsight-mode"].entries(ctx))


def test_numeric_enabled(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("gateway: {homeassistant: {enabled: 2}}\n")
    assert execute(root) == [False]


def test_unresolved_creation(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / ".env").write_text("HASS_TOKEN=x\nCAMOFOX_URL=${MISSING}\n")
    assert execute(root, "0.22.6") == [True]
    assert not (root / "config.yaml").exists()


def test_publication():
    from hermes_upgrade.passes.registry import coverage

    complete = [t for t in TARGETS if "left-core" in coverage()[t].implemented_passes]
    assert complete == list(RELEASES[RELEASES.index("0.21.6") : RELEASES.index("0.22.5") + 1])
