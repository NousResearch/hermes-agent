import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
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
    (home / ".env").write_bytes(b"HASS_TOKEN=x\n")
    path = home / "config.yaml"
    path.write_bytes(b"# retained\nuser: 3\n")
    assert execute(home, target) == [False]
    before = path.read_bytes(), path.stat().st_mtime_ns
    # The writer's newline is the platform's (SK09): compare the text, not the line ends.
    assert before[0].replace(b"\r\n", b"\n").startswith(b"# retained\n")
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
        # r4 #8: a legacy entry without a valid URL is not in the compatible view and shadows nothing.
        ("1.0.1", "custom_providers: [{name: gemini, base_url: local}]", "gemini", True),
        # A noncanonical alias that names the user's own endpoint is not Copilot use.
        ("0.22.6", "custom_providers: [{name: GitHub, base_url: 'https://proxy.test'}]", "github", False),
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
        (home / "config.yaml").write_bytes(b"{}\n")
        (home / ".env").write_bytes(b"HASS_TOKEN=x\n")
    execute(root, holds=(api.Hold("test", lambda h: None if h.is_root else "held"),))
    assert (profile / "config.yaml").read_bytes() == b"{}\n"
    assert "_left_core_scoped" in (root / "config.yaml").read_text()


def test_recovery(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / ".env").write_bytes(b"HASS_TOKEN=x\n")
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
        env={
            **os.environ,
            "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
            "HERMES_UPGRADE_CRASH_IN_OP": "0",
        },
    )
    assert child.returncode == 70, child.stderr
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    path = root / "config.yaml"
    expected = (
        b"known_plugin_toolsets:\n  acp:\n    - homeassistant\n  webhook:\n    - homeassistant\n"
        b"_left_core_scoped:\n  - homeassistant\n"
    )
    # Native output (SK09): the writer ends lines with CRLF on Windows; POSIX modes only where they exist.
    assert path.read_bytes() == (expected.replace(b"\n", b"\r\n") if os.name == "nt" else expected)
    if harness.compare_modes():
        assert path.stat().st_mode & 0o777 == 0o640
    assert execute(root) == [True]


@pytest.mark.parametrize(
    "config",
    ["bad: [", "[]", "plugins: {}\nplugins: {}", "gateway: {homeassistant: {enabled: '${MISSING}'}}"],
)
def test_unknown(tmp_path, config):
    # Invalid YAML, a non-mapping top level, or a gateway setting whose expansion is unknown.
    root = tmp_path / "home"
    root.mkdir()
    file = root / "config.yaml"
    file.write_bytes(config.encode())
    assert execute(root) == [True]
    assert file.read_bytes() == config.encode()


@pytest.mark.parametrize("target", ["0.21.6", "0.22.5", "0.23.6"])
def test_raw_dotenv_literal_is_use(tmp_path, target):
    # SK04: the use check calls the profile-local, non-interpolating tokenizer (v0.21.6
    # hermes_cli/left_core_migration.py:79-97, agent/secret_scope.py:324-348; v0.22.5 :95-114; from
    # 0.23.6 the dotenv grammar uninterpolated): `${MISSING}` is a nonempty string, so it scopes.
    root = tmp_path / "home"
    (root / "plugins/homeassistant").mkdir(parents=True)
    (root / ".env").write_bytes(b"HASS_TOKEN=${MISSING}\n")
    assert execute(root, target) == [False]
    config = yaml.safe_load((root / "config.yaml").read_bytes())
    assert config["_left_core_scoped"] == config["_left_core_installed"] == ["homeassistant"]
    assert execute(root, target) == [True]


@pytest.mark.parametrize(
    "dotenv,used",
    [(b"export HASS_TOKEN = 'x' # c\n", True), (b"HASS_TOKEN=' '\n", False), (b"HASS_TOKEN= # c\n", True)],
)
def test_profile_tokenizer_shapes(tmp_path, dotenv, used):
    # Through 0.23.5 the tagged tokenizer strips the value before cutting a comment, so `= # c` keeps
    # the text "# c" (v0.21.6 agent/secret_scope.py:257-276): a nonempty value, unlike python-dotenv.
    root = tmp_path / "home"
    root.mkdir()
    (root / ".env").write_bytes(dotenv)
    assert execute(root) == [not used]


@pytest.mark.parametrize("body", [b"", b"# retained\n", b"null\n"])
def test_empty_document_is_an_empty_config(tmp_path, body):
    # SK04: v0.21.6 hermes_cli/config.py:1944-1955 reads `fast_safe_load(f) or {}` and the writer
    # accepts None (:1980-1997): comment-only, empty and null files scope and adopt like `{}`.
    root = tmp_path / "home"
    (root / "plugins/homeassistant").mkdir(parents=True)
    (root / "gateway.json").write_bytes(b'{"platforms":{"homeassistant":{"enabled":true}}}')
    (root / "config.yaml").write_bytes(body)
    assert execute(root) == [False]
    assert yaml.safe_load((root / "config.yaml").read_bytes()) == {
        "_left_core_installed": ["homeassistant"],
        "_left_core_scoped": ["homeassistant"],
        "known_plugin_toolsets": {"acp": ["homeassistant"], "webhook": ["homeassistant"]},
    }
    assert execute(root) == [True]


@pytest.mark.parametrize(
    "terminal,dotenv,installed",
    [
        ("{backend: ' ', env_type: singularity}", b"", False),
        ("{backend: ' ', env_type: singularity}", b"TERMINAL_ENV=singularity\n", True),
        ("{backend: '', env_type: singularity}", b"", True),
        ("{backend: null, env_type: singularity}", b"", True),
        ("{backend: ' Singularity '}", b"", True),
    ],
)
def test_terminal_selection_before_trimming(tmp_path, terminal, dotenv, installed):
    # SK04: v0.22.5 hermes_cli/left_core_migration.py:174-178 selects `backend or env_type` before
    # stripping: a blank but truthy backend falls through to TERMINAL_ENV, never to env_type.
    root = tmp_path / "home"
    (root / "plugins/singularity").mkdir(parents=True)
    (root / "config.yaml").write_bytes(f"terminal: {terminal}\n".encode())
    (root / ".env").write_bytes(dotenv)
    assert execute(root, "0.22.5") == [not installed]
    marker = yaml.safe_load((root / "config.yaml").read_bytes()).get("_left_core_installed")
    assert marker == (["singularity"] if installed else None)


def write_failure(fails):
    from unittest.mock import patch

    from hermes_upgrade.engine.home import View

    original = View.write_bytes

    def write(self, rel, data):
        if fails(self, rel):
            raise PermissionError("synthetic configuration write failure")
        return original(self, rel, data)

    return patch.object(View, "write_bytes", write)


@pytest.mark.parametrize("target", ["0.21.6", "0.22.5"])
@pytest.mark.parametrize(
    "dotenv",
    [b"TERMINAL_\x00ENV=singularity\n", b"TERMINAL_ENV=singularity\x00\n",
     "TERMINAL_ENV=singularity\n".encode("utf-16")],
    ids=["nul-in-name", "nul-in-value", "utf-16"],
)
def test_unrepaired_dotenv_is_not_a_positive_selection(tmp_path, target, dotenv):
    # SK01 (published span): before 0.22.6 the resolver keeps a NUL in the name or value it is part of
    # and reads UTF-16 as latin-1 (v0.22.5 hermes_cli/env_loader.py:328-342,375-395); only the unknown
    # launch home's sanitizer repairs it. The repaired reading would select Singularity: reported, no marker.
    root = tmp_path / "home"
    (root / "plugins/singularity").mkdir(parents=True)
    (root / ".env").write_bytes(dotenv)
    owed = run_owed(root, target)
    assert [(home, kind) for home, kind, _ in owed] == [("root", "damaged")]
    assert "NUL bytes or a UTF-16 encoding" in owed[0][2]
    assert not (root / "config.yaml").exists()
    assert (root / ".env").read_bytes() == dotenv


def test_nul_outside_bindings_changes_nothing(tmp_path):
    root = tmp_path / "home"
    (root / "plugins/singularity").mkdir(parents=True)
    (root / ".env").write_bytes(b"# note \x00\nTERMINAL_ENV=singularity\n")
    assert run_owed(root, "0.22.5") == []
    assert yaml.safe_load((root / "config.yaml").read_bytes()) == {"_left_core_installed": ["singularity"]}


def run_owed(root, target="0.21.6"):
    from hermes_upgrade.passes.left_core import BINDING
    from hermes_upgrade.passes.left_core import CANDIDATES as VARIANTS

    machine = replace(Machine.current(), umask=0o027, managed_file=lambda k: None,
                      hermes_env=lambda _: None, host_file=lambda _: None)
    selected = {t: {"left-core": plan.PLANS[t]["left-core"]} for t in TARGETS}
    registry = Registry(selected, plan.PASSES, {"left-core": replace(BINDING, machine=machine)}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, registry.steps(target))
    installation = discover(root)
    result = run(installation, [migration], reporter=Mock(spec=api.Reporter), evidence=detect(installation))
    return [(o.home, o.kind, o.message) for o in result.owed]


def test_write_failure_is_scoped_to_its_home(tmp_path):
    # SK03: a failed config write is caught per feature and the next home continues (v0.21.6
    # hermes_cli/left_core_migration.py:264-278): no rollback of the healthy profile's conversion.
    root = tmp_path / "home"
    profile = root / "profiles/p"
    for home in (root, profile):
        (home / "plugins/homeassistant").mkdir(parents=True)
        (home / "config.yaml").write_bytes(b"toolsets: [homeassistant]\n")
    with write_failure(lambda view, rel: view.id == "root" and rel == "config.yaml"):
        owed = run_owed(root)
    assert owed == [("root", "damaged", "left-core: config.yaml: cannot be written (PermissionError); "
                     "left unconverted.")]
    assert (root / "config.yaml").read_bytes() == b"toolsets: [homeassistant]\n"
    assert yaml.safe_load((profile / "config.yaml").read_bytes())["_left_core_installed"] == [
        "homeassistant"
    ]


MERGED = RELEASES[RELEASES.index("0.21.6") : RELEASES.index("0.23.6")]
SCALAR = b"platforms:\n  discord: {extra: broken}\n  homeassistant: {enabled: true}\n"


@pytest.mark.parametrize("target", MERGED)
@pytest.mark.parametrize(
    "config,legacy,where",
    [
        (SCALAR, None, "platforms.discord.extra"),
        (b"gateway:\n  platforms: {slack: {extra: [1]}}\nplatforms: {homeassistant: {enabled: true}}\n",
         None, "gateway.platforms.slack.extra"),
        (b"gateway:\n  telegram: {extra: null}\n  homeassistant: {enabled: true}\n", None,
         "gateway.telegram.extra"),
        (b"platforms:\n  telegram: {token: t}\n  homeassistant: {enabled: true}\n",
         b'{"platforms": {"telegram": {"extra": "x"}}}', "gateway.json platforms.telegram.extra"),
        (b"gateway:\n  some_plugin: {extra: 1}\n  homeassistant: {enabled: true}\n", None,
         "a platform block's extra"),
    ],
    ids=["platforms", "nested", "gateway-key", "gateway-json", "runtime-name"],
)
def test_rejected_platform_merge_skips_the_home(tmp_path, target, config, legacy, where):
    # HASS divergence: before 0.23.6 the release merges every platform block, and a non-mapping
    # `extra` makes `{**existing.get("extra", {}), **block.get("extra", {})}` raise (v0.22.5
    # gateway/config_loader.py:139-172). Home Assistant is asked first and nothing is written before
    # it; the update logs and skips the home (hermes_cli/left_core_migration.py:445-448,536-543).
    # The home is reported, no Home Assistant marker is written, and the healthy profile converts.
    root = tmp_path / "home"
    profile = root / "profiles/p"
    for home in (root, profile):
        (home / "plugins/homeassistant").mkdir(parents=True)
    (root / "config.yaml").write_bytes(config)
    if legacy is not None:
        (root / "gateway.json").write_bytes(legacy)
    (profile / "config.yaml").write_bytes(b"platforms: {homeassistant: {enabled: true}}\n")
    owed = run_owed(root, target)
    assert [(home, kind) for home, kind, _ in owed] == [("root", "damaged")]
    assert where in owed[0][2] and "update skips it" in owed[0][2]
    assert ("may fail" in owed[0][2]) == (where == "a platform block's extra")
    assert (root / "config.yaml").read_bytes() == config
    assert yaml.safe_load((profile / "config.yaml").read_bytes())["_left_core_installed"] == ["homeassistant"]


@pytest.mark.parametrize("target", ["0.21.6", "0.22.5", "0.23.5"])
@pytest.mark.parametrize(
    "dotenv,config",
    [
        (b"HASS_TOKEN=x\n", SCALAR),  # the token is read before the merge: in use, no merge
        (b"", b"_left_core_installed: [homeassistant]\n" + SCALAR),  # an installed row is never asked
        (b"", b"platforms:\n  discord: {extra: {}}\n  homeassistant: {enabled: true}\n"),
        (b"", b"gateway:\n  7: {extra: 1}\n  ' ': {extra: 1}\n  homeassistant: {enabled: true}\n"),
    ],
    ids=["token-first", "installed", "mapping-extra", "never-a-platform"],
)
def test_platform_merge_that_does_not_raise_converts(tmp_path, target, dotenv, config):
    root = tmp_path / "home"
    (root / "plugins/homeassistant").mkdir(parents=True)
    (root / ".env").write_bytes(dotenv)
    (root / "config.yaml").write_bytes(config)
    owed = run_owed(root, target)
    # From 0.23.1 the later Yuanbao row still asks the whole merge (it is not marked installed here):
    # the home's sweep stops there, after Home Assistant's own write (test_later_row_reaches_the_merge).
    later = target == "0.23.5" and b"broken" in config
    assert [(home, kind) for home, kind, _ in owed] == ([("root", "damaged")] if later else [])
    assert all(message.startswith("left-core: yuanbao: platforms.discord.extra") for _, _, message in owed)
    assert yaml.safe_load((root / "config.yaml").read_bytes())["_left_core_installed"] == ["homeassistant"]


LATER = ("0.23.1", "0.23.5")
SETTLED = b"_left_core_installed: [homeassistant]\n"
YUANBAO = b"platforms:\n  discord: {extra: EXTRA}\n  yuanbao: {enabled: true}\n"


@pytest.mark.parametrize("target", LATER)
@pytest.mark.parametrize("extra", [b"{}", b"broken"], ids=["mapping", "scalar"])
def test_later_row_reaches_the_merge(tmp_path, target, extra):
    # SK01/HASS (review witness third_round_edges 4-7): a settled Home Assistant row is skipped
    # unasked, but Yuanbao's use calls the whole gateway merge (v0.23.1 hermes_cli/left_core_migration.py:
    # 151-169,1092-1102; v0.23.5 :159-177,1206-1222; v0.23.5 gateway/config_loader.py:158-179). A scalar
    # `extra` raises there and escapes to the per-home catch (v0.23.1 :1213-1219, v0.23.5 :1394-1400):
    # reported, config.yaml unchanged; the `{}` control converts Yuanbao.
    root = tmp_path / "home"
    (root / "plugins/yuanbao").mkdir(parents=True)
    config = SETTLED + YUANBAO.replace(b"EXTRA", extra)
    (root / "config.yaml").write_bytes(config)
    owed = run_owed(root, target)
    if extra == b"{}":
        assert owed == []
        after = yaml.safe_load((root / "config.yaml").read_bytes())
        assert after["_left_core_installed"] == ["homeassistant", "yuanbao"]
        assert after["_left_core_scoped"] == ["yuanbao"]
    else:
        assert owed == [("root", "damaged", (
            "left-core: yuanbao: platforms.discord.extra is not a mapping, so the release's gateway platform "
            "merge fails while this row's use is asked; the release stops this home's sweep at this row, so "
            "it and the later rows are left unconverted."))]
        assert (root / "config.yaml").read_bytes() == config


@pytest.mark.parametrize("target", LATER)
def test_later_row_stop_keeps_the_earlier_rows(tmp_path, target):
    # The rows written before Yuanbao stay (`_record_migration` writes per row): Home Assistant, in use
    # by its token (read before its own merge), and Camofox are converted; Yuanbao is reported.
    root = tmp_path / "home"
    for name in ("homeassistant", "camofox", "yuanbao"):
        (root / "plugins" / name).mkdir(parents=True)
    (root / ".env").write_bytes(b"HASS_TOKEN=x\n")
    config = b"browser: {cloud_provider: camofox}\n" + YUANBAO.replace(b"EXTRA", b"[1]")
    (root / "config.yaml").write_bytes(config)
    owed = run_owed(root, target)
    assert [(home, message.split(":")[1].strip()) for home, _, message in owed] == [("root", "yuanbao")]
    after = yaml.safe_load((root / "config.yaml").read_bytes())
    assert after["_left_core_installed"] == ["camofox", "homeassistant"]
    assert after["_left_core_scoped"] == ["camofox", "homeassistant"]
    assert after["platforms"]["discord"]["extra"] == [1]


@pytest.mark.parametrize("target", ["0.23.0", *LATER, "0.23.6"])
@pytest.mark.parametrize(
    "config,asked",
    [
        (b"_left_core_installed: [homeassistant, yuanbao]\n", False),
        (SETTLED + b"plugins: {disabled: [platforms/yuanbao]}\n", False),
        (SETTLED + b"plugins: {disabled: [yuanbao-platform]}\n", False),
        (SETTLED, True),
    ],
    ids=["yuanbao-installed", "disabled-key", "disabled-manifest", "asked"],
)
def test_later_row_that_never_reaches_the_merge(tmp_path, target, config, asked):
    # Never a blanket rejection: no Yuanbao row before 0.23.1, a Yuanbao row marked installed is skipped,
    # a `plugins.disabled` entry ends its use test before the merge, and from 0.23.6 the loader falls
    # back to gateway.json instead of raising. Only the asked row at 0.23.1..0.23.5 stops (even unused:
    # the release asks its use, and the merge raises before any answer).
    config += b"platforms:\n  discord: {extra: broken}\n"
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_bytes(config)
    owed = run_owed(root, target)
    stops = asked and target in LATER
    assert [message.split(":")[1].strip() for _, _, message in owed] == (["yuanbao"] if stops else [])
    assert (root / "config.yaml").read_bytes() == config


@pytest.mark.parametrize("target", LATER)
def test_later_row_merges_its_own_gateway_block(tmp_path, target):
    # `gateway.<name>` is merged for the asked name (`also=frozenset({name})`): Yuanbao's own block
    # raises at its row even though Home Assistant's merge would not merge it.
    root = tmp_path / "home"
    root.mkdir()
    config = SETTLED + b"gateway:\n  yuanbao: {enabled: true, extra: 3}\n"
    (root / "config.yaml").write_bytes(config)
    owed = run_owed(root, target)
    assert [message.split(":")[1].strip() for _, _, message in owed] == ["yuanbao"]
    assert "gateway.yuanbao.extra is not a mapping" in owed[0][2] and "fails" in owed[0][2]
    assert (root / "config.yaml").read_bytes() == config


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_unreadable_input_is_scoped_to_its_home(tmp_path):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root reads any file")
    root = tmp_path / "home"
    profile = root / "profiles/p"
    for home in (root, profile):
        (home / "plugins/homeassistant").mkdir(parents=True)
        (home / "config.yaml").write_bytes(b"toolsets: [homeassistant]\n")
    (root / ".env").write_bytes(b"HASS_TOKEN=x\n")
    (root / ".env").chmod(0)
    try:
        owed = run_owed(root)
    finally:
        (root / ".env").chmod(0o600)
    assert [(home, kind) for home, kind, _ in owed] == [("root", "damaged")]
    assert "inputs cannot be read" in owed[0][2]
    assert (root / "config.yaml").read_bytes() == b"toolsets: [homeassistant]\n"
    assert "_left_core_installed" in yaml.safe_load((profile / "config.yaml").read_bytes())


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
    assert NOTICES["home-layout-meet-pointer"].applies(home)
    # SK08: A26, O13 and O14 have no local proof in the home and are declared non-firing.
    for key in ("credentials-adapter-grants", "other-stores-honcho-history", "other-stores-honcho-memory"):
        assert not NOTICES[key].applies(home)
    data.clear()
    assert not any(n.applies(home) for n in NOTICES.values() if n.applies)


@pytest.mark.parametrize("target", ["0.21.0", "0.21.5"])
def test_old_notice_contracts_are_covered(target):
    # SK08: every left-core notice catalogued for these targets has a predicate (O13/O14 included).
    from hermes_upgrade.passes import plan
    from hermes_upgrade.passes.registry import notice_coverage, notices

    _, missing = notice_coverage(target)
    assert not [i for i in missing if plan.NOTICES[i][1] == "left-core"]
    emitted = {n.id for n in notices(target)}
    assert {"other-stores-honcho-history", "other-stores-honcho-memory"} & emitted == (
        {"other-stores-honcho-memory"} if target == "0.21.5" else {
            "other-stores-honcho-history", "other-stores-honcho-memory"}
    )


@pytest.mark.parametrize("newline", [b"\n", b"\r\n"], ids=["lf", "crlf"])
def test_first_stamp_settings_and_order(tmp_path, newline):
    # SK01: an ordinary CRLF terminator is not ambiguous content; both moves are carried.
    root = tmp_path / "home"
    (root / "plugins/camofox").mkdir(parents=True)
    dotenv = b"CAMOFOX_URL=x\nAGENT_BROWSER_HEADED=1\nAGENT_BROWSER_ENGINE=chrome\n"
    (root / ".env").write_bytes(dotenv.replace(b"\n", newline))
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


@pytest.mark.parametrize(
    "files,fires",
    [
        ({"hindsight/config.json": b'{"mode":"local","bank_id":"b"}'}, True),
        ({"hindsight/config.json": b'{"mode":"local","llm_provider":"openai"}'}, True),
        ({"hindsight/config.json": b'{"mode":"local_embedded"}'}, False),
        ({"hindsight/config.json": b'{"mode":"local_external"}'}, False),
        ({"hindsight/config.json": b'{"mode":"cloud"}'}, False),
        ({"hindsight/config.json": b'{"mode":"Local"}'}, False),
        ({"hindsight/config.json": b"{}"}, False),
        ({"hindsight/config.json": b"{"}, False),
        ({".env": b"HINDSIGHT_MODE=local\n"}, False),
    ],
    ids=["legacy", "legacy-with-llm-keys", "embedded", "external", "cloud", "case", "empty", "corrupt",
         "env-only"],
)
def test_hindsight_replacement_evidence(files, fires):
    # SK08 / O15: "no replacement settings" is checked in the home where the release takes the mode from.
    # The tagged reader takes the FIRST truthy file, the profile's hindsight/config.json (v2026.9.21
    # plugins/memory/hindsight/__init__.py:258-266), and maps only the exact legacy "local" to
    # local_embedded (:691-695). Setup offers only cloud/local_embedded/local_external (:417) and merges
    # into that same file (save_config :404-409): any of those spellings there is replacement evidence.
    # An empty or corrupt file falls through to ~/.hindsight/config.json, outside the home: no notice
    # (absence cannot be shown); the env-only fallback is never reached locally for the same reason.
    from hermes_upgrade.passes.left_core import NOTICES

    ctx = Mock(spec=api.StepContext)
    ctx.target = "0.21.4"
    home = ctx.home = Mock(spec=api.HomeView)
    files = {"config.yaml": b"memory: {provider: hindsight}", **files}
    home.is_file.side_effect = files.__contains__
    home.exists.side_effect = files.__contains__
    home.read_bytes.side_effect = files.__getitem__
    expected = ["hindsight/config.json"] if fires else []
    assert list(NOTICES["other-stores-hindsight-mode"].entries(ctx)) == expected
    files["config.yaml"] = b"memory: {provider: honcho}"
    assert not list(NOTICES["other-stores-hindsight-mode"].entries(ctx))


def test_numeric_enabled(tmp_path):
    root = tmp_path / "home"
    root.mkdir()
    (root / "config.yaml").write_text("gateway: {homeassistant: {enabled: 2}}\n")
    assert execute(root) == [False]


def test_unresolved_creation(tmp_path):
    # SK05/SK08: a withheld first stamp is reported with its home (C55), never skipped in silence.
    root = tmp_path / "home"
    root.mkdir()
    (root / ".env").write_bytes(b"HASS_TOKEN=x\nCAMOFOX_URL=${MISSING}\n")
    assert run_owed(root, "0.22.6") == [
        ("root", "damaged", "C55: config.yaml not created: the browser selection is unresolved.")
    ]
    assert not (root / "config.yaml").exists()


@pytest.mark.parametrize(
    "dotenv",
    [
        b"AGENT_BROWSER_HEADED=${MISSING}\n",
        b"AGENT_BROWSER_PROFILE=relative\n",
    ],
)
def test_uncarried_browser_setting_withholds_creation(tmp_path, dotenv):
    # SK01: a browser move the first stamp cannot carry exactly withholds the creation and reports C52
    # instead of stamping and losing it (v0.22.6 hermes_cli/config_version_stamp.py:78-94).
    root = tmp_path / "home"
    (root / "plugins/camofox").mkdir(parents=True)
    (root / ".env").write_bytes(b"CAMOFOX_URL=x\n" + dotenv)
    assert run_owed(root, "0.22.6") == [
        ("root", "damaged", "C52: config.yaml not created: browser settings cannot be carried exactly.")
    ]
    assert not (root / "config.yaml").exists()


@pytest.mark.parametrize(
    "dotenv,browser",
    [
        (b"AGENT_BROWSER_ENGINE=chr#ome\n", None),
        (b"AGENT_BROWSER_ARGS='a\nb'\n", {"chromium_args": ["a", "b"]}),
        (b"AGENT_BROWSER_ENGINE=chrome # note\n", {"engine": "chrome"}),
        (b'AGENT_BROWSER_ARGS="--a\\n--b"\n', {"chromium_args": ["--a", "--b"]}),
    ],
)
def test_local_browser_setting_is_carried(tmp_path, dotenv, browser):
    # r1 #9, r2 #7, r3 #16: the first stamp moves what the home's own dotenv layer resolves to
    # (v0.22.6 hermes_cli/config_migrations_browser.py:22-60): an inline comment, a quoted multi-line
    # value or an escape is the parser's, not unknown provenance. `chr#ome` is a value, not an engine.
    root = tmp_path / "home"
    (root / "plugins/camofox").mkdir(parents=True)
    (root / ".env").write_bytes(b"CAMOFOX_URL=x\n" + dotenv)
    assert run_owed(root, "0.22.6") == []
    assert yaml.safe_load((root / "config.yaml").read_bytes()).get("browser") == browser


def test_publication():
    from hermes_upgrade.passes.registry import coverage

    complete = [t for t in TARGETS if "left-core" in coverage()[t].implemented_passes]
    assert complete == list(TARGETS)


@pytest.mark.parametrize(
    "config",
    [
        b"toolsets: [homeassistant]\n_left_core_scoped: {old: true}\n",
        b"toolsets: [homeassistant]\nknown_plugin_toolsets: {acp: {kept: true}}\n",
        b"toolsets: [homeassistant]\n_left_core_installed: {old: true}\n",
    ],
    ids=["scoped-mapping", "known-mapping", "installed-mapping"],
)
def test_write_that_would_drop_settings_is_refused(tmp_path, config):
    # Published span: atomic_config_write refuses a write that drops existing mapping settings
    # (v0.21.6 hermes_cli/config.py:2000-2048); the row is reported and left, the file kept.
    root = tmp_path / "home"
    (root / "plugins/homeassistant").mkdir(parents=True)
    (root / "config.yaml").write_bytes(config)
    owed = run_owed(root, "0.22.5")
    assert [(home, kind) for home, kind, _ in owed] == [("root", "damaged")]
    assert "homeassistant: config.yaml would lose settings" in owed[0][2]
    assert (root / "config.yaml").read_bytes() == config


def test_refused_row_keeps_its_sibling(tmp_path):
    root = tmp_path / "home"
    for name in ("homeassistant", "spotify"):
        (root / "plugins" / name).mkdir(parents=True)
    (root / "config.yaml").write_bytes(
        b"toolsets: [homeassistant, spotify]\nknown_plugin_toolsets: {acp: {kept: true}}\n"
    )
    owed = run_owed(root, "0.22.5")
    assert len(owed) == 1 and "homeassistant" in owed[0][2]
    result = yaml.safe_load((root / "config.yaml").read_bytes())
    assert result["_left_core_installed"] == ["spotify"]
    assert result["known_plugin_toolsets"] == {"acp": {"kept": True}}


def test_final_bare_binding_cancels_before_1_0_1(tmp_path):
    # v0.22.5 env loader publishes only final non-None values: `TERMINAL_ENV` alone cancels the earlier one.
    root = tmp_path / "home"
    (root / "plugins/singularity").mkdir(parents=True)
    (root / ".env").write_bytes(b"TERMINAL_ENV=singularity\nTERMINAL_ENV\n")
    assert execute(root, "0.22.5") == [True]
    assert not (root / "config.yaml").exists()


def test_unresolved_sibling_does_not_hide_proved_use(tmp_path):
    # v0.22.5 hermes_cli/left_core_migration.py `listed()` tests any(str(n) in names): a known
    # `langfuse` entry decides even beside an unresolved one.
    root = tmp_path / "home"
    (root / "plugins/langfuse").mkdir(parents=True)
    (root / "config.yaml").write_bytes(b'plugins: {enabled: ["${MISSING}", langfuse]}\n')
    assert execute(root, "0.22.5") == [False]
    assert yaml.safe_load((root / "config.yaml").read_bytes())["_left_core_installed"] == ["langfuse"]
