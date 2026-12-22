"""Tagged offline update tail; DRIVER excludes live plugin work at every target."""

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import harness
import pytest
import yaml

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import plan, plugin_defaults
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

NAME = "plugin-defaults"
TARGETS = RELEASES[RELEASES.index("0.23.2") :]


def execute(root: Path, target="1.0.2", *, hold=False, later=False, owed=(), **facts):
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
    assert [entry.kind for entry in result.owed] == (["held"] if hold else []) + ["damaged"] * len(owed)
    reports = [entry for entry in result.owed if entry.kind == "damaged"]
    assert all(text in entry.message for text, entry in zip(owed, reports, strict=True)), reports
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
    "body,report",
    [
        (b"[]", "config.yaml: cannot be read"),
        (b"bad: [", "config.yaml: cannot be read"),
        (b"x: a\nx: b\n", "config.yaml: cannot be read"),
        (b"security: {allow_lazy_installs: false}", None),
        (b"security: {allow_lazy_installs: 1}", None),
        (b"security: {allow_lazy_installs: 'true'}", None),
        (b"security: ${MISSING}", "policy is unresolved"),
        (b"security:\n  allow_lazy_installs: ${MISSING}\n", "policy is unresolved"),
    ],
)
def test_unknown_or_denied(tmp_path, body, report):
    # SK05: a malformed or non-mapping file keeps the home owed in the release (fetch_policy
    # "unreadable", v1.0.2 hermes_cli/default_plugins.py:300-305,383-384): reported, distinct from a
    # policy denial, which records nothing silently.
    (tmp_path / "plugins/google").mkdir(parents=True)
    path = tmp_path / "config.yaml"
    path.write_bytes(body)
    assert execute(tmp_path, owed=[report] if report else []) == [report is None]
    assert path.read_bytes() == body


@pytest.mark.parametrize("body", [b"", b"# retained\n", b"null\n", b"~\n"])
def test_empty_document_is_an_empty_layer(tmp_path, body):
    # SK05: v1.0.2 gateway/config_loader.py:520-537 reads `read_config_doc(...) or {}`; the settled
    # tree is recorded into the existing file (default_plugins.py:148-163), with no first stamp.
    (tmp_path / "plugins/google").mkdir(parents=True)
    path = tmp_path / "config.yaml"
    path.write_bytes(body)
    assert execute(tmp_path) == [False]
    assert yaml.safe_load(path.read_bytes()) == {"_default_plugins_installed": ["google"]}
    assert execute(tmp_path) == [True]


@pytest.mark.parametrize(
    "switch,value,report",
    [
        ("HERMES_DISABLE_LAZY_INSTALLS", " Yes ", None),
        ("HERMES_CONFIG_BACKEND", "other", "policy is unresolved"),
        ("HERMES_IGNORE_USER_CONFIG", "1", None),
        ("HERMES_BUNDLED_PLUGINS", "/nix/store/other", "bundled plugin inventory"),
    ],
)
def test_process_policy(tmp_path, switch, value, report):
    (tmp_path / "plugins/google").mkdir(parents=True)
    owed = [report] if report else []
    assert execute(tmp_path, hermes_env={switch: value}.get, owed=owed) == [report is None]
    assert not (tmp_path / "config.yaml").exists()


VETO_REPORT = "lazy-install switch may be set"


@pytest.mark.parametrize("profile_env", [b"HERMES_DISABLE_LAZY_INSTALLS=no\n", b""], ids=["lifted", "absent"])
def test_process_veto_reaches_every_home(tmp_path, profile_env):
    # SK02: fetch_policy reads the update process's os.environ for every home and never binds a
    # profile (v1.0.2 hermes_cli/default_plugins.py:294-308). With no home lifting it, every possible
    # launch denies: silent, nothing recorded. A profile dotenv that would lift it if that profile
    # launched the update (env_loader.py:727-763, home .env with override) leaves the launch deciding:
    # every home is kept and reported (ruling SK02), never recorded.
    profile = tmp_path / "profiles/p"
    for home in (tmp_path, profile):
        (home / "plugins/google").mkdir(parents=True)
    (profile / ".env").write_bytes(profile_env)
    veto = {"HERMES_DISABLE_LAZY_INSTALLS": "yes"}.get
    if profile_env:
        assert execute(tmp_path, hermes_env=veto, owed=[VETO_REPORT] * 2) == [False, False]
    else:
        assert execute(tmp_path, hermes_env=veto) == [True, True]
    assert not (tmp_path / "config.yaml").exists() and not (profile / "config.yaml").exists()


@pytest.mark.parametrize("carrier", ["root", "p", "q"])
def test_dotenv_veto_in_any_home_reaches_every_home(tmp_path, carrier):
    # SK02 ruling: the launch home is unknown, so a veto in ANY home's dotenv (a profile's too) may be
    # in effect for the whole update: every home is kept and reported, not just the carrier.
    homes = {"root": tmp_path, "p": tmp_path / "profiles/p", "q": tmp_path / "profiles/q"}
    for home in homes.values():
        (home / "plugins/google").mkdir(parents=True)
    (homes[carrier] / ".env").write_bytes(b"HERMES_DISABLE_LAZY_INSTALLS=1\n")
    assert execute(tmp_path, owed=[VETO_REPORT] * 3) == [False, False, False]
    assert not any((home / "config.yaml").exists() for home in homes.values())


def test_veto_in_every_home_is_a_certain_denial(tmp_path):
    homes = (tmp_path, tmp_path / "profiles/p")
    for home in homes:
        (home / "plugins/google").mkdir(parents=True)
        (home / ".env").write_bytes(b"HERMES_DISABLE_LAZY_INSTALLS=true\n")
    assert execute(tmp_path) == [True, True]
    assert not any((home / "config.yaml").exists() for home in homes)


@pytest.mark.parametrize("carrier", ["root", "p", "q"])
@pytest.mark.parametrize("value", [b"other-bundle", b"' '"], ids=["path", "one-space"])
def test_bundle_selection_in_any_home_reaches_every_home(tmp_path, carrier, value):
    # SK02: the witness of the review: one named profile carries the only HERMES_BUNDLED_PLUGINS
    # binding; if it launched the update, every home sees that bundle. One space is a nonempty
    # (unstripped) selection in v1.0.2 hermes_cli/plugin_identity.py:173-177.
    homes = {"root": tmp_path, "p": tmp_path / "profiles/p", "q": tmp_path / "profiles/q"}
    for home in homes.values():
        (home / "plugins/qqbot").mkdir(parents=True)
    (homes[carrier] / ".env").write_bytes(b"HERMES_BUNDLED_PLUGINS=" + value + b"\n")
    assert execute(tmp_path, owed=["bundled plugin inventory"] * 3) == [False, False, False]
    assert not any((home / "config.yaml").exists() for home in homes.values())


@pytest.mark.parametrize("target", ["1.0.0", "1.0.1", "1.0.2"])
@pytest.mark.parametrize(("switch", "value", "report"), [
    ("HERMES_BUNDLED_PLUGINS", b"selected-bundle", "bundled plugin inventory"),
    ("HERMES_DISABLE_LAZY_INSTALLS", b"yes", VETO_REPORT),
], ids=["bundle", "veto"])
def test_trailing_bare_key_follows_the_tag(tmp_path, target, switch, value, report):
    # SK02 (review witness fix2_edges 5-12): `KEY=value` then a bare `KEY` in the only carrier. From
    # 1.0.1 the bare key keeps the value (v1.0.1 hermes_cli/dotenv_parser.py:84-105), so every home is
    # kept and reported; at 1.0.0 it replaces it with None (env_loader.py:491-505): stock, recorded.
    homes = (tmp_path, tmp_path / "profiles/p")
    for home in homes:
        (home / "plugins/qqbot").mkdir(parents=True)
    (homes[1] / ".env").write_bytes(switch.encode() + b"=" + value + b"\n" + switch.encode() + b"\n")
    if target == "1.0.0":
        assert execute(tmp_path, target) == [False, False]
        assert all(b"qqbot" in (home / "config.yaml").read_bytes() for home in homes)
    else:
        assert execute(tmp_path, target, owed=[report] * 2) == [False, False]
        assert not any((home / "config.yaml").exists() for home in homes)


@pytest.mark.parametrize(("switch", "value", "owed", "skipped"), [
    ("HERMES_BUNDLED_PLUGINS", b"selected-bundle", ["bundled plugin inventory"] * 2, [False, False]),
    ("HERMES_DISABLE_LAZY_INSTALLS", b"yes", [], [True, True]),  # the administrator's veto is certain
], ids=["bundle", "veto"])
def test_trailing_bare_key_in_managed_dotenv(tmp_path, switch, value, owed, skipped):
    homes = (tmp_path, tmp_path / "profiles/p")
    for home in homes:
        (home / "plugins/qqbot").mkdir(parents=True)
    admin = {".env": switch.encode() + b"=" + value + b"\n" + switch.encode() + b"\n"}
    assert execute(tmp_path, "1.0.2", managed_file=admin.get, owed=owed) == skipped
    assert not any((home / "config.yaml").exists() for home in homes)


LAYERED_VETO = b"HERMES_DISABLE_LAZY_INSTALLS=${FIXTURE_POLICY:-}\n"


@pytest.mark.parametrize(("policies", "owed", "skipped"), [
    ({"root": b"yes", "p": b"yes"}, [], [True, True]),
    ({"p": b"yes"}, [VETO_REPORT] * 2, [False, False]),
    ({}, [VETO_REPORT] * 2, [False, False]),
    ({"root": b"no", "p": b"no"}, [], [False, False]),
], ids=["every-launch", "one-launch", "launch-environment", "every-launch-lifts"])
def test_managed_veto_interpolates_the_launch_layer(tmp_path, policies, owed, skipped):
    # SK02 (review witness third_round_edges 2): the managed .env is applied last and resolves
    # `${NAME}` against what the launch home's .env published first (v1.0.2 hermes_cli/env_loader.py:
    # 620-650,1105-1120). A value every launch publishes decides; a process variable no layer binds
    # is unknown offline, so the launch decides and every home is kept and reported.
    homes = {"root": tmp_path, "p": tmp_path / "profiles/p"}
    for name, home in homes.items():
        (home / "plugins/qqbot").mkdir(parents=True)
        if name in policies:
            (home / ".env").write_bytes(b"FIXTURE_POLICY=" + policies[name] + b"\n")
    assert execute(tmp_path, managed_file={".env": LAYERED_VETO}.get, owed=owed) == skipped
    recorded = [(home / "config.yaml").exists() for home in homes.values()]
    assert recorded == [skipped == [False, False] and not owed] * 2


@pytest.mark.parametrize(("token", "owed", "skipped"), [
    (b"OP_SERVICE_ACCOUNT_TOKEN=set\n", [], [False, False]),
    (b"OP_SERVICE_ACCOUNT_TOKEN=\n", [], [True, True]),
    (b"", [VETO_REPORT] * 2, [False, False]),
], ids=["gate-closed", "gate-open", "gate-unknown"])
def test_op_env_layer_is_bootstrap_gated(tmp_path, token, owed, skipped):
    # SK02: `.op.env` loads after `.env`, fill-only, and only when the process then has no
    # OP_SERVICE_ACCOUNT_TOKEN (v1.0.2 hermes_cli/env_loader.py:1013-1025). Its veto is certain when
    # the home's .env leaves the token empty, absent when the .env sets it, and the launch environment
    # decides (kept and reported) when no file binds it.
    homes = (tmp_path, tmp_path / "profiles/p")
    for home in homes:
        (home / "plugins/qqbot").mkdir(parents=True)
        (home / ".env").write_bytes(token)
        (home / ".op.env").write_bytes(b"HERMES_DISABLE_LAZY_INSTALLS=yes\n")
    assert execute(tmp_path, owed=owed) == skipped
    expected = token == b"OP_SERVICE_ACCOUNT_TOKEN=set\n"
    assert [(home / "config.yaml").exists() for home in homes] == [expected] * 2


def test_op_env_fills_only_and_feeds_the_managed_layer(tmp_path):
    # SK02: the .env value wins over `.op.env` (override=False); a name only `.op.env` binds reaches the
    # managed layer's interpolation, which then vetoes in every launch. Fill-only cannot replace a
    # process value, so a name the tool cannot see in the process (not a HERMES_* switch) stays unknown.
    homes = (tmp_path, tmp_path / "profiles/p")
    for home in homes:
        (home / "plugins/qqbot").mkdir(parents=True)
        (home / ".env").write_bytes(b"OP_SERVICE_ACCOUNT_TOKEN=\nHERMES_DISABLE_LAZY_INSTALLS=no\n")
        (home / ".op.env").write_bytes(b"HERMES_DISABLE_LAZY_INSTALLS=yes\n")
    assert execute(tmp_path) == [False, False]
    assert all(b"qqbot" in (home / "config.yaml").read_bytes() for home in homes)
    for home in homes:
        (home / "config.yaml").unlink()
        (home / ".op.env").write_bytes(b"HERMES_FIXTURE_POLICY=yes\nFIXTURE_POLICY=yes\n")
    admin = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=${HERMES_FIXTURE_POLICY:-}\n"}
    assert execute(tmp_path, managed_file=admin.get) == [True, True]
    layered = {".env": LAYERED_VETO}.get
    assert execute(tmp_path, managed_file=layered, owed=[VETO_REPORT] * 2) == [False, False]
    assert not any((home / "config.yaml").exists() for home in homes)


@pytest.mark.parametrize(("platform", "dotenv", "managed", "owed", "skipped"), [
    (WINDOWS, b"fixture_policy=yes\n", b"${FIXTURE_POLICY:-}", [], [True, True]),
    (WINDOWS, b"FIXTURE_POLICY=yes\n", b"${fixture_policy:-}", [], [False, False]),
    (POSIX, b"fixture_policy=yes\n", b"${FIXTURE_POLICY:-}", [VETO_REPORT] * 2, [False, False]),
    (POSIX, b"fixture_policy=yes\n", b"${fixture_policy:-}", [], [True, True]),
], ids=["windows-stored-key", "windows-exact-reference", "posix-other-case", "posix-same-case"])
def test_layered_interpolation_key_case(tmp_path, platform, dotenv, managed, owed, skipped):
    # The Windows key-case rule (launch round LM-ENV-02): a layer publishes under the stored
    # (upper-case) key and a later layer's `${NAME}` lookup in that snapshot is exact-key.
    homes = (tmp_path, tmp_path / "profiles/p")
    for home in homes:
        (home / "plugins/qqbot").mkdir(parents=True)
        (home / ".env").write_bytes(dotenv)
    admin = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=" + managed + b"\n"}
    family = "win32" if platform is WINDOWS else "linux"
    assert execute(tmp_path, platform=platform, family=family, managed_file=admin.get, owed=owed) == skipped
    assert [(home / "config.yaml").exists() for home in homes] == [not owed and skipped == [False, False]] * 2


# `yées` loses its non-ASCII character to the tagged credential sanitizer and becomes `yes`.
NON_ASCII = "yées".encode()


def _two_launches(tmp_path, dotenv):
    homes = (tmp_path, tmp_path / "profiles/p")
    for home in homes:
        (home / "plugins/qqbot").mkdir(parents=True)
        if dotenv is not None:
            (home / ".env").write_bytes(dotenv)
    return homes


@pytest.mark.parametrize(("platform", "dotenv", "reference", "skipped"), [
    (WINDOWS, b"fixture_policy_key=" + NON_ASCII + b"\n", b"${FIXTURE_POLICY_KEY:-}", [True, True]),
    (WINDOWS, b"FIXTURE_POLICY_KEY=" + NON_ASCII + b"\n", b"${FIXTURE_POLICY_KEY:-}", [True, True]),
    (WINDOWS, b"Fixture_Policy_Token=" + NON_ASCII + b"\n", b"${FIXTURE_POLICY_TOKEN:-}", [True, True]),
    (POSIX, b"fixture_policy_key=" + NON_ASCII + b"\n", b"${fixture_policy_key:-}", [False, False]),
    (POSIX, b"FIXTURE_POLICY_KEY=" + NON_ASCII + b"\n", b"${FIXTURE_POLICY_KEY:-}", [True, True]),
], ids=["windows-lowercase", "windows-uppercase-control", "windows-mixed-token", "posix-lowercase-control",
        "posix-uppercase"])
def test_sanitizer_checks_the_stored_key(tmp_path, platform, dotenv, reference, skipped):
    # SK02-WIN (review fourth_round_edges): the tagged sanitizer runs after the layer is published and
    # walks `os.environ` by its STORED key (Windows: upper case), so a lowercase `..._key` binding is
    # credential-shaped there and its `é` is stripped before the managed layer reads `${...}` (exact
    # key) (v1.0.2 hermes_cli/env_loader.py:384-402,634-661,1105-1120). On POSIX the lowercase key keeps
    # its spelling: no suffix, nothing stripped, no veto.
    homes = _two_launches(tmp_path, dotenv)
    admin = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=" + reference + b"\n"}
    family = "win32" if platform is WINDOWS else "linux"
    assert execute(tmp_path, platform=platform, family=family, managed_file=admin.get) == skipped
    assert [(home / "config.yaml").exists() for home in homes] == [skipped == [False, False]] * 2


def test_sanitizer_cleans_launch_values(tmp_path):
    # SK02-WIN: the sanitizer after the home `.env` load cleans every stored credential, launch values
    # included (env_loader.py:397-399 iterates `os.environ`), before the managed layer interpolates.
    _two_launches(tmp_path, b"# loaded\n")
    admin = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=${HERMES_FIXTURE_TOKEN:-}\n"}
    launch = {"HERMES_FIXTURE_TOKEN": NON_ASCII.decode()}.get
    assert execute(tmp_path, managed_file=admin.get, hermes_env=launch) == [True, True]


LAUNCH_ONLY_REFERENCE = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=${HERMES_INSTALL_STATE_DIR:-yes}\n"}


@pytest.mark.parametrize("platform", [POSIX, WINDOWS], ids=["posix", "windows"])
@pytest.mark.parametrize(("dotenv", "skipped"), [
    (b"HERMES_INSTALL_STATE_DIR=no\n", [True, True]),
    (b"hermes_install_state_dir=no\n", [True, True]),
    (b"# no assignment\n", [True, True]),
    (None, [True, True]),
], ids=["protected-binding", "folded-name", "absent-control", "no-dotenv-control"])
def test_launch_only_binding_is_not_published(tmp_path, platform, dotenv, skipped):
    # SK02-PUBLISH (review fourth_round_edges): from 0.23.5 the loader refuses to publish
    # HERMES_INSTALL_STATE_DIR from any dotenv, in any letter case (v1.0.2 hermes_constants.py:1094-1102;
    # hermes_cli/env_loader.py:634-640), so the managed layer's `${HERMES_INSTALL_STATE_DIR:-yes}` takes its
    # default on every launch: the veto is certain and nothing is recorded.
    homes = _two_launches(tmp_path, dotenv)
    family = "win32" if platform is WINDOWS else "linux"
    assert execute(
        tmp_path, platform=platform, family=family, managed_file=LAUNCH_ONLY_REFERENCE.get
    ) == skipped
    assert not any((home / "config.yaml").exists() for home in homes)


def test_launch_only_refusal_folds_on_posix(tmp_path):
    # `is_launch_only_env_key` folds on every platform (hermes_constants.py:1098-1102): a POSIX lowercase
    # `hermes_install_state_dir` is refused too, so a later exact-case `${hermes_install_state_dir:-yes}`
    # reads the launch environment's own (unobservable) lowercase variable: the launch decides, every
    # home is kept and reported. The control with an ordinary lowercase name is published and lifts
    # the veto.
    admin = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=${hermes_install_state_dir:-yes}\n"}
    homes = _two_launches(tmp_path, b"hermes_install_state_dir=no\n")
    assert execute(tmp_path, managed_file=admin.get, owed=[VETO_REPORT] * 2) == [False, False]
    assert not any((home / "config.yaml").exists() for home in homes)
    control = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=${hermes_fixture_dir:-yes}\n"}
    for home in (tmp_path, tmp_path / "profiles/p"):
        (home / ".env").write_bytes(b"hermes_fixture_dir=no\n")
    assert execute(tmp_path, managed_file=control.get) == [False, False]


@pytest.mark.parametrize(("inherited", "skipped"), [("yes", [True, True]), ("no", [False, False])])
def test_launch_only_refusal_keeps_the_inherited_value(tmp_path, inherited, skipped):
    # SK02-PUBLISH: the refused line leaves the launch value intact; the later layer reads that value.
    written = b"no" if inherited == "yes" else b"yes"
    homes = _two_launches(tmp_path, b"HERMES_INSTALL_STATE_DIR=" + written + b"\n")
    launch = {"HERMES_INSTALL_STATE_DIR": inherited}.get
    admin = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=${HERMES_INSTALL_STATE_DIR:-yes}\n"}
    assert execute(tmp_path, managed_file=admin.get, hermes_env=launch) == skipped
    assert [(home / "config.yaml").exists() for home in homes] == [skipped == [False, False]] * 2


def test_launch_only_line_is_readable_in_its_own_file(tmp_path):
    # SK02-PUBLISH: refusal applies at publication, not while the file resolves its own lines
    # (env_loader.py:629-640): a same-file `${HERMES_INSTALL_STATE_DIR}` still reads the refused line.
    homes = _two_launches(
        tmp_path, b"HERMES_INSTALL_STATE_DIR=yes\nHERMES_DISABLE_LAZY_INSTALLS=${HERMES_INSTALL_STATE_DIR}\n"
    )
    assert execute(tmp_path) == [True, True]
    assert not any((home / "config.yaml").exists() for home in homes)
    # and the published switch, not the refused name, is what a later layer sees
    admin = {".env": b"HERMES_DISABLE_LAZY_INSTALLS=${HERMES_INSTALL_STATE_DIR:-no}\n"}
    assert execute(tmp_path, managed_file=admin.get) == [False, False]
    assert all(b"qqbot" in (home / "config.yaml").read_bytes() for home in homes)


def test_process_bundle_selection_is_not_stripped(tmp_path):
    (tmp_path / "plugins/qqbot").mkdir(parents=True)
    space = {"HERMES_BUNDLED_PLUGINS": " "}.get
    assert execute(tmp_path, hermes_env=space, owed=["bundled plugin inventory"]) == [False]
    assert not (tmp_path / "config.yaml").exists()
    empty = {"HERMES_BUNDLED_PLUGINS": ""}.get
    assert execute(tmp_path, hermes_env=empty) == [False]  # stock: recorded
    assert b"qqbot" in (tmp_path / "config.yaml").read_bytes()


def test_root_dotenv_veto_reaches_profiles(tmp_path):
    profile = tmp_path / "profiles/p"
    for home in (tmp_path, profile):
        (home / "plugins/google").mkdir(parents=True)
    (tmp_path / ".env").write_bytes(b"HERMES_DISABLE_LAZY_INSTALLS=1\n")
    assert execute(tmp_path, owed=[VETO_REPORT] * 2) == [False, False]
    assert not (profile / "config.yaml").exists() and not (tmp_path / "config.yaml").exists()


def test_bundled_override_is_reported(tmp_path):
    # SK02: with another bundle selected, a platform default the bundle still ships is no default
    # (v1.0.2 hermes_cli/default_plugins.py:78-100, plugin_identity.py:173-177). No inventory: report.
    (tmp_path / "plugins/qqbot").mkdir(parents=True)
    path = tmp_path / "config.yaml"
    path.write_bytes(b"{}\n")
    other = {"HERMES_BUNDLED_PLUGINS": "other-bundle"}.get
    assert execute(tmp_path, hermes_env=other, owed=["bundled plugin inventory"]) == [False]
    assert path.read_bytes() == b"{}\n"
    (tmp_path / ".env").write_bytes(b"HERMES_BUNDLED_PLUGINS=other-bundle\n")
    assert execute(tmp_path, owed=["bundled plugin inventory"]) == [False]
    assert path.read_bytes() == b"{}\n"


def write_failure(fails):
    original = View.write_bytes

    def write(self, rel, data):
        if fails(self, rel, data):
            raise PermissionError("synthetic configuration write failure")
        return original(self, rel, data)

    return patch.object(View, "write_bytes", write)


def test_write_failure_is_scoped_to_its_home(tmp_path):
    # SK03: one home's failed save is caught per home (v1.0.2 default_plugins.py:442-455); the
    # healthy profile is still recorded and the run is not rolled back.
    profile = tmp_path / "profiles/p"
    for home in (tmp_path, profile):
        (home / "plugins/google").mkdir(parents=True)
        (home / "config.yaml").write_bytes(b"x: 1\n")
    with write_failure(lambda view, rel, _: view.id == "root" and rel == "config.yaml"):
        assert execute(tmp_path, owed=["cannot be written (PermissionError)"]) == [False, False]
    assert (tmp_path / "config.yaml").read_bytes() == b"x: 1\n"
    assert yaml.safe_load((profile / "config.yaml").read_bytes()) == {
        "x": 1, "_default_plugins_installed": ["google"]
    }


def test_second_phase_failure_keeps_the_first(tmp_path):
    # SK03: the release saves each phase (v1.0.2 default_plugins.py:420-435); a failed platform phase
    # leaves the settled first phase recorded, and other homes keep their own phases.
    (tmp_path / "config.yaml").write_bytes(b"x: 1\n")
    for name in ("google", "qqbot"):
        (tmp_path / "plugins" / name).mkdir(parents=True)
    (tmp_path / "profiles/p/plugins/qqbot").mkdir(parents=True)

    def second(view, rel, data):
        return view.id == "root" and b"qqbot" in data

    with write_failure(second):
        assert execute(tmp_path, owed=["cannot be written"]) == [False, False]
    assert yaml.safe_load((tmp_path / "config.yaml").read_bytes()) == {
        "x": 1, "_default_plugins_installed": ["google"]
    }
    assert yaml.safe_load((tmp_path / "profiles/p/config.yaml").read_bytes())[
        "_default_plugins_installed"
    ] == ["qqbot"]
    assert execute(tmp_path) == [False, True]
    assert yaml.safe_load((tmp_path / "config.yaml").read_bytes())["_default_plugins_installed"] == [
        "google", "qqbot"
    ]


def test_first_phase_failure_still_runs_the_second(tmp_path):
    # SK03: `_install_phase` catches per home inside each phase (v1.0.2 default_plugins.py:442-455) and
    # the platform phase re-reads the unwritten config (:329,383-384): a failed first-phase save is
    # reported and the root's writable platform phase is still recorded; the profile records both.
    profile = tmp_path / "profiles/p"
    for home in (tmp_path, profile):
        for name in ("google", "qqbot"):
            (home / "plugins" / name).mkdir(parents=True)
        (home / "config.yaml").write_bytes(b"{}\n")
    attempted = []

    def first(view, rel, data):
        if view.id == "root" and rel == "config.yaml":
            attempted.append(yaml.safe_load(data)["_default_plugins_installed"])
            return attempted[-1] == ["google"]
        return False

    with write_failure(first):
        assert execute(tmp_path, owed=["cannot be written (PermissionError)"]) == [False, False]
    assert attempted == [["google"], ["qqbot"]]
    root = yaml.safe_load((tmp_path / "config.yaml").read_bytes())
    assert root == {"_default_plugins_installed": ["qqbot"]}
    assert yaml.safe_load((profile / "config.yaml").read_bytes()) == {
        "_default_plugins_installed": ["google", "qqbot"]
    }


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
    # SK05: a withheld first stamp is reported with its home (C52), never silent or a success.
    (tmp_path / "plugins/google").mkdir(parents=True)
    (tmp_path / ".env").write_bytes(unsafe)
    assert execute(tmp_path, owed=["C52: config.yaml not created"]) == [False]
    assert not (tmp_path / "config.yaml").exists()


def test_unresolved_camofox_first_stamp_is_reported(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    (tmp_path / ".env").write_bytes(b"CAMOFOX_URL=local\nBROWSER_CDP_URL=${MISSING}\n")
    assert execute(tmp_path, owed=["C55: config.yaml not created"]) == [False]
    assert not (tmp_path / "config.yaml").exists()


def test_first_stamp_safe_layers(tmp_path):
    (tmp_path / "plugins/qqbot").mkdir(parents=True)
    (tmp_path / ".env").write_bytes(
        b"CAMOFOX_URL=x\nBROWSER_CDP_URL=x\nCHOICE=chrome\nAGENT_BROWSER_ENGINE=${CHOICE}\n"
        b"AGENT_BROWSER_ARGS=one,two\nAGENT_BROWSER_PROFILE=/profile\n"
    )
    path = tmp_path / "config.yaml"
    admin = {".env": b"AGENT_BROWSER_ENGINE=chrome\n"}
    assert execute(tmp_path, managed_file=admin.get, owed=["C52"]) == [False]
    assert not path.exists()
    assert execute(tmp_path, family="linux") == [False]
    assert path.read_bytes() == (
        b"_default_plugins_installed:\n  - qqbot\n_config_version: 57\nbrowser:\n  user_data_dir: /profile\n"
        b"  chromium_args:\n    - one\n    - two\n  engine: chrome\n"
    )


def test_invalid_managed_policy(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    managed = {"config.yaml": b"security: ["}.get
    assert execute(tmp_path, managed_file=managed, owed=["administrator's config.yaml"]) == [False]
    assert not (tmp_path / "config.yaml").exists()


def test_unknown_directory_not_a_choice(tmp_path):
    (tmp_path / "plugins/google").mkdir(parents=True)
    (tmp_path / "plugins/.install-metadata.json").write_bytes(b'{"../x":{"catalog_name":"google"}}')
    assert execute(tmp_path) == [True]
    assert not (tmp_path / "config.yaml").exists()
