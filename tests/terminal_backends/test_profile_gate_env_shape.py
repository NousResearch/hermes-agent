"""A profile gate is a PLATFORM prefix plus a gate-shaped suffix; an operator's own variable that
merely contains ``_ALLOWED_`` is script data and must survive the routed-child strip (#119539)."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from terminal_backends.local import (
    build_subprocess_env, gateway_child_env, served_profile_child_env, strip_launch_profile_env)
from terminal_backends.local_env_policy import is_profile_gate_env


def test_operator_allowlist_shaped_vars_are_not_gates_but_platform_gates_are():
    # Same suffix shape on both sides — only the owner prefix decides.
    assert not is_profile_gate_env("DEMO_ALLOWED_SENDER")
    assert not is_profile_gate_env("ACCESS_ALLOWED_CALLBACK_ACE_TYPE")
    assert not is_profile_gate_env("HERMES_MEDIA_ALLOW_DIRS")
    for gate in ("DISCORD_ALLOWED_CHANNELS", "TELEGRAM_GROUP_ALLOWED_CHATS", "GATEWAY_ALLOW_ALL_USERS",
                 "WHATSAPP_GROUP_ALLOW_FROM", "QQ_GROUP_ALLOWED_USERS", "IRC_ALLOW_ALL_USERS"):
        assert is_profile_gate_env(gate), gate


def test_routed_no_agent_script_env_keeps_operator_allowlist_and_drops_platform_gate(tmp_path, monkeypatch):
    """The cron ``no_agent`` spawn seam: a child built for ANOTHER profile drops Hermes gates but
    keeps the operator's script data, whatever its name looks like."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    launch = tmp_path / ".hermes"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    (other / ".env").write_text("OTHER_MARKER=1\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("DEMO_ALLOWED_SENDER", "someone@example.com")
    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", "111")

    ht = set_hermes_home_override(str(other))
    st = set_secret_scope(build_profile_secret_scope(other), profile_home=str(other))
    try:
        env = build_subprocess_env(strip_launch_profile=True)
    finally:
        reset_secret_scope(st)
        reset_hermes_home_override(ht)
    assert env.get("DEMO_ALLOWED_SENDER") == "someone@example.com"
    assert "DISCORD_ALLOWED_CHANNELS" not in env
    assert os.environ["DISCORD_ALLOWED_CHANNELS"] == "111"  # the strip never mutates the process env


def test_routed_child_gets_no_credential_the_launch_profiles_config_names(tmp_path, monkeypatch):
    """A custom endpoint's key lives under a name only that profile's config.yaml knows. Supplied by
    the launch environment (a unit file, a container), it is in ``os.environ`` for every profile the
    process serves, and the scrub asks the BOUND profile's config which names are credentials."""
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    launch = tmp_path / ".hermes"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    (launch / "config.yaml").write_text(
        "model:\n  provider: custom\n  base_url: http://127.0.0.1:9/v1\n  api_key: ${CORP_GATEWAY_CRED}\n"
        "providers:\n  corp:\n    api_key_env: CORP_PROVIDER_CRED\n", encoding="utf-8")
    (other / "config.yaml").write_text("model:\n  provider: custom\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setenv("CORP_GATEWAY_CRED", "launch-gateway")
    monkeypatch.setenv("CORP_PROVIDER_CRED", "launch-provider")
    monkeypatch.setenv("OPERATOR_SCRIPT_DATA", "kept")

    ht = set_hermes_home_override(str(other))
    st = set_secret_scope(build_profile_secret_scope(other), profile_home=str(other))
    try:
        built = build_subprocess_env(strip_launch_profile=True)
        served = served_profile_child_env(target_home=other, inherit_credentials=True)
    finally:
        reset_secret_scope(st)
        reset_hermes_home_override(ht)

    for env in (built, served):
        assert "CORP_GATEWAY_CRED" not in env and "CORP_PROVIDER_CRED" not in env
        assert env.get("OPERATOR_SCRIPT_DATA") == "kept"


def _two_homes(tmp_path, monkeypatch, launch_config, other_config):
    launch = tmp_path / ".hermes"
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    (launch / "config.yaml").write_text(launch_config, encoding="utf-8")
    (other / "config.yaml").write_text(other_config, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    return other


def test_numbered_launch_credential_goes_and_process_wide_names_stay(tmp_path, monkeypatch):
    """The credential pool rotates ``<NAME>_2`` with ``<NAME>``; a credential field that builds a path
    from ``${HOME}``, ``${USERPROFILE}`` or an XDG directory does not make those names credentials."""
    other = _two_homes(tmp_path, monkeypatch,
                       "model:\n  provider: custom\n  api_key: ${CORP_GATEWAY_CRED}\n"
                       "platforms:\n  demo:\n    signing_key: ${HOME}/keys/${USER}.pem\n"
                       "  win:\n    signing_key: ${USERPROFILE}/keys/${LOGNAME}.pem\n"
                       "  xdg:\n    signing_key: ${XDG_RUNTIME_DIR}/${TEMP}/${APPDATA}.pem\n"
                       "  relay:\n    signing_key: ${GATEWAY_RELAY_INSTANCE_ID}\n", "model: {}\n")
    monkeypatch.setenv("CORP_GATEWAY_CRED_2", "launch-second")
    host = {name: "host" for name in
            ("HOME", "USER", "USERPROFILE", "LOGNAME", "XDG_RUNTIME_DIR", "TEMP", "APPDATA",
             "GATEWAY_RELAY_INSTANCE_ID")}
    env = strip_launch_profile_env({**os.environ, **host}, other)
    assert "CORP_GATEWAY_CRED_2" not in env
    assert {name: env.get(name) for name in host} == host


def test_restarted_sibling_gateway_keeps_what_the_shell_exported(tmp_path, monkeypatch):
    """An update restarts a sibling's gateway from the user's shell, whose exported key may be the
    only copy: the gateway gets it also when the launch config names it and the sibling uses it
    outside a credential field. Any other child for that profile keeps only what both declare."""
    from hermes_cli.gateway_restart_env import profile_gateway_restart_env

    shared = "  shared:\n    api_key_env: SHARED_CORP_CRED\n"
    other = _two_homes(tmp_path, monkeypatch,
                       "providers:\n" + shared + "  std:\n    api_key_env: GROQ_API_KEY\n"
                       "  corp:\n    api_key_env: CORP_PROVIDER_CRED\n",
                       "providers:\n" + shared + "  second:\n    api_key_env: CORP_PROVIDER_CRED_2\n")
    needed = ("SHARED_CORP_CRED", "SHARED_CORP_CRED_2", "GROQ_API_KEY", "CORP_PROVIDER_CRED_2")
    for name in (*needed, "CORP_PROVIDER_CRED"):
        monkeypatch.setenv(name, "from-shell")
    restarted = profile_gateway_restart_env(str(other))
    assert {name for name in (*needed, "CORP_PROVIDER_CRED") if restarted.get(name) != "from-shell"} == set()
    env = strip_launch_profile_env(dict(os.environ), other)  # the rule is back once the restart env is built
    assert {name for name in needed if env.get(name) == "from-shell"} == set(needed)
    assert "CORP_PROVIDER_CRED" not in env


@contextmanager
def _bound(home):
    from agent.secret_scope import build_profile_secret_scope, reset_secret_scope, set_secret_scope
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    ht = set_hermes_home_override(str(home))
    st = set_secret_scope(build_profile_secret_scope(home), profile_home=str(home))
    try:
        yield
    finally:
        reset_secret_scope(st)
        reset_hermes_home_override(ht)


def test_gateway_started_for_another_profile_keeps_what_the_shell_exported(tmp_path, monkeypatch):
    """``hermes -p x gateway restart --all`` starts the host gateway with that home bound: a key only
    the shell exported stays, as in the gateway an update restarts. A worker still loses it."""
    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_PROVIDER_CRED\n",
                       "terminal:\n  env_passthrough: [CORP_PROVIDER_CRED]\n")
    monkeypatch.setenv("CORP_PROVIDER_CRED", "from-shell")
    with _bound(other):
        gateway = gateway_child_env(other)
        worker = served_profile_child_env(target_home=other, inherit_credentials=True)
    assert gateway.get("CORP_PROVIDER_CRED") == "from-shell"
    assert "CORP_PROVIDER_CRED" not in worker


@pytest.mark.parametrize("launch_slot", ["environment", "dotenv"])
@pytest.mark.parametrize("other_dotenv", ["", "KEY_SLOT=OTHER_CRED\n"])
def test_templated_key_pointer_is_read_with_its_own_profiles_values(tmp_path, monkeypatch, launch_slot, other_dotenv):
    """``api_key_env: "${KEY_SLOT}"`` in the launch config names what KEY_SLOT is for the launch
    profile, whatever the served profile calls its own."""
    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: ${KEY_SLOT}\n", "model: {}\n")
    if launch_slot == "environment":
        monkeypatch.setenv("KEY_SLOT", "CORP_CRED")
    else:
        (tmp_path / ".hermes" / ".env").write_text("KEY_SLOT=CORP_CRED\n", encoding="utf-8")
    (other / ".env").write_text(other_dotenv, encoding="utf-8")
    monkeypatch.setenv("CORP_CRED", "launch")
    monkeypatch.setenv("OTHER_CRED", "kept")
    with _bound(other):
        env = strip_launch_profile_env(dict(os.environ), other)
    assert "CORP_CRED" not in env
    assert env.get("OTHER_CRED") == "kept"


@pytest.mark.parametrize("pointer, dotenv", [("${OWN_SLOT}", "OWN_SLOT=SHARED_CRED\n"), ("${USER}_CRED", "USER=WRONG\n")])
def test_target_profiles_templated_key_pointer_keeps_the_shared_name(tmp_path, monkeypatch, pointer, dotenv):
    """The target need not be the bound profile: its pointer still reads its own ``.env``, and a
    process-wide name the process environment, as the config loader does."""
    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: SHARED_CRED\n",
                       "providers:\n  corp:\n    api_key_env: " + pointer + "\n")
    (other / ".env").write_text(dotenv, encoding="utf-8")
    monkeypatch.setenv("SHARED_CRED", "container")
    monkeypatch.setenv("USER", "SHARED")
    assert strip_launch_profile_env(dict(os.environ), other).get("SHARED_CRED") == "container"


def test_target_profiles_pointer_never_reads_the_launch_environment(tmp_path, monkeypatch):
    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n",
                       "providers:\n  corp:\n    api_key_env: ${OWN_SLOT}\n")
    monkeypatch.setenv("CORP_CRED", "launch")
    monkeypatch.setenv("OWN_SLOT", "CORP_CRED")
    assert "CORP_CRED" not in strip_launch_profile_env(dict(os.environ), other)


def test_name_the_managed_config_declares_is_every_profiles(tmp_path, monkeypatch):
    named = "providers:\n  corp:\n    api_key_env: ORG_CRED\n"
    other = _two_homes(tmp_path, monkeypatch, named, "model: {}\n")
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(named, encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("ORG_CRED", "container")
    assert strip_launch_profile_env(dict(os.environ), other).get("ORG_CRED") == "container"


def test_unreadable_launch_config_still_names_its_credentials(tmp_path, monkeypatch):
    """A config.yaml broken by an edit is read from its newest good backup, as the scrub reads it."""
    from hermes_cli.config_backups import backup_config

    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n", "model: {}\n")
    monkeypatch.setenv("CORP_CRED", "launch")
    config = tmp_path / ".hermes" / "config.yaml"
    backup_config(config, "good")
    config.write_text("providers: [unclosed\n", encoding="utf-8")
    assert "CORP_CRED" not in strip_launch_profile_env(dict(os.environ), other)


@pytest.mark.parametrize("failure", ["unparsable", "unavailable"])
def test_launch_config_that_stops_being_readable_keeps_its_names(tmp_path, monkeypatch, failure):
    """No good backup to fall back on: what the process read before still counts, until the file reads again."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_store import ConfigStore

    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n"
                       "  slot:\n    api_key_env: ${KEY_SLOT}\n", "model: {}\n")
    for name, value in (("CORP_CRED", "launch"), ("KEY_SLOT", "SLOT_CRED"), ("SLOT_CRED", "launch")):
        monkeypatch.setenv(name, value)
    config = tmp_path / ".hermes" / "config.yaml"
    strip_launch_profile_env(dict(os.environ), other)
    with monkeypatch.context() as broken:
        if failure == "unparsable":
            config.write_text("providers: [unclosed\n", encoding="utf-8")
        else:
            def read(*args, **kwargs):
                raise ConfigBackendUnavailable("plane down")
            broken.setattr(ConfigStore, "read", read)
        env = strip_launch_profile_env(dict(os.environ), other)
    assert not {"CORP_CRED", "SLOT_CRED"} & set(env)
    config.write_text("model: {}\n", encoding="utf-8")
    assert strip_launch_profile_env(dict(os.environ), other).get("CORP_CRED") == "launch"


_SLOT_CONFIG = "providers:\n  corp:\n    api_key_env: ${KEY_SLOT}\n"


@pytest.mark.parametrize("launch_config, other_config, managed_config", [
    (_SLOT_CONFIG, _SLOT_CONFIG, ""),
    ("model: {}\n", "model: {}\n", _SLOT_CONFIG),
    (_SLOT_CONFIG + "  same:\n    api_key_env: CORP_CRED\n", _SLOT_CONFIG, ""),
], ids=["both-profiles", "managed", "launch-names-it-twice"])
def test_pointer_both_profiles_hold_keeps_the_key_it_names(
        tmp_path, monkeypatch, launch_config, other_config, managed_config):
    """The container supplies the slot and the key; the child inherits the slot, so its own config names that key."""
    other = _two_homes(tmp_path, monkeypatch, launch_config, other_config)
    managed = tmp_path / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(managed_config, encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("KEY_SLOT", "CORP_CRED")
    monkeypatch.setenv("CORP_CRED", "container")
    with _bound(other):
        env = served_profile_child_env(target_home=other, inherit_credentials=True)
    assert (env.get("KEY_SLOT"), env.get("CORP_CRED")) == ("CORP_CRED", "container")


@pytest.mark.parametrize("launch_dotenv, other_dotenv, launch_config", [
    ("KEY_SLOT=CORP_CRED\n", "", _SLOT_CONFIG),
    ("", "KEY_SLOT=OTHER_CRED\n", _SLOT_CONFIG),
    ("", "", _SLOT_CONFIG + "  odd:\n    api_key: ${KEY_SLOT}\n"),
], ids=["launch-dotenv", "own-slot", "slot-is-a-credential"])
def test_shared_pointer_whose_slot_the_child_does_not_inherit_keeps_nothing(
        tmp_path, monkeypatch, launch_dotenv, other_dotenv, launch_config):
    """The launch ``.env`` supplied the slot, the other profile sets its own, or the slot itself is dropped."""
    other = _two_homes(tmp_path, monkeypatch, launch_config, _SLOT_CONFIG)
    (tmp_path / ".hermes" / ".env").write_text(launch_dotenv, encoding="utf-8")
    (other / ".env").write_text(other_dotenv, encoding="utf-8")
    monkeypatch.setenv("KEY_SLOT", "CORP_CRED")
    monkeypatch.setenv("CORP_CRED", "launch")
    assert "CORP_CRED" not in strip_launch_profile_env(dict(os.environ), other)


def test_unreachable_config_backend_stops_no_child(tmp_path, monkeypatch):
    """``ConfigBackendUnavailable`` is a SystemExit. A target whose config cannot be fetched declares
    nothing, so the launch credential goes; a gateway start does not ask for that config."""
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_store import ConfigStore

    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n", "model: {}\n")
    monkeypatch.setenv("CORP_CRED", "launch")
    real, asked = ConfigStore.read, []

    def read(store, *args, **kwargs):
        if store.config_path.parent == other:
            asked.append(store)
            raise ConfigBackendUnavailable("plane down")
        return real(store, *args, **kwargs)

    monkeypatch.setattr(ConfigStore, "read", read)
    assert gateway_child_env(other)
    assert asked == []
    assert "CORP_CRED" not in strip_launch_profile_env(dict(os.environ), other)
    assert asked


@pytest.mark.parametrize("held_by", ["raw-cache", "last-good", "earlier-child"])
@pytest.mark.parametrize("failure", ["unparsable", "unavailable"])
def test_launch_config_that_fails_counts_as_this_process_last_read_it(tmp_path, monkeypatch, failure, held_by):
    """No good backup, but some earlier read in this process succeeded, not necessarily one for a child."""
    from hermes_cli import config as config_module, config_effective
    from hermes_cli.config_backend import ConfigBackendUnavailable
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_cli.config_store import ConfigStore

    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n", "model: {}\n")
    monkeypatch.setenv("CORP_CRED", "launch")
    config = tmp_path / ".hermes" / "config.yaml"
    if held_by == "earlier-child":
        strip_launch_profile_env(dict(os.environ), other)
    else:
        load_user_config_effective(config, allow_backup=False)
    if held_by != "raw-cache":  # as after a config write
        config_module._RAW_CONFIG_CACHE.clear()
    if held_by != "last-good":
        config_effective._LAST_GOOD_USER_RAW.clear()
    if failure == "unparsable":
        config.write_text("providers: [unclosed\n", encoding="utf-8")
    else:
        def read(*args, **kwargs):
            raise ConfigBackendUnavailable("plane down")
        monkeypatch.setattr(ConfigStore, "read", read)
    assert "CORP_CRED" not in strip_launch_profile_env(dict(os.environ), other)


def test_unreadable_backup_directory_stops_no_child(tmp_path, monkeypatch):
    """The backups count as absent then; what the process read before still applies."""
    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n", "model: {}\n")
    monkeypatch.setenv("CORP_CRED", "launch")
    strip_launch_profile_env(dict(os.environ), other)
    (tmp_path / ".hermes" / "config.yaml").write_text("providers: [unclosed\n", encoding="utf-8")
    backups = tmp_path / ".hermes" / "backups" / "config"
    backups.mkdir(parents=True, exist_ok=True)
    real = Path.iterdir

    def iterdir(path):
        if path == backups:
            raise PermissionError(13, "denied", str(path))
        return real(path)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert "CORP_CRED" not in strip_launch_profile_env(dict(os.environ), other)


@pytest.mark.parametrize("launch_ref, other_ref", [
    ("${KEY_SLOT}", "${env:KEY_SLOT}"), ("${env:KEY_SLOT}", "${KEY_SLOT}"), ("${KEY_SLOT}", "${ KEY_SLOT }"),
    ("${KEY_SLOT}", "${env: KEY_SLOT}")])
def test_shared_pointer_counts_in_every_spelling(tmp_path, monkeypatch, launch_ref, other_ref):
    config = "providers:\n  corp:\n    api_key_env: \"CORP_%s\"\n"
    other = _two_homes(tmp_path, monkeypatch, config % launch_ref, config % other_ref)
    monkeypatch.setenv("KEY_SLOT", "CRED")
    monkeypatch.setenv("CORP_CRED", "container")
    assert strip_launch_profile_env(dict(os.environ), other).get("CORP_CRED") == "container"


@pytest.mark.parametrize("slot, changed, shared", [
    ("KEY_SLOT", {"KEY_SLOT": "OTHER_CRED"}, True),
    ("DISCORD_ALLOWED_CHANNELS", {}, True),
    ("USER", {"USER": "someone"}, False),
], ids=["callers-own-base", "slot-is-a-gate", "process-wide-name"])
def test_pointer_is_read_from_the_childs_environment(tmp_path, monkeypatch, slot, changed, shared):
    """The slot names CORP_CRED only in this process: the child gets another value, or no slot at all."""
    pointer = "providers:\n  corp:\n    api_key_env: ${" + slot + "}\n"
    launch = pointer if shared else "providers:\n  corp:\n    api_key_env: CORP_CRED\n"
    other = _two_homes(tmp_path, monkeypatch, launch, pointer)
    monkeypatch.setenv(slot, "CORP_CRED")
    monkeypatch.setenv("CORP_CRED", "launch")
    monkeypatch.setenv("OTHER_CRED", "kept")
    env = strip_launch_profile_env({**os.environ, **changed}, other)
    assert "CORP_CRED" not in env
    assert env.get("OTHER_CRED") == "kept"


def test_key_the_administrators_dotenv_supplies_stays(tmp_path, monkeypatch):
    from hermes_cli import env_loader

    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: ORG_CRED\n", "model: {}\n")
    monkeypatch.setattr(env_loader, "managed_dotenv_keys", lambda: {"ORG_CRED"})
    monkeypatch.setenv("ORG_CRED", "policy")
    assert strip_launch_profile_env(dict(os.environ), other).get("ORG_CRED") == "policy"


@pytest.mark.parametrize("shared", [True, False])
def test_pointer_reads_a_process_wide_name_the_administrator_sets(tmp_path, monkeypatch, shared):
    """The child keeps that name, so it counts for the target's pointer too."""
    from hermes_cli import env_loader

    pointer = "providers:\n  corp:\n    api_key_env: ${USER}_CRED\n"
    literal = "  same:\n    api_key_env: SHARED_CRED\n"
    other = _two_homes(tmp_path, monkeypatch, pointer + literal if shared else "providers:\n" + literal, pointer)
    monkeypatch.setattr(env_loader, "managed_dotenv_keys", lambda: {"USER"})
    monkeypatch.setenv("USER", "SHARED")
    monkeypatch.setenv("SHARED_CRED", "container")
    assert strip_launch_profile_env(dict(os.environ), other).get("SHARED_CRED") == "container"


def test_bridged_slot_the_child_loses_keeps_no_key(tmp_path, monkeypatch):
    from gateway.bridged_env import BRIDGED_ENV_MARKER_PREFIX, bridged_env_digest

    other = _two_homes(tmp_path, monkeypatch, _SLOT_CONFIG, _SLOT_CONFIG)
    monkeypatch.setenv("KEY_SLOT", "CORP_CRED")
    monkeypatch.setenv(BRIDGED_ENV_MARKER_PREFIX + "KEY_SLOT", bridged_env_digest("CORP_CRED"))
    monkeypatch.setenv("CORP_CRED", "launch")
    assert not {"KEY_SLOT", "CORP_CRED"} & set(strip_launch_profile_env(dict(os.environ), other))


_HELD_MODULE_CHILD = """
import importlib, json, sys
import hermes_cli.config
module, name, other = sys.argv[1:]
del sys.modules["hermes_cli.home_layout"]  # the older config module did not load it
delattr(importlib.import_module(module), name)
from terminal_backends.local import gateway_child_env, served_profile_child_env
worker = served_profile_child_env(target_home=other, inherit_credentials=True)
print(json.dumps([env.get("OPERATOR_DATA") for env in (worker, gateway_child_env(other))]))
"""


@pytest.mark.parametrize("module, name", [
    ("hermes_cli.config_home", "MANAGED_REQUIRED_SUBDIRS"), ("hermes_cli.home_data_layout", "PROXY_TOKEN_FILE")])
def test_process_holding_modules_from_before_an_update_still_builds_children(tmp_path, monkeypatch, module, name):
    """An update replaced the checkout under a running process: a module it loaded earlier lacks a name the
    launch-config rule imports. Children start without the rule, as before it existed."""
    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n", "model: {}\n")
    done = subprocess.run(
        [sys.executable, "-c", _HELD_MODULE_CHILD, module, name, str(other)], cwd=Path(__file__).parents[2],
        env={**os.environ, "OPERATOR_DATA": "kept", "CORP_CRED": "launch"},
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == ["kept", "kept"]


def test_held_config_reader_with_an_older_signature_stops_no_child(tmp_path, monkeypatch):
    from hermes_cli import config

    other = _two_homes(tmp_path, monkeypatch, "providers:\n  corp:\n    api_key_env: CORP_CRED\n", "model: {}\n")
    monkeypatch.setenv("CORP_CRED", "launch")
    monkeypatch.setenv("OPERATOR_DATA", "kept")
    real = config._read_raw_config_impl
    monkeypatch.setattr(config, "_read_raw_config_impl",
                        lambda *, want_deepcopy, warn=True: real(want_deepcopy=want_deepcopy, warn=warn))
    assert strip_launch_profile_env(dict(os.environ), other).get("OPERATOR_DATA") == "kept"
