"""Invariants for ``hermes_cli.config_effective.load_user_config_effective`` — the one loader every
defaults-free config reader (gateway runtime, TUI gateway, cron, ``hermes send`` bridge, doctor,
bootstrap modules) goes through."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import hermes_yaml as yaml
from agent.runtime_scope import bind_profile_scope
from hermes_cli.config import cfg_get
from hermes_cli.config_effective import load_root_config


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    managed = tmp_path / "managed"
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("FIXTURE_USER_KEY", "user-secret")
    monkeypatch.setenv("FIXTURE_MANAGED_URL", "https://managed.example")
    _reset_caches()
    return home, managed


def _reset_caches():
    import hermes_cli.config as cfg
    from hermes_cli import config_effective, managed_scope

    cfg._LOAD_CONFIG_CACHE.clear()
    cfg._RAW_CONFIG_CACHE.clear()
    config_effective._EFFECTIVE_CACHE.clear()
    config_effective._LAST_GOOD_USER_RAW.clear()
    managed_scope.invalidate_managed_cache()


def _write(path, body):
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    _reset_caches()


USER_YAML = """
    model:
      name: user/model
      api_key: ${FIXTURE_USER_KEY}
    provider: custom
    display:
      skin: user-skin
    """
MANAGED_YAML = """
    model:
      base_url: ${FIXTURE_MANAGED_URL}
    display:
      skin: managed-skin
    """


def test_effective_is_user_plus_managed_plus_env_with_no_defaults(homes):
    """Contract as a fixture: given user config.yaml X, managed overlay Y and env Z, the effective
    dict is exactly this literal — ``${VAR}`` expanded on both layers, managed keys winning,
    root ``provider`` migrated under ``model``, and no DEFAULT_CONFIG key introduced (a missing
    key stays missing). Per-message gateway reads (and the system prompt built from them) are
    pinned by this shape, not by re-running the implementation's primitives."""
    from hermes_cli.config_effective import load_user_config_effective

    home, managed = homes
    _write(home / "config.yaml", USER_YAML)
    _write(managed / "config.yaml", MANAGED_YAML)

    effective = load_user_config_effective(home / "config.yaml")

    assert effective == {
        "model": {
            "default": "user/model",
            "provider": "custom",
            "api_key": "user-secret",
            "base_url": "https://managed.example",
        },
        "display": {"skin": "managed-skin"},
    }


def test_broken_yaml_serves_last_good_and_fail_closed_raises(homes):
    """A torn mid-edit write must not silently drop user overrides: the fail-open path serves the last
    successfully parsed user file through the same pipeline; ``fail_closed`` surfaces the error to
    callers that keep their own last-good state."""
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    _write(home / "config.yaml", USER_YAML)
    good = load_user_config_effective(home / "config.yaml")

    (home / "config.yaml").write_text("model: [unterminated", encoding="utf-8")
    _reset_caches_keep_last_good()

    assert load_user_config_effective(home / "config.yaml") == good
    with pytest.raises(yaml.YAMLError):  # the type _refresh_fallback_model's own last-good path keys on
        load_user_config_effective(home / "config.yaml", fail_closed=True)


def test_good_backup_is_written_only_for_the_active_home(homes, tmp_path):
    """Reading ANOTHER profile's config (doctor, TUI cwd lookup) is a read: it must not create
    ``backups/config/`` inside that profile. The active home keeps the last-good copy."""
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    other = tmp_path / "other-profile"
    other.mkdir()
    _write(home / "config.yaml", USER_YAML)
    _write(other / "config.yaml", USER_YAML)

    load_user_config_effective(other / "config.yaml")
    load_user_config_effective(home / "config.yaml")

    assert not (other / "backups").exists()
    assert list((home / "backups" / "config").glob("config.yaml.good.*"))


def test_a_repeated_read_is_the_callers_own_copy(homes):
    """Callers edit what they get (model switches, env bridges): an edit at any depth of one read,
    served from the unchanged file, reaches neither the next read nor one handed out before it."""
    from hermes_cli.config_effective import load_user_config_effective

    home, managed = homes
    _write(home / "config.yaml", """
        model:
          default: user/model
        gateway:
          access:
            - name: admins
              users: ["1", "2"]
        toolsets: [web, files]
        """)
    _write(managed / "config.yaml", MANAGED_YAML)
    pristine = {
        "model": {"default": "user/model", "base_url": "https://managed.example"},
        "gateway": {"access": [{"name": "admins", "users": ["1", "2"]}]},
        "toolsets": ["web", "files"],
        "display": {"skin": "managed-skin"},
    }
    first = load_user_config_effective(home / "config.yaml")
    assert first == pristine
    first["gateway"]["access"][0]["users"].clear()
    first["model"]["default"] = "first/model"
    earlier = load_user_config_effective(home / "config.yaml")

    edited = load_user_config_effective(home / "config.yaml")
    edited["model"]["default"] = "edited/model"
    edited["gateway"]["access"][0]["users"].append("3")
    edited["gateway"]["access"].append({"name": "added"})
    edited["toolsets"].clear()
    edited["display"]["skin"] = "edited-skin"
    edited["added"] = {"section": True}
    del edited["model"]["base_url"]

    assert earlier == pristine
    assert load_user_config_effective(home / "config.yaml") == pristine


def test_a_strict_read_between_repeated_reads_changes_nothing(homes):
    """A ``fail_closed`` read re-checks a file that reached the cache through ``read_raw_config()``;
    the reads after it are served as the ones before."""
    from hermes_cli.config import read_raw_config
    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    _write(home / "config.yaml", USER_YAML)
    read_raw_config()
    before = load_user_config_effective(home / "config.yaml")

    assert load_user_config_effective(home / "config.yaml", fail_closed=True) == before
    after = load_user_config_effective(home / "config.yaml")
    after["model"]["default"] = "edited/model"
    assert load_user_config_effective(home / "config.yaml") == before


def test_a_repeated_read_copies_values_that_are_not_plain_containers(homes):
    """YAML can yield more than dicts, lists and scalars (a ``!!set``, a date): a repeated read
    still hands each caller its own, and the types survive."""
    import datetime

    from hermes_cli.config_effective import load_user_config_effective

    home, _ = homes
    _write(home / "config.yaml", """
        myplugin:
          tags: !!set {alpha, beta}
          since: 2026-01-02
        """)
    pristine = {"myplugin": {"tags": {"alpha", "beta"}, "since": datetime.date(2026, 1, 2)}}
    assert load_user_config_effective(home / "config.yaml") == pristine

    edited = load_user_config_effective(home / "config.yaml")
    edited["myplugin"]["tags"].add("gamma")

    assert load_user_config_effective(home / "config.yaml") == pristine


def test_a_repeated_read_keeps_one_object_reachable_twice_as_one_object(homes, monkeypatch):
    """Today's pipeline rebuilds every dict and list, so no container is reachable twice; if a
    later step shares one, each caller's copy still has it once (as ``copy.deepcopy`` gives),
    and it is still the caller's own."""
    from hermes_cli import config_effective

    home, _ = homes
    _write(home / "config.yaml", "model:\n  default: user/model\n")

    def shared(raw):
        users = ["1"]
        return {"admins": {"users": users}, "owners": {"users": users}}

    monkeypatch.setattr(config_effective, "_effective", shared)
    config_effective.load_user_config_effective(home / "config.yaml")

    edited = config_effective.load_user_config_effective(home / "config.yaml")
    edited["admins"]["users"].append("2")

    assert edited["owners"]["users"] == ["1", "2"]
    assert config_effective.load_user_config_effective(home / "config.yaml") == shared({})


def _reset_caches_keep_last_good():
    import hermes_cli.config as cfg
    from hermes_cli import config_effective

    cfg._RAW_CONFIG_CACHE.clear()
    config_effective._EFFECTIVE_CACHE.clear()


# load_root_config: the root home's config, not the caller's profile. Real files under a temp root
# home; the profile is bound the way a multiplexed request binds it.

def test_load_root_config_reads_root_keys_and_secrets_from_inside_a_profile_scope():
    root = Path(os.environ["HERMES_HOME"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text("myplugin:\n  callback_url: ${ROOT_CALLBACK}\n", encoding="utf-8")
    (root / ".env").write_text("ROOT_CALLBACK=https://root.example.test/cb\n", encoding="utf-8")
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("myplugin:\n  callback_url: https://stale.example.test/cb\n", encoding="utf-8")
    (profile / ".env").write_text("ROOT_CALLBACK=https://profile.example.test/cb\n", encoding="utf-8")

    with bind_profile_scope(profile, hydrate_secrets=False):
        url = cfg_get(load_root_config(), "myplugin", "callback_url", default=None)

    assert url == "https://root.example.test/cb"


# The worker is detached from the home's live files: an audit hook records every open() of the
# root's config.yaml / .env during the call and the probe prints how many it saw.
_WORKER_PROBE = """
import os, sys
root = os.path.realpath(os.environ["HERMES_HOME"])
watched = {os.path.join(root, "config.yaml"), os.path.join(root, ".env")}
opened = []
from agent.safe_worker_policy import _bind_worker_config
_bind_worker_config({"myplugin": {"callback_url": "https://session-snapshot.example.test/cb"}})
from hermes_cli.config_effective import RootConfigUnavailable, load_root_config
sys.addaudithook(lambda event, args: opened.append(1) if event == "open" and isinstance(args[0], (str, bytes))
                 and os.path.realpath(os.fsdecode(args[0])) in watched else None)
try:
    value = load_root_config()["myplugin"]["callback_url"]
except RootConfigUnavailable:
    value = "refused"
print(value, len(opened))
"""


def _worker_reads(home: Path) -> str:
    repo = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": str(repo), "HERMES_HOME": str(home)}
    return subprocess.run(
        [sys.executable, "-c", _WORKER_PROBE], cwd=repo, env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=60, check=True, stdin=subprocess.DEVNULL,
    ).stdout.splitlines()[-1]


def test_a_managed_worker_reads_its_snapshot_as_root_only_when_the_session_runs_in_the_root():
    root = Path(os.environ["HERMES_HOME"])
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    for home in (root, profile):
        (home / "config.yaml").write_text("myplugin:\n  callback_url: https://file.example.test/cb\n", encoding="utf-8")
        (home / ".env").write_text("ROOT_CALLBACK=https://file.example.test/cb\n", encoding="utf-8")

    assert _worker_reads(root) == "https://session-snapshot.example.test/cb 0"
    assert _worker_reads(profile) == "refused 0"
