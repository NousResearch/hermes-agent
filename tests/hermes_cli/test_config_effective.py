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
from hermes_cli.config_effective import load_root_config, load_user_config_effective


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
    config_effective._RAW_RECOVERED.clear()
    config_effective._MANAGED_READ_WARNED.clear()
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


@pytest.mark.parametrize("error", [OSError(5, "Input/output error"), PermissionError(13, "Permission denied")])
def test_a_momentary_managed_read_error_is_not_remembered(homes, monkeypatch, caplog, error):
    """One failed read of the managed file drops the administrator's values from that read only, also when
    it was refused for a moment (a Windows sharing hold)."""
    from hermes_cli import managed_scope

    home, managed = homes
    _write(home / "config.yaml", USER_YAML)
    _write(managed / "config.yaml", MANAGED_YAML)

    def unreadable(path):
        raise type(error)(*error.args, str(path))
    with monkeypatch.context() as failing:
        failing.setattr(managed_scope, "_parse_managed_config", unreadable)
        for _ in range(2):
            assert load_user_config_effective()["display"]["skin"] == "user-skin"
        assert caplog.text.count("NOT being applied") == 1
    assert load_user_config_effective()["display"]["skin"] == "managed-skin"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root reads a mode-000 file")
@pytest.mark.skipif(os.name == "nt", reason="chmod does not refuse a read on Windows")
def test_a_lasting_refusal_of_the_managed_file_is_remembered(homes, monkeypatch, caplog):
    """A managed file this user may not read costs one attempt and one log line, not one per load."""
    from hermes_cli import managed_scope

    home, managed = homes
    _write(home / "config.yaml", USER_YAML)
    _write(managed / "config.yaml", MANAGED_YAML)
    parse, attempts = managed_scope._parse_managed_config, []
    monkeypatch.setattr(managed_scope, "_parse_managed_config", lambda path: attempts.append(path) or parse(path))
    (managed / "config.yaml").chmod(0)
    for _ in range(3):
        assert load_user_config_effective()["display"]["skin"] == "user-skin"
    assert len(attempts) == 1
    assert caplog.text.count("NOT being applied") == 1
    (managed / "config.yaml").chmod(0o600)
    assert load_user_config_effective()["display"]["skin"] == "managed-skin"


@pytest.mark.parametrize("name, is_dir_raises", [("config.yaml", False), ("", False), ("", True)],
                         ids=["file", "directory", "directory before Python 3.14"])
def test_one_failed_look_at_the_managed_scope_is_not_remembered(homes, monkeypatch, name, is_dir_raises):
    """Whichever of a read's looks at the managed file or its directory fails, the next read has the
    administrator's values."""
    home, managed = homes
    stat, is_dir, looks, failed = Path.stat, Path.is_dir, [], 0

    def one_failed_is_dir(self, *args, **kwargs):  # Python 3.14 answers False, without calling Path.stat
        try:
            return one_failure(self) is not None and is_dir(self, *args, **kwargs)
        except OSError:
            if is_dir_raises:
                raise
            return False
    load_user_config_effective()  # the first load for a home also looks at the scope to choose the config backend

    def one_failure(self, *args, **kwargs):
        if self == managed / name:
            looks.append(self)
            if len(looks) == failed + 1:
                raise OSError(5, "Input/output error")
        return stat(self, *args, **kwargs)
    while True:
        _write(home / "config.yaml", USER_YAML)
        _write(managed / "config.yaml", MANAGED_YAML)
        looks.clear()
        with monkeypatch.context() as failing:
            failing.setattr(Path, "stat", one_failure)
            failing.setattr(Path, "is_dir", one_failed_is_dir)
            load_user_config_effective()
        if len(looks) <= failed:  # nothing failed this time: every look has had its turn
            break
        failed += 1
        assert load_user_config_effective()["display"]["skin"] == "managed-skin", f"look {failed} failed"
    assert failed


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


def test_backup_false_does_not_suppress_good_backup_after_env_change(homes, monkeypatch):
    """An env-var change misses ``_EFFECTIVE_CACHE``; ``backup=False`` must not poison ``_RAW_CONFIG_CACHE``."""
    home, _ = homes
    _write(home / "config.yaml", USER_YAML)

    assert load_user_config_effective(home / "config.yaml", backup=False)["model"]["api_key"] == "user-secret"
    assert not (home / "backups").exists()

    monkeypatch.setenv("FIXTURE_USER_KEY", "rotated-secret")
    assert load_user_config_effective(home / "config.yaml")["model"]["api_key"] == "rotated-secret"
    assert list((home / "backups" / "config").glob("config.yaml.good.*"))


def test_good_backup_runs_once_per_file_version_and_never_for_backup_false(homes, monkeypatch):
    """``backup_config`` runs once per changed active-home file — not on cached reads, env changes, or ``backup=False``."""
    from hermes_cli import config_backups

    calls: list[tuple[Path, str]] = []
    real_backup = config_backups.backup_config

    def _spy(path, reason, **kwargs):
        calls.append((Path(path), reason))
        return real_backup(path, reason, **kwargs)

    monkeypatch.setattr(config_backups, "backup_config", _spy)
    home, _ = homes
    cfg_path = home / "config.yaml"
    _write(cfg_path, USER_YAML)

    # Read-only read writes nothing and leaves caches unpopulated.
    load_user_config_effective(cfg_path, backup=False)
    assert calls == [] and not (home / "backups").exists()

    # First default read backs up once; repeated reads and env rotations do not re-run backup_config.
    load_user_config_effective(cfg_path)
    assert calls == [(cfg_path, "good")]
    assert list((home / "backups" / "config").glob("config.yaml.good.*"))

    load_user_config_effective(cfg_path)
    load_user_config_effective(cfg_path, backup=False)
    monkeypatch.setenv("FIXTURE_USER_KEY", "rotated-secret")
    assert load_user_config_effective(cfg_path)["model"]["api_key"] == "rotated-secret"
    assert len(calls) == 1

    # Editing config.yaml starts a new file version: backup=False still skips, next default backs up once.
    cfg_path.write_text(textwrap.dedent(USER_YAML) + "\nextra_key: changed\n", encoding="utf-8")
    assert load_user_config_effective(cfg_path, backup=False)["extra_key"] == "changed"
    assert len(calls) == 1

    assert load_user_config_effective(cfg_path)["extra_key"] == "changed"
    assert len(calls) == 2


def test_backup_false_then_fail_closed_on_non_mapping_root_raises_without_backup(homes, monkeypatch):
    """A non-mapping YAML root read with ``backup=False`` must not cause a later ``fail_closed=True`` read to back it up."""
    home, managed = homes
    cfg_path = home / "config.yaml"
    _write(cfg_path, "- a\n- b\n")
    _write(managed / "config.yaml", MANAGED_YAML)

    assert load_user_config_effective(cfg_path, fail_closed=False, backup=False)["display"]["skin"] == "managed-skin"
    assert not (home / "backups").exists()

    monkeypatch.setenv("FIXTURE_MANAGED_URL", "https://rotated.example")
    with pytest.raises(TypeError, match="not a mapping"):
        load_user_config_effective(cfg_path, fail_closed=True, backup=True)
    assert not (home / "backups").exists()


def test_a_warm_hit_does_not_wait_for_the_config_lock(homes):
    """Regression for #142145: an unchanged, already cached file is served without taking
    ``_CONFIG_LOCK``, so it never waits behind another profile's rebuild or a ``save_config``."""
    import threading

    import hermes_cli.config as cfg

    home, _ = homes
    cfg_path = home / "config.yaml"
    _write(cfg_path, USER_YAML)
    warm = load_user_config_effective(cfg_path)
    served: list = []
    with cfg._CONFIG_LOCK:  # held by this thread for the whole read; the reader is another thread
        reader = threading.Thread(target=lambda: served.append(load_user_config_effective(cfg_path)), daemon=True)
        reader.start()
        reader.join(timeout=10)
        assert not reader.is_alive(), "a warm effective-config hit waited for _CONFIG_LOCK"
    assert served == [warm]
    served[0]["display"]["skin"] = "mutated-by-caller"
    assert load_user_config_effective(cfg_path) == warm


def test_a_strict_read_rechecks_a_root_a_lenient_read_cached(homes):
    """A lenient read caches a non-mapping root as ``{}``; the lock-free hit must not hand that
    to a ``fail_closed`` caller, which still gets the root error."""
    home, _ = homes
    cfg_path = home / "config.yaml"
    _write(cfg_path, "- a\n- b\n")
    assert load_user_config_effective(cfg_path) == {}
    with pytest.raises(TypeError, match="not a mapping"):
        load_user_config_effective(cfg_path, fail_closed=True)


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


def test_raw_last_good_prefers_newest_raw_parse_over_older_effective_copy(homes):
    """Effective load at v1 -> edit to v2 -> raw-only read -> torn write must recover v2 from the
    raw cache even though ``_LAST_GOOD_USER_RAW`` still holds v1."""
    from hermes_cli.config_effective import load_user_config_raw_last_good

    home, _ = homes
    cfg_path = home / "config.yaml"
    cfg_path.write_text("skills:\n  disabled: [v1]\n", encoding="utf-8")
    assert load_user_config_effective(cfg_path)["skills"]["disabled"] == ["v1"]

    cfg_path.write_text("skills:\n  disabled: [v2, v2b]\n", encoding="utf-8")
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["v2", "v2b"]

    cfg_path.write_text("skills:\n  disabled: [broken\n", encoding="utf-8")
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["v2", "v2b"]


def test_effective_raw_cache_hit_refreshes_last_good_after_raw_slot_eviction(homes):
    """An effective hit on a newer raw-cache entry must overwrite ``_LAST_GOOD_USER_RAW`` so
    recovery still returns v2 if ``save_config`` later pops ``_RAW_CONFIG_CACHE``."""
    import hermes_cli.config as cfg
    from hermes_cli.config_effective import load_user_config_raw_last_good

    home, _ = homes
    cfg_path = home / "config.yaml"
    cfg_path.write_text("skills:\n  disabled: [v1]\n", encoding="utf-8")
    assert load_user_config_effective(cfg_path)["skills"]["disabled"] == ["v1"]

    cfg_path.write_text("skills:\n  disabled: [v2, v2b]\n", encoding="utf-8")
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["v2", "v2b"]
    assert load_user_config_effective(cfg_path)["skills"]["disabled"] == ["v2", "v2b"]

    cfg._RAW_CONFIG_CACHE.pop(str(cfg_path), None)
    cfg_path.write_text("skills:\n  disabled: [broken\n", encoding="utf-8")
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["v2", "v2b"]


def test_raw_last_good_does_not_pin_stale_recovery_when_file_heals_mid_recovery(homes, monkeypatch):
    """If the writer finishes fixing config.yaml between a failed parse and storing the recovery
    cache slot, the recovery entry must stay keyed on the failed pre-read signature so the next
    read sees the fixed file immediately."""
    from hermes_cli import config_effective
    from hermes_cli.config_effective import load_user_config_raw_last_good

    home, _ = homes
    cfg_path = home / "config.yaml"
    cfg_path.write_text("skills:\n  disabled: [old]\n", encoding="utf-8")
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["old"]

    cfg_path.write_text("skills:\n  disabled: [torn\n", encoding="utf-8")
    real_recover = config_effective._recover_user_raw
    healed = False

    def recover_while_writer_finishes(*args, **kwargs):
        nonlocal healed
        out = real_recover(*args, **kwargs)
        if not healed:
            healed = True
            cfg_path.write_text("skills:\n  disabled: [new, edited]\n", encoding="utf-8")
        return out

    monkeypatch.setattr(config_effective, "_recover_user_raw", recover_while_writer_finishes)
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["old"]
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["new", "edited"]


def test_raw_last_good_caches_parse_failure_recovery_until_file_changes(homes, monkeypatch):
    """Repeated raw-last-good reads of an unchanged broken config.yaml must recover once, not
    re-parse the broken file and re-glob good backups on every call."""
    import hermes_cli.config as cfg
    from hermes_cli import config_backups, config_effective
    from hermes_cli.config_effective import load_user_config_raw_last_good

    home, _ = homes
    cfg_path = home / "config.yaml"
    cfg_path.write_text("skills:\n  disabled: [airtable]\n", encoding="utf-8")
    cfg.load_config()  # creates backups/config/*.good

    # Simulate a fresh process (no in-process last-good caches) with a torn config.yaml.
    _reset_caches()
    cfg_path.write_text("skills:\n  disabled: [airtable,\n", encoding="utf-8")

    backup_reads = 0
    real_load_backup = config_backups.load_newest_good_backup

    def counting_backup(path):
        nonlocal backup_reads
        backup_reads += 1
        return real_load_backup(path)

    monkeypatch.setattr(config_backups, "load_newest_good_backup", counting_backup)
    for _ in range(10):
        assert load_user_config_raw_last_good()["skills"]["disabled"] == ["airtable"]
    assert backup_reads == 1

    # Fixing the file invalidates the recovery slot and serves the new contents.
    cfg_path.write_text("skills:\n  disabled: [notion]\n", encoding="utf-8")
    assert load_user_config_raw_last_good()["skills"]["disabled"] == ["notion"]
    assert str(cfg_path) not in config_effective._RAW_RECOVERED


def test_raw_last_good_warns_defaults_once_when_no_last_good_exists(homes, capsys):
    """A first-ever corrupt config.yaml with no in-process parse and no backup returns ``{}`` and
    warns once with default-settings wording."""
    from hermes_cli.config_effective import load_user_config_raw_last_good

    home, _ = homes
    (home / "config.yaml").write_text("skills:\n  disabled: [broken\n", encoding="utf-8")

    assert load_user_config_raw_last_good() == {}
    assert load_user_config_raw_last_good() == {}
    err = capsys.readouterr().err
    assert "default settings" in err
    assert err.count("⚠️  hermes config:") == 1
