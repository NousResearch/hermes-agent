"""A profile's secret snapshot walks PROFILE_SECRET_PRECEDENCE: each name takes the highest layer's value,
and the snapshot says which layer that was."""
from pathlib import Path

import pytest

from agent import secret_scope
from hermes_cli import env_loader
from hermes_cli.secret_snapshot import (
    Layer, ProfileSecretSnapshot, build_profile_secret_snapshot, current_profile_secret_snapshot, prefer_profile_value)
from hermes_constants import hermes_home_key


@pytest.fixture
def home(tmp_path, monkeypatch):
    profile = tmp_path / "profile"
    managed = tmp_path / "managed"
    profile.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setattr("gateway.config_loader.bridged_allow_all_users", lambda: None)
    return profile


def _sources(monkeypatch, home: Path, values: dict[str, str], *, override: bool = True) -> None:
    monkeypatch.setitem(env_loader._SECRET_SOURCE_VALUES_BY_HOME, hermes_home_key(home), values)
    monkeypatch.setitem(env_loader._SECRET_SOURCE_RESTORE_BY_HOME, hermes_home_key(home), values if override else {})


def test_a_source_without_override_fills_only_a_gap_and_a_later_dotenv_edit_wins(home, monkeypatch):
    # Without override_existing the recorded value is what the name held at the load: the .env's.
    (home / ".env").write_text("KEY=edited\n")
    _sources(monkeypatch, home, {"KEY": "at-load", "ONLY_SOURCE": "s"}, override=False)

    snap = build_profile_secret_snapshot(home, process_home=False)

    assert (snap.values["KEY"], snap.provenance["KEY"]) == ("edited", Layer.PROFILE_DOTENV)
    assert (snap.values["ONLY_SOURCE"], snap.provenance["ONLY_SOURCE"]) == ("s", Layer.SOURCE_FILL)


def test_each_name_takes_the_highest_layer_and_records_it(home, monkeypatch):
    (home / ".env").write_text("ONLY_DOTENV=d\nSOURCED=d\nMANAGED=d\n")
    (home.parent / "managed" / ".env").write_text("MANAGED=m\n")
    _sources(monkeypatch, home, {"SOURCED": "s", "MANAGED": "s"})

    snap = build_profile_secret_snapshot(home, process_home=False, launch_env={"ONLY_LAUNCH": "l", "SOURCED": "l"})

    assert snap.as_env() == {"ONLY_LAUNCH": "l", "ONLY_DOTENV": "d", "SOURCED": "s", "MANAGED": "m"}
    assert dict(snap.provenance) == {
        "ONLY_LAUNCH": Layer.LAUNCH_ENV, "ONLY_DOTENV": Layer.PROFILE_DOTENV,
        "SOURCED": Layer.SECRET_SOURCES, "MANAGED": Layer.MANAGED_DOTENV,
    }


def test_the_allow_all_grant_is_the_own_profiles_and_fills_only_a_gap(home, monkeypatch):
    monkeypatch.setattr("gateway.config_loader.bridged_allow_all_users", lambda: "true")
    launch = {"GATEWAY_ALLOW_ALL_USERS": "launch"}

    own = build_profile_secret_snapshot(home, process_home=True, launch_env=launch)
    other = build_profile_secret_snapshot(home, process_home=False)
    (home / ".env").write_text("GATEWAY_ALLOW_ALL_USERS=false\n")
    set_in_file = build_profile_secret_snapshot(home, process_home=True)

    assert own.values["GATEWAY_ALLOW_ALL_USERS"] == "true"
    assert own.provenance["GATEWAY_ALLOW_ALL_USERS"] is Layer.ALLOW_ALL_BRIDGE
    assert "GATEWAY_ALLOW_ALL_USERS" not in other.values
    assert set_in_file.values["GATEWAY_ALLOW_ALL_USERS"] == "false"


def test_launch_only_names_stay_out_and_globals_come_only_from_the_profiles_own_file(home, monkeypatch):
    (home / ".env").write_text("HERMES_HOME=/elsewhere\nTERMINAL_ENV=docker\nKEEP=v\n")
    (home.parent / "managed" / ".env").write_text("HERMES_HOME=/managed\nTERMINAL_CWD=/managed\n")
    _sources(monkeypatch, home, {"HERMES_HOME": "/source", "TERMINAL_TIMEOUT": "9"})

    assert build_profile_secret_snapshot(home, process_home=False).as_env() == {"TERMINAL_ENV": "docker", "KEEP": "v"}


def test_templates_resolve_per_owner_and_a_sourced_value_is_not_expanded(home, monkeypatch):
    monkeypatch.setenv("SHELLVAR", "sv")
    monkeypatch.setenv("OPENAI_API_KEY", "launch-key")
    (home / ".env").write_text(
        "TPL=${SHELLVAR}-x\nCHAIN=${TPL}/y\nDEFAULTED=${OPENAI_API_KEY:-d}\nUNSET=${NOPE_UNSET}\nQUOTED='${SHELLVAR}'\n"
        "REPLACED=${SHELLVAR}\nSAME=${SHELLVAR}\n")
    (home.parent / "managed" / ".env").write_text("FROM_MANAGED=${TPL}-m\n")
    # A source's value is used as given, even when it reads like the file's template.
    _sources(monkeypatch, home, {"REPLACED": "from-vault", "SAME": "${SHELLVAR}"})

    own_snap = build_profile_secret_snapshot(home, process_home=True)
    own = own_snap.values
    other = build_profile_secret_snapshot(home, process_home=False).values

    # Single quotes don't stop the load's expansion either.
    assert (own["TPL"], own["CHAIN"], own["UNSET"], own["QUOTED"]) == ("sv-x", "sv-x/y", "", "sv")
    assert own["FROM_MANAGED"] == "sv-x-m"
    assert (own["REPLACED"], own["SAME"]) == ("from-vault", "${SHELLVAR}")
    assert own_snap.provenance["SAME"] is Layer.SECRET_SOURCES
    assert own["DEFAULTED"] == "launch-key"
    assert other["DEFAULTED"] == "d"


def test_a_profile_template_the_managed_layer_also_sets_reads_the_managed_value(home):
    # PATH is process-global, so the managed layer leaves it out of the scope; the profile's template still
    # resolves as the load publishes it, managed over the profile's own.
    (home / ".env").write_text("PATH=${NOPE_UNSET:-/user}\n")
    (home.parent / "managed" / ".env").write_text("PATH=/managed\n")

    snap = build_profile_secret_snapshot(home, process_home=False)

    assert snap.values["PATH"] == "/managed"
    assert snap.provenance["PATH"] is Layer.PROFILE_DOTENV


def test_a_profile_template_reads_a_managed_file_the_managed_layer_could_not_parse(home):
    (home / ".env").write_text("K=${NOPE_UNSET:-user}\n")
    (home.parent / "managed" / ".env").write_bytes(b"K=m\xe9\n")

    snap = build_profile_secret_snapshot(home, process_home=False)

    assert (snap.values["K"], snap.provenance["K"]) == ("m\xe9", Layer.PROFILE_DOTENV)


def test_reordering_the_declared_list_alone_reorders_the_winner(home, monkeypatch):
    from hermes_cli import secret_snapshot

    (home / ".env").write_text("K=${NOPE_UNSET:-profile}\n")
    (home.parent / "managed" / ".env").write_text("K=managed\n")
    monkeypatch.setattr(secret_snapshot, "PROFILE_SECRET_PRECEDENCE", (
        Layer.LAUNCH_ENV, Layer.ALLOW_ALL_BRIDGE, Layer.SECRET_SOURCES, Layer.MANAGED_DOTENV, Layer.PROFILE_DOTENV))

    snap = build_profile_secret_snapshot(home, process_home=False)

    assert (snap.values["K"], snap.provenance["K"]) == ("profile", Layer.PROFILE_DOTENV)


def test_the_snapshot_is_read_only_and_as_env_is_a_copy(home):
    source = {"K": "v"}
    built = ProfileSecretSnapshot(home, source, {"K": Layer.PROFILE_DOTENV})
    source["K"] = "changed"
    assert built.values["K"] == "v"

    (home / ".env").write_text("K=v\n")
    snap = build_profile_secret_snapshot(home, process_home=False)

    with pytest.raises(TypeError):
        snap.values["K"] = "changed"  # type: ignore[index]
    env = snap.as_env()
    env["K"] = "changed"
    assert snap.values["K"] == "v"


def test_the_scope_is_the_snapshots_env(home, monkeypatch):
    (home / ".env").write_text("A=1\nB=${A}2\n")
    (home.parent / "managed" / ".env").write_text("C=3\n")
    _sources(monkeypatch, home, {"D": "4"})

    assert secret_scope.build_profile_secret_scope(home, process_home=False) == \
        build_profile_secret_snapshot(home, process_home=False).as_env() == {"A": "1", "B": "12", "C": "3", "D": "4"}


def test_a_snapshots_repr_names_no_secret(home):
    snap = ProfileSecretSnapshot(home, {"K": "sk-secret"}, {"K": Layer.PROFILE_DOTENV})

    assert "sk-secret" not in repr(snap)


def test_prefer_profile_value_falls_back_and_lets_a_set_env_resolve_an_op_reference():
    env = {"K": "from-env", "REF": "resolved"}.get

    assert prefer_profile_value("K", {"K": "own"}, env) == "own"
    assert prefer_profile_value("K", {"K": ""}, env) == "from-env"
    assert prefer_profile_value("REF", {"REF": "op://Vault/Item/field"}, env) == "resolved"
    assert prefer_profile_value("NONE", {"NONE": "op://Vault/Item/field"}, env) == "op://Vault/Item/field"


def test_the_provider_key_readers_read_the_current_profiles_snapshot(home, monkeypatch):
    from agent.credential_pool import get_env_prefer_dotenv
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("SHELLVAR", "sv")
    monkeypatch.setenv("SHELL_ONLY", "shell")
    (home / ".env").write_text("TPL=${SHELLVAR}-x\nMANAGED_WINS=user\nOVERRIDDEN=user\n")
    (home.parent / "managed" / ".env").write_text("MANAGED_WINS=managed\n")
    _sources(monkeypatch, home, {"OVERRIDDEN": "vault"})

    for read in (get_env_value_prefer_dotenv, get_env_prefer_dotenv):
        assert [read(k) for k in ("TPL", "MANAGED_WINS", "OVERRIDDEN", "SHELL_ONLY")] == \
            ["sv-x", "managed", "vault", "shell"]
    (home / ".env").write_text("TPL=${SHELLVAR}-edited\nMANAGED_WINS=user\nOVERRIDDEN=user\n")
    monkeypatch.setenv("SHELLVAR", "sv2")
    assert current_profile_secret_snapshot().values["TPL"] == "sv2-edited"


def test_multiplexed_with_no_scope_bound_the_readers_lend_no_source_or_managed_value(home, monkeypatch):
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("OWN=user\n")
    (home.parent / "managed" / ".env").write_text("OWN=managed\nPOLICY=managed\n")
    _sources(monkeypatch, home, {"VAULT_ONLY": "vault"})
    token = secret_scope.set_multiplex_context(True)
    try:
        snap = current_profile_secret_snapshot()
    finally:
        secret_scope._MULTIPLEX_CONTEXT.reset(token)

    assert snap.as_env() == {"OWN": "user"}
    assert get_env_value_prefer_dotenv("OWN") == "managed"  # not multiplexed: the whole snapshot


def test_a_home_run_elsewhere_lends_no_source_value(home, monkeypatch):
    _sources(monkeypatch, home, {"VAULT": "vault"})
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.home_runs_elsewhere", lambda _home: True)

    assert "VAULT" not in build_profile_secret_snapshot(home, process_home=False).values


def test_a_source_fills_a_name_the_dotenv_leaves_empty(home, monkeypatch):
    (home / ".env").write_text("EMPTY=\nSET=dotenv\n")
    _sources(monkeypatch, home, {"EMPTY": "vault", "SET": "dotenv"}, override=False)

    snap = build_profile_secret_snapshot(home, process_home=False)

    assert (snap.values["EMPTY"], snap.values["SET"]) == ("vault", "dotenv")


def test_the_snapshot_follows_what_its_templates_resolve_against(home, monkeypatch):
    from hermes_cli import env_loader as loader

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("REF", "live")
    (home / ".env").write_text("K=${REF}\n")
    assert current_profile_secret_snapshot().values["K"] == "live"
    # The load published REF: templates now resolve against the value it had before.
    monkeypatch.setitem(loader._DOTENV_PUBLISHED, "REF", ("old", "live", 1))

    assert current_profile_secret_snapshot().values["K"] == "old"


def test_a_routed_profiles_file_sets_no_process_global_name_for_the_readers(home, monkeypatch):
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("TERMINAL_VERCEL_RUNTIME", "process-value")
    (home / ".env").write_text("TERMINAL_VERCEL_RUNTIME=profile-value\nOWN=profile\n")
    monkeypatch.setattr("hermes_cli.secret_snapshot._owns", lambda _home, _process_home: False)
    token = secret_scope.set_secret_scope({}, profile_home=str(home))  # a bound scope stamped for another home
    try:
        read = [get_env_value_prefer_dotenv(k) for k in ("TERMINAL_VERCEL_RUNTIME", "OWN")]
    finally:
        secret_scope.reset_secret_scope(token)

    assert read == ["process-value", "profile"]


def test_a_source_fills_a_name_whose_template_expands_empty(home, monkeypatch):
    (home / ".env").write_text("T=${UNSET_FOR_TEST}\n")
    _sources(monkeypatch, home, {"T": "vault"}, override=False)

    assert build_profile_secret_snapshot(home, process_home=False).values["T"] == "vault"


def test_a_blank_value_reads_as_unset():
    assert prefer_profile_value("K", {"K": "   "}, {"K": "from-env"}.get) == "from-env"


def test_a_source_value_holds_authority_only_where_both_records_agree(home, monkeypatch):
    # A read racing a refresh: the restore record is already the new one, the values record still the old.
    (home / ".env").write_text("K=dotenv\n")
    monkeypatch.setitem(env_loader._SECRET_SOURCE_VALUES_BY_HOME, hermes_home_key(home), {"K": "old-fill"})
    monkeypatch.setitem(env_loader._SECRET_SOURCE_RESTORE_BY_HOME, hermes_home_key(home), {"K": "new-override"})

    assert build_profile_secret_snapshot(home, process_home=False).values["K"] == "dotenv"


def test_the_readers_follow_an_earlier_assignment_of_a_name_assigned_twice(home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("REF=old\nOPENAI_API_KEY=${REF}\nREF=final\n")
    assert current_profile_secret_snapshot().values["OPENAI_API_KEY"] == "old"
    (home / ".env").write_text("REF=new\nOPENAI_API_KEY=${REF}\nREF=final\n")

    assert current_profile_secret_snapshot().values["OPENAI_API_KEY"] == "new"


def test_a_credential_is_read_as_the_load_leaves_it_without_copy_paste_non_ascii(home):
    (home.parent / "managed" / ".env").write_text("MANAGED_API_KEY=sk-ab\u200bcd\nLABEL=caf\u00e9\n", encoding="utf-8")

    snap = build_profile_secret_snapshot(home, process_home=False)

    assert (snap.values["MANAGED_API_KEY"], snap.values["LABEL"]) == ("sk-abcd", "caf\u00e9")


def test_the_reader_still_notes_the_profiles_redaction_policy(home, monkeypatch):
    import agent.redact
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("HERMES_REDACT_SECRETS=true\n")
    noted = []
    monkeypatch.setattr(agent.redact, "note_env_policy", lambda key, raw: noted.append(raw))

    get_env_value_prefer_dotenv("ANY_KEY")

    assert noted == ["true"]


def test_a_home_run_elsewhere_has_its_file_left_unread(home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("K=v\n")
    (home.parent / "managed" / ".env").write_text("M=${HOME}\n")
    monkeypatch.setattr("hermes_cli.profiles_run_elsewhere.home_runs_elsewhere", lambda _home: True)
    opened = []
    real = Path.open
    monkeypatch.setattr(Path, "open", lambda self, *a, **k: opened.append(self) or real(self, *a, **k))

    current_profile_secret_snapshot()

    assert home / ".env" not in opened


def test_a_source_fills_a_credential_the_load_cleans_to_empty(home, monkeypatch):
    (home / ".env").write_text("X_API_KEY=\u200b\n", encoding="utf-8")
    _sources(monkeypatch, home, {"X_API_KEY": "vault"}, override=False)

    assert build_profile_secret_snapshot(home, process_home=False).values["X_API_KEY"] == "vault"


def test_the_managed_env_wins_a_process_global_name_for_the_process_own_home(home, monkeypatch):
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / ".env").write_text("TERMINAL_VERCEL_RUNTIME=user\n")
    (home.parent / "managed" / ".env").write_text("TERMINAL_VERCEL_RUNTIME=managed\n")

    assert get_env_value_prefer_dotenv("TERMINAL_VERCEL_RUNTIME") == "managed"


def test_a_foreign_home_override_takes_a_process_global_name_from_the_process(home, monkeypatch):
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_VERCEL_RUNTIME", "live")
    (home.parent / "managed" / ".env").write_text("TERMINAL_VERCEL_RUNTIME=managed\n")
    monkeypatch.setattr("hermes_cli.secret_snapshot._owns", lambda _home, _process_home: False)

    assert get_env_value_prefer_dotenv("TERMINAL_VERCEL_RUNTIME") == "live"


def test_the_managed_env_sets_no_launch_only_name_for_the_readers(home, monkeypatch):
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("HERMES_HOME", str(home))
    (home.parent / "managed" / ".env").write_text(f"HERMES_HOME={home.parent / 'forged'}\n")

    assert get_env_value_prefer_dotenv("HERMES_HOME") == str(home)


def test_a_file_changed_and_restored_during_a_build_is_read_fresh_next(home, monkeypatch):
    import os

    import hermes_cli.secret_snapshot as snapshot_mod

    monkeypatch.setenv("HERMES_HOME", str(home))
    env = home / ".env"
    env.write_text("REF=old\nOPENAI_API_KEY=${REF}\n")
    real_walk = snapshot_mod._walk
    stat = env.stat()

    def walk_during_an_edit_and_revert(*args, **kwargs):
        env.write_text("REF=new\nOPENAI_API_KEY=${REF}\n")
        try:
            return real_walk(*args, **kwargs)
        finally:
            env.write_text("REF=old\nOPENAI_API_KEY=${REF}\n")
            os.utime(env, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))

    monkeypatch.setattr(snapshot_mod, "_walk", walk_during_an_edit_and_revert)
    assert current_profile_secret_snapshot().values["OPENAI_API_KEY"] == "new"
    monkeypatch.setattr(snapshot_mod, "_walk", real_walk)

    assert current_profile_secret_snapshot().values["OPENAI_API_KEY"] == "old"


def test_a_source_skipped_for_a_dotenv_value_never_refills_it_once_blanked(home, monkeypatch):
    (home / ".env").write_text("REVIEW_API_KEY=\n")
    _sources(monkeypatch, home, {"REVIEW_API_KEY": "old-dotenv"}, override=False)
    monkeypatch.setitem(env_loader._SECRET_SOURCE_SKIPPED_BY_HOME, hermes_home_key(home), frozenset({"REVIEW_API_KEY"}))

    assert build_profile_secret_snapshot(home, process_home=False).values["REVIEW_API_KEY"] == ""


def test_a_foreign_home_override_expands_no_managed_process_global_into_its_file(home, monkeypatch):
    from hermes_cli.config import get_env_value_prefer_dotenv

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_VERCEL_RUNTIME", "live")
    (home / ".env").write_text("TERMINAL_VERCEL_RUNTIME=${HOME}\n")
    (home.parent / "managed" / ".env").write_text("TERMINAL_VERCEL_RUNTIME=managed\n")
    monkeypatch.setattr("hermes_cli.secret_snapshot._owns", lambda _home, _process_home: False)

    assert get_env_value_prefer_dotenv("TERMINAL_VERCEL_RUNTIME") == "live"


def test_a_source_skipped_for_a_dotenv_value_never_refills_it_once_deleted(home, monkeypatch):
    (home / ".env").write_text("OTHER=1\n")
    _sources(monkeypatch, home, {"REVIEW_API_KEY": "old-dotenv"}, override=False)
    monkeypatch.setitem(env_loader._SECRET_SOURCE_SKIPPED_BY_HOME, hermes_home_key(home), frozenset({"REVIEW_API_KEY"}))

    assert "REVIEW_API_KEY" not in build_profile_secret_snapshot(home, process_home=False).values


def test_only_a_name_a_dotenv_file_loaded_is_recorded_as_skipped(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(env_loader, "_LOADED_DOTENV_KEYS", {"FROM_DOTENV"})
    report = SimpleNamespace(provenance={"APPLIED": object()})
    values = {"FROM_DOTENV": "old", "FROM_SHELL": "shell", "APPLIED": "vault"}

    assert env_loader._skipped_for_dotenv(report, values) == frozenset({"FROM_DOTENV"})
