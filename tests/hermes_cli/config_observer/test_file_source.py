"""The file observer source: explicit inputs, typed unavailability, writer parity, zero effects.

Approved contract (human gate, S1): where the writer serves last-good or ignores a broken managed
overlay, the observer returns ``Unavailable``. An absent user file in a file deployment is still a
legitimate empty user layer. Writer behaviour (backups, recovery, warnings) is unchanged and is
checked after observer reads.
"""
from __future__ import annotations

import logging
import os

import pytest

from hermes_cli import config_effective, config_providers, managed_scope
from hermes_cli.config_backend import LayerBytes
from hermes_cli.config_effective import load_user_config_effective
from hermes_cli.config_observer import file as file_source
from hermes_cli.config_observer.file import acquire_file
from hermes_cli.config_observer.model import (
    Code, DeploymentDescriptor, Layer, Ready, Reason, Unavailable, thaw)
from tests.hermes_cli.config_observer.effects import EffectTrap, tree_fingerprint
from tests.hermes_cli.config_observer.support import context

USER_DOC = """\
provider: legacy-root-provider
model:
  name: synthetic-model
display:
  user: ${OBS_USER}
  missing: ${env:OBS_MISSING}
  external: ${vault:somewhere}
persistence:
  provider: sqlite
database:
  cache_size: "-2000"
"""
MANAGED_DOC = """\
model: managed/model-x
display:
  managed: ${OBS_MANAGED}
terminal:
  backend: local
"""


@pytest.fixture
def homes(tmp_path, monkeypatch):
    home = tmp_path / "home"
    managed = tmp_path / "managed"
    home.mkdir()
    managed.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("OBS_USER", "user-value")
    monkeypatch.setenv("OBS_MANAGED", "managed-value")
    monkeypatch.delenv("OBS_MISSING", raising=False)
    managed_scope.invalidate_managed_cache()
    yield home, managed
    managed_scope.invalidate_managed_cache()


def _process_views():
    names = ("OBS_USER", "OBS_MANAGED")
    view = {n: os.environ[n] for n in names if n in os.environ}
    return view, view


def _ctx(home, managed, **kw):
    user_env, managed_env = _process_views()
    return context(home, managed_dir=managed, user_env=user_env, managed_env=managed_env, **kw)


# --- parity with the writer's effective loader ----------------------------------------------

def test_valid_user_and_managed_layers_match_the_writer(homes):
    home, managed = homes
    (home / "config.yaml").write_text(USER_DOC, encoding="utf-8")
    (managed / "config.yaml").write_text(MANAGED_DOC, encoding="utf-8")

    outcome = acquire_file(_ctx(home, managed))

    assert isinstance(outcome, Ready)
    writer = load_user_config_effective(home / "config.yaml", read_only=True)
    assert thaw(outcome.snapshot.document) == writer
    assert writer["model"]["default"] == "managed/model-x" and writer["display"]["managed"] == "managed-value"


def test_unresolved_refs_keep_the_placeholder_and_report_codes_only(homes):
    home, managed = homes
    (home / "config.yaml").write_text(USER_DOC, encoding="utf-8")
    snap = acquire_file(_ctx(home, managed)).snapshot
    assert snap.document["display"]["missing"] == "${env:OBS_MISSING}"
    codes = {(d.code, d.layer) for d in snap.diagnostics}
    assert (Code.ENV_REF_UNSET, Layer.USER) in codes and (Code.ENV_REF_NON_ENV_SOURCE, Layer.USER) in codes
    assert "OBS_MISSING" not in repr(snap.diagnostics) and "vault" not in repr(snap.diagnostics)


def test_absent_user_file_is_an_empty_layer_with_managed_applied(homes):
    home, managed = homes
    (managed / "config.yaml").write_text(MANAGED_DOC, encoding="utf-8")
    outcome = acquire_file(_ctx(home, managed))
    assert thaw(outcome.snapshot.document) == load_user_config_effective(home / "config.yaml", read_only=True)


def test_no_managed_scope_means_user_layer_only(homes):
    home, _ = homes
    (home / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    assert dict(acquire_file(context(home, managed_dir=None)).snapshot.document) == {"a": 1}


def test_ignore_user_config_policy_reads_no_user_file(homes, monkeypatch):
    home, managed = homes
    (home / "config.yaml").write_text("broken: [\n", encoding="utf-8")
    (managed / "config.yaml").write_text(MANAGED_DOC, encoding="utf-8")
    outcome = acquire_file(_ctx(home, managed, ignore_user_config=True))
    monkeypatch.setenv("HERMES_IGNORE_USER_CONFIG", "1")
    assert thaw(outcome.snapshot.document) == load_user_config_effective(home / "config.yaml", read_only=True)


def test_worker_document_policy_replaces_the_user_file(homes):
    home, managed = homes
    (home / "config.yaml").write_text("broken: [\n", encoding="utf-8")
    outcome = acquire_file(_ctx(home, managed, worker_document={"display": {"worker": True}}))
    assert outcome.snapshot.document["display"]["worker"] is True


# --- typed unavailability -------------------------------------------------------------------

@pytest.mark.parametrize("text, code", [("a: [unclosed\n", Code.YAML_SYNTAX), ("- a\n- b\n", Code.ROOT_NOT_MAPPING),
                                        ("a: 1\na: 2\n", Code.YAML_DUPLICATE_KEY)])
def test_invalid_user_layer_is_unavailable_not_last_good(homes, text, code):
    home, managed = homes
    (home / "config.yaml").write_text("a: good\n", encoding="utf-8")
    assert isinstance(acquire_file(_ctx(home, managed)), Ready)
    (home / "config.yaml").write_text(text, encoding="utf-8")
    outcome = acquire_file(_ctx(home, managed))
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.USER_INVALID
    assert [d.code for d in outcome.diagnostics] == [code]


@pytest.mark.parametrize("text, code", [("x: [\n", Code.YAML_SYNTAX), ("[]\n", Code.ROOT_NOT_MAPPING),
                                        ("false\n", Code.ROOT_NOT_MAPPING)])
def test_invalid_managed_layer_is_unavailable_not_ignored(homes, text, code):
    home, managed = homes
    (home / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    (managed / "config.yaml").write_text(text, encoding="utf-8")
    outcome = acquire_file(_ctx(home, managed))
    assert isinstance(outcome, Unavailable) and outcome.reason is Reason.MANAGED_INVALID
    assert [d.code for d in outcome.diagnostics] == [code]


def test_empty_managed_file_is_an_empty_layer(homes):
    home, managed = homes
    (home / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    (managed / "config.yaml").write_text("", encoding="utf-8")
    assert dict(acquire_file(_ctx(home, managed)).snapshot.document) == {"a": 1}


def test_unreadable_layers_are_distinct_reasons(homes):
    home, managed = homes
    (home / "config.yaml").mkdir()
    assert acquire_file(_ctx(home, managed)).reason is Reason.USER_UNREADABLE
    (home / "config.yaml").rmdir()
    (managed / "config.yaml").mkdir()
    assert acquire_file(_ctx(home, managed)).reason is Reason.MANAGED_UNREADABLE


@pytest.mark.parametrize("layer", ["user", "managed"])
def test_a_layer_whose_stat_fails_is_unreadable_never_absent(homes, layer):
    home, managed = homes
    (home / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    target = (home if layer == "user" else managed) / "config.yaml"
    target.unlink(missing_ok=True)
    target.symlink_to(target)  # ELOOP: not "absent", so not an empty layer
    expected = Reason.USER_UNREADABLE if layer == "user" else Reason.MANAGED_UNREADABLE
    assert acquire_file(_ctx(home, managed)).reason is expected


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs")
@pytest.mark.parametrize("layer", ["user", "managed"])
def test_a_fifo_layer_is_unreadable_without_blocking(homes, layer):
    import threading
    home, managed = homes
    target = (home if layer == "user" else managed) / "config.yaml"
    os.mkfifo(target)
    box: dict = {}
    worker = threading.Thread(target=lambda: box.setdefault("out", acquire_file(_ctx(home, managed))), daemon=True)
    worker.start()
    worker.join(5)
    if worker.is_alive():
        os.close(os.open(target, os.O_WRONLY | os.O_NONBLOCK))
        worker.join(5)
        pytest.fail("acquire_file blocked on a FIFO layer")
    expected = Reason.USER_UNREADABLE if layer == "user" else Reason.MANAGED_UNREADABLE
    assert box["out"].reason is expected


def test_a_path_the_os_cannot_take_is_unreadable_not_an_exception(homes):
    from dataclasses import replace

    from hermes_cli.config_observer.model import ScopeIdentity
    home, managed = homes
    ctx = context(home, managed_dir=managed)
    nul_managed = replace(ctx, managed_dir=managed.with_name("bad\x00dir"))
    nul_home = replace(ctx, scope=ScopeIdentity(home_key=str(home) + "\x00x", profile="default"))
    assert acquire_file(nul_managed).reason is Reason.MANAGED_UNREADABLE
    assert acquire_file(nul_home).reason is Reason.USER_UNREADABLE


def test_the_managed_layer_applies_over_a_worker_document_like_the_writer(homes):
    home, managed = homes
    (managed / "config.yaml").write_text("display:\n  managed: ${OBS_MANAGED}\n  shared: managed\n", encoding="utf-8")
    outcome = acquire_file(_ctx(home, managed, worker_document={"display": {"worker": "w", "shared": "worker"}}))
    assert dict(outcome.snapshot.document["display"]) == {"worker": "w", "managed": "managed-value",
                                                          "shared": "managed"}


def test_the_token_carries_the_env_generation_it_was_expanded_with(homes):
    home, managed = homes
    (home / "config.yaml").write_text("a: ${OBS_USER}\n", encoding="utf-8")
    ctx = _ctx(home, managed)
    snap = acquire_file(ctx).snapshot
    assert snap.token.env_generation == snap.env_generation == ctx.env.generation


def test_managed_layer_notes_are_reported_on_the_managed_layer(homes):
    home, managed = homes
    (home / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    (managed / "config.yaml").write_text(
        "display:\n  m: ${env:OBS_MISSING}\n  v: ${vault:x}\nmodel:\n  default: {model: m, junk: 1}\n")
    snap = acquire_file(_ctx(home, managed)).snapshot
    codes = {(d.code, d.layer) for d in snap.diagnostics}
    assert codes == {(Code.ENV_REF_UNSET, Layer.MANAGED), (Code.ENV_REF_NON_ENV_SOURCE, Layer.MANAGED),
                     (Code.MODEL_KEY_DISCARDED, Layer.MANAGED)}


def test_a_non_file_deployment_is_refused_before_any_read(homes):
    home, managed = homes
    (home / "config.yaml").write_text("broken: [\n", encoding="utf-8")
    remote = DeploymentDescriptor(kind="remote", origin="https://plane.invalid", instance="i-1")
    outcome = acquire_file(_ctx(home, managed, deployment=remote))
    assert outcome.reason is Reason.DEPLOYMENT_NOT_FILE


def test_inputs_that_change_during_the_read_are_refused(homes, monkeypatch):
    home, managed = homes
    (home / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    monkeypatch.setattr(file_source, "read_layer_bytes",
                        lambda path, *, max_bytes: LayerBytes(present=True, data=b"a: 1\n", version=(1,),
                                                              stable=False, truncated=False))
    assert acquire_file(_ctx(home, managed)).reason is Reason.INPUTS_CHANGED


def test_a_file_over_the_byte_budget_is_refused(homes):
    home, managed = homes
    (home / "config.yaml").write_text("a: " + "x" * 200 + "\n", encoding="utf-8")
    from hermes_cli.config_observer.model import Budget
    small = Budget(max_bytes=64, max_nodes=100, max_depth=8, max_aliases=4)
    outcome = acquire_file(context(home, managed_dir=managed, budget=small))
    assert outcome.reason is Reason.BUDGET_EXCEEDED and outcome.diagnostics[0].code is Code.BYTES_EXCEEDED


# --- generations ----------------------------------------------------------------------------

def test_an_edit_is_seen_by_the_next_acquire_under_a_new_token(homes):
    home, managed = homes
    (home / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    first = acquire_file(_ctx(home, managed))
    (home / "config.yaml").write_text("a: 2\n", encoding="utf-8")
    second = acquire_file(_ctx(home, managed))
    assert (first.snapshot.document["a"], second.snapshot.document["a"]) == (1, 2)
    assert first.snapshot.token != second.snapshot.token


# --- zero effects and an intact writer ------------------------------------------------------

@pytest.mark.parametrize("user, managed_text", [(USER_DOC, MANAGED_DOC), ("a: [\n", MANAGED_DOC),
                                                (None, MANAGED_DOC), (USER_DOC, "x: [\n"),
                                                ("model:\n  default: {model: m, provider: p, junk: 1}\n", "")])
def test_observer_window_has_no_effects(homes, user, managed_text, monkeypatch):
    home, managed = homes
    if user is not None:
        (home / "config.yaml").write_text(user, encoding="utf-8")
    (managed / "config.yaml").write_text(managed_text, encoding="utf-8")
    ctx = _ctx(home, managed)
    # Fresh writer state: a write the observer makes stays visible even when an earlier test (or an
    # earlier window) already made the same one.
    for module, name, empty in ((config_effective, "_LAST_GOOD_USER_RAW", {}),
                                (config_effective, "_EFFECTIVE_CACHE", {}),
                                (managed_scope, "_CONFIG_CACHE", {}),
                                (config_providers, "_PROVIDER_NORMALIZE_WARNED", set())):
        monkeypatch.setattr(module, name, empty)
    env_before = dict(os.environ)
    state_before = (dict(config_effective._LAST_GOOD_USER_RAW), dict(config_effective._EFFECTIVE_CACHE),
                    dict(managed_scope._CONFIG_CACHE), set(config_providers._PROVIDER_NORMALIZE_WARNED))
    fingerprint = tree_fingerprint(home, managed)

    with EffectTrap() as trap:
        outcome = acquire_file(ctx)

    assert trap.events == []
    assert tree_fingerprint(home, managed) == fingerprint
    assert dict(os.environ) == env_before
    assert (dict(config_effective._LAST_GOOD_USER_RAW), dict(config_effective._EFFECTIVE_CACHE),
            dict(managed_scope._CONFIG_CACHE), set(config_providers._PROVIDER_NORMALIZE_WARNED)) == state_before
    assert isinstance(outcome, (Ready, Unavailable))


def test_writer_backups_and_recovery_still_happen_after_observer_reads(homes, caplog):
    from hermes_cli.config_backups import backups_dir
    home, managed = homes
    cfg = home / "config.yaml"
    cfg.write_text("display:\n  personality: kept\n", encoding="utf-8")
    assert isinstance(acquire_file(_ctx(home, managed)), Ready)
    assert not backups_dir(cfg).exists() and str(cfg) not in config_effective._LAST_GOOD_USER_RAW

    assert load_user_config_effective(cfg)["display"]["personality"] == "kept"  # the writer's own read
    good = sorted(p.name for p in backups_dir(cfg).iterdir())
    assert good and all("good" in name for name in good)

    cfg.write_text("display: [broken\n", encoding="utf-8")
    assert acquire_file(_ctx(home, managed)).reason is Reason.USER_INVALID
    assert sorted(p.name for p in backups_dir(cfg).iterdir()) == good  # the observer wrote nothing
    with caplog.at_level(logging.WARNING):
        recovered = load_user_config_effective(cfg)
    assert recovered["display"]["personality"] == "kept"  # writer last-good unchanged
    assert any("corrupt" in p.name for p in backups_dir(cfg).iterdir())
    assert caplog.records
