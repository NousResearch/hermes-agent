"""An "Always" approval inside a frozen managed worker reaches config.yaml.

A fresh profile has no ``command_allowlist`` in the live file. An ordinary worker's
snapshot does not have it either. A safe-mode or ``--ignore-user-config`` worker
freezes a copy of the schema, so the snapshot does contain ``command_allowlist: []``.
Neither is an operator deletion: the list exists only because the schema default
was merged in, and the grant must be written. An explicit empty list the operator
put in an ordinary snapshot and then removed stays removed.

Ordinary path: ``build_policy`` on the raw file, then ``_worker_config``, bound with
``_bind_worker_config``. Bypass path: ``_bypass_policy`` then ``_worker_config``, bound
with ``_bind_safe_worker_policy`` the way the worker bootstrap binds it. Always goes
through ``approval.gate._persist_choice``.
"""
import json
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
KEY = "recursive delete"
OTHER_KEY = "world writable"


def _snapshot(home, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(home))
    from gateway.run import _load_gateway_config
    from gateway.session_managed_worker import _worker_config
    from gateway.session_policy import build_policy
    policy = build_policy({"source": "cli", "cwd": str(home)}, _load_gateway_config(home / "config.yaml"))
    return _worker_config(SimpleNamespace(profile_id=str(home)), policy)


def _bypass_snapshot(home, monkeypatch, *, safe_mode):
    monkeypatch.setenv("HERMES_HOME", str(home))
    from gateway.session_local import _bypass_policy
    from gateway.session_managed_worker import _worker_config
    params = {"source": "cli", "cwd": str(home), "model": "m"}
    if safe_mode:
        params["safe_mode"] = True
    else:
        params["ignore_user_config"] = True
    policy = _bypass_policy(params, private_secrets={})
    return _worker_config(SimpleNamespace(profile_id=str(home)), policy)


def _always_in_worker(tmp_path, monkeypatch, live_yaml, bind=True, *, safe_mode=False, action="always",
                      removed_yaml=""):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(live_yaml, encoding="utf-8")
    if bind == "bypass":
        snapshot = _bypass_snapshot(home, monkeypatch, safe_mode=safe_mode)
        bind_mode = "bypass"
    elif bind:
        snapshot = _snapshot(home, monkeypatch)
        bind_mode = "worker"
    else:
        snapshot = None
        bind_mode = "off"
    script = tmp_path / "grant.py"
    script.write_text(
        f"import sys; sys.path.insert(0, {str(ROOT)!r})\n" + textwrap.dedent(
            """
            import json, os
            snap = json.loads(os.environ["GRANT_SNAPSHOT"])
            mode = os.environ["GRANT_BIND"]
            if mode == "bypass":
                from agent.safe_worker_policy import _bind_safe_worker_policy
                _bind_safe_worker_policy(
                    safe_mode=os.environ["GRANT_SAFE"] == "1",
                    ignore_user_config=True,
                    config=snap,
                )
            elif mode == "worker":
                from agent.safe_worker_policy import _bind_worker_config
                _bind_worker_config(snap)
            if os.environ["GRANT_ACTION"] == "approvals":
                from hermes_cli.config import load_config, save_config
                cfg = load_config()
                cfg["approvals"]["mode"] = "off"
                save_config(cfg)
                print(json.dumps({"ok": True}))
            elif os.environ["GRANT_ACTION"] == "revoke":
                from pathlib import Path
                from approval import gate as approval
                key, perm = os.environ["GRANT_KEY"], approval._is_permanently_approved
                approval._persist_choice("route-1", "always", [key])
                approval._persist_choice("route-1", "session", ["sess *"])
                before = perm("old *") and perm(key)
                # The operator withdraws both standing grants by hand while the turn runs.
                (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
                    "model:\\n  default: m\\ncommand_allowlist:\\n- other\\n", encoding="utf-8")
                after = {"old": perm("old *"), "key": perm(key),
                         "answering_chat": approval.is_approved("route-1", key),
                         "other_chat": approval.is_approved("route-2", key),
                         "session": approval.is_approved("route-1", "sess *")}
                approval._persist_choice("route-2", "always", ["next *"])
                after_save = {"old": perm("old *"), "key": perm(key), "next": perm("next *")}
                print(json.dumps({"before": before, "after": after, "after_save": after_save}))
            elif os.environ["GRANT_ACTION"] == "regrant":
                from pathlib import Path
                from approval import gate as approval
                key, perm = os.environ["GRANT_KEY"], approval._is_permanently_approved
                before = perm(key)
                (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
                    os.environ["GRANT_REMOVED_YAML"], encoding="utf-8")
                revoked = not perm(key)
                approval._persist_choice("route-1", "always", [key])
                print(json.dumps({"before": before, "revoked": revoked, "in_memory": perm(key)}))
            elif os.environ["GRANT_ACTION"] == "corrupt":
                from pathlib import Path
                from approval import gate as approval
                key, perm = os.environ["GRANT_KEY"], approval._is_permanently_approved
                cfg_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
                before = perm(key)
                cfg_path.write_text(": [broken\\n", encoding="utf-8")
                corrupt_1 = perm(key)
                corrupt_2 = perm(key)
                cfg_path.write_text("model:\\n  default: m\\ncommand_allowlist:\\n- other\\n", encoding="utf-8")
                recovered = perm(key)
                print(json.dumps({"before": before, "corrupt_1": corrupt_1, "corrupt_2": corrupt_2, "recovered": recovered}))
            elif os.environ["GRANT_ACTION"] == "concurrent_first":
                import subprocess, sys
                from pathlib import Path
                from approval import gate as approval
                from hermes_cli import config as cfg
                if os.environ["GRANT_REMOVED_YAML"]:  # the operator deleted the list after the snapshot
                    (Path(os.environ["HERMES_HOME"]) / "config.yaml").write_text(
                        os.environ["GRANT_REMOVED_YAML"], encoding="utf-8")
                key, other, real_save = os.environ["GRANT_KEY"], os.environ["GRANT_OTHER_KEY"], cfg.save_config
                def save_after_the_other_worker(*args, **kwargs):
                    # This worker has read the live list (absent); another worker that read it absent
                    # too saves its own first grant before this save takes the config write lock.
                    cfg.save_config = real_save
                    other_env = dict(os.environ, GRANT_ACTION="always", GRANT_KEY=other)
                    subprocess.run([sys.executable, sys.argv[0]], env=other_env, stdin=subprocess.DEVNULL,
                                   capture_output=True, check=True, timeout=90)
                    return real_save(*args, **kwargs)
                cfg.save_config = save_after_the_other_worker
                approval._persist_choice("route-1", "always", [key])
                print(json.dumps({"key": approval._is_permanently_approved(key),
                                  "other": approval._is_permanently_approved(other),
                                  "revoked": approval._is_permanently_approved("old *")}))
            elif os.environ["GRANT_ACTION"] in ("rollback", "rollback_concurrent"):
                from pathlib import Path
                import hermes_yaml
                from approval import gate as approval
                key, real_live, reads = os.environ["GRANT_KEY"], approval._worker_live_config, []
                cfg_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
                def read_back_fails():
                    reads.append(1)
                    if len(reads) > 1:  # the save's re-read of what it wrote
                        if os.environ["GRANT_ACTION"] == "rollback_concurrent" and len(reads) == 2:
                            # Another process grants an unrelated key between the write and the rollback.
                            doc = hermes_yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
                            doc["command_allowlist"] = doc["command_allowlist"] + [os.environ["GRANT_OTHER_KEY"]]
                            cfg_path.write_text(hermes_yaml.safe_dump(doc), encoding="utf-8")
                        raise OSError(5, "Input/output error")
                    return real_live()
                approval._worker_live_config = read_back_fails
                saved = approval.save_permanent_grants([key])
                approval._worker_live_config = real_live
                print(json.dumps({"saved": saved, "key": approval._is_permanently_approved(key),
                                  "other": approval._is_permanently_approved("other"),
                                  "concurrent": approval._is_permanently_approved(os.environ["GRANT_OTHER_KEY"])}))
            elif os.environ["GRANT_ACTION"] == "transient":
                from pathlib import Path
                from approval import gate as approval
                key, perm = os.environ["GRANT_KEY"], approval._is_permanently_approved
                cfg_path = Path(os.environ["HERMES_HOME"]) / "config.yaml"
                before = perm(key)
                cfg_path.write_text("model:\\n  default: m\\ncommand_allowlist:\\n- other\\n", encoding="utf-8")
                stat = cfg_path.stat()
                real_read = approval.require_readable_strict_config
                def flaky_read(path):
                    raise OSError(5, "Input/output error", str(path))
                approval.require_readable_strict_config = flaky_read
                during = perm(key)
                approval.require_readable_strict_config = real_read
                untouched = (cfg_path.stat().st_mtime_ns, cfg_path.stat().st_size) == (stat.st_mtime_ns, stat.st_size)
                recovered = perm(key)
                print(json.dumps({"before": before, "during": during, "untouched": untouched, "recovered": recovered}))
            else:
                from approval import gate as approval
                approval._persist_choice("route-1", "always", [os.environ["GRANT_KEY"]])
                print(json.dumps({"in_memory": approval._is_permanently_approved(os.environ["GRANT_KEY"])}))
            """
        ),
        encoding="utf-8",
    )
    from tests.gateway.fixtures.local_recovery_probe import child_env
    env = child_env()
    env.update(
        HOME=str(home), USERPROFILE=str(home), HERMES_HOME=str(home), GRANT_KEY=KEY,
        GRANT_SNAPSHOT=json.dumps(snapshot), GRANT_BIND=bind_mode,
        GRANT_SAFE="1" if safe_mode else "0", GRANT_ACTION=action, GRANT_REMOVED_YAML=removed_yaml,
        GRANT_OTHER_KEY=OTHER_KEY,
        HERMES_DISABLE_LAZY_INSTALLS="1",
    )
    proc = subprocess.run(
        [sys.executable, str(script)], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, timeout=90, check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    import hermes_yaml
    on_disk = hermes_yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8")) or {}
    return json.loads(proc.stdout.strip().splitlines()[-1]), on_disk, snapshot


def _assert_saved(on_disk, allowlist):
    assert on_disk.get("model", {}).get("default") == "m"
    assert on_disk.get("command_allowlist") == allowlist, on_disk
    assert set(on_disk) <= {"model", "command_allowlist", "_config_version"}, on_disk


def test_first_always_in_frozen_worker_persists(tmp_path, monkeypatch):
    receipt, on_disk, snapshot = _always_in_worker(tmp_path, monkeypatch, "model:\n  default: m\n")
    assert "command_allowlist" not in snapshot, snapshot
    assert receipt["in_memory"] is True
    _assert_saved(on_disk, [KEY])


def test_hand_removal_mid_turn_revokes_in_frozen_worker(tmp_path, monkeypatch):
    """``command_allowlist`` is approval state the owner seeds live at bootstrap; a frozen
    worker must also follow a hand removal made after it bound its snapshot, and a later
    Always save must not restore the revoked entry from that snapshot. The chat that answered
    Always loses that approval but keeps a separate explicit session grant."""
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, "model:\n  default: m\ncommand_allowlist:\n- old *\n- other\n", action="revoke",
    )
    assert snapshot["command_allowlist"] == ["old *", "other"]
    assert receipt["before"] is True
    assert receipt["after"] == {"old": False, "key": False, "answering_chat": False,
                                "other_chat": False, "session": True}
    assert receipt["after_save"] == {"old": False, "key": False, "next": True}
    _assert_saved(on_disk, ["other", "next *"])


@pytest.mark.parametrize(
    "removed_yaml, expected",
    [
        ("model:\n  default: m\ncommand_allowlist:\n- other\n", ["other", KEY]),
        ("model:\n  default: m\n", [KEY]),
    ],
    ids=["entry-removed", "list-removed"],
)
def test_always_again_after_a_hand_removal_in_frozen_worker_persists(tmp_path, monkeypatch, removed_yaml, expected):
    """The snapshot still carries the entry the operator removed; answering Always for it again
    must write it back, not read as "no edit" against that snapshot."""
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, f"model:\n  default: m\ncommand_allowlist:\n- {KEY}\n- other\n",
        action="regrant", removed_yaml=removed_yaml,
    )
    assert KEY in snapshot["command_allowlist"]
    assert receipt == {"before": True, "revoked": True, "in_memory": True}
    _assert_saved(on_disk, expected)


@pytest.mark.parametrize(
    "live_yaml, removed_yaml",
    [
        ("model:\n  default: m\n", ""),
        ("model:\n  default: m\ncommand_allowlist:\n- old *\n", "model:\n  default: m\n"),
    ],
    ids=["fresh-profile", "list-revoked-after-snapshot"],
)
def test_concurrent_first_always_grants_in_frozen_workers_both_persist(tmp_path, monkeypatch, live_yaml,
                                                                       removed_yaml):
    """Two frozen workers both read ``command_allowlist`` absent before either saves. The second save
    adds its grant to the list the first one created instead of replacing it, and a list the
    operator deleted after the snapshot was taken stays revoked."""
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, live_yaml, action="concurrent_first", removed_yaml=removed_yaml,
    )
    assert snapshot.get("command_allowlist", []) == ([] if not removed_yaml else ["old *"])
    assert receipt == {"key": True, "other": True, "revoked": False}
    _assert_saved(on_disk, [OTHER_KEY, KEY])


@pytest.mark.parametrize(
    "live_yaml, expected",
    [("model:\n  default: m\n", []), ("model:\n  default: m\ncommand_allowlist:\n- other\n", ["other"])],
    ids=["list-absent", "list-present"],
)
def test_unverified_rule_save_in_frozen_worker_rolls_back(tmp_path, monkeypatch, live_yaml, expected):
    """A rule save whose read-back fails in a frozen worker puts the live list back: an absent list
    leaves no written key behind for the next check to honour, a present one is restored as it was."""
    receipt, on_disk, _snapshot = _always_in_worker(tmp_path, monkeypatch, live_yaml, action="rollback")
    assert receipt == {"saved": False, "key": False, "other": bool(expected), "concurrent": False}
    assert (on_disk.get("command_allowlist") or []) == expected, on_disk
    assert on_disk.get("model") == {"default": "m"}, on_disk


@pytest.mark.parametrize(
    "live_yaml, expected",
    [("model:\n  default: m\n", [OTHER_KEY]),
     ("model:\n  default: m\ncommand_allowlist:\n- other\n", ["other", OTHER_KEY])],
    ids=["list-absent", "list-present"],
)
def test_frozen_worker_rollback_keeps_a_concurrent_unrelated_grant(tmp_path, monkeypatch, live_yaml, expected):
    """Another process adds an unrelated grant between the unverified write and its rollback: the
    rollback takes back only the key it wrote, and the concurrent grant stays on disk and governs."""
    receipt, on_disk, _snapshot = _always_in_worker(tmp_path, monkeypatch, live_yaml, action="rollback_concurrent")
    assert receipt == {"saved": False, "key": False, "other": "other" in expected, "concurrent": True}
    assert (on_disk.get("command_allowlist") or []) == expected, on_disk
    assert on_disk.get("model") == {"default": "m"}, on_disk


def test_malformed_live_config_preserves_grant_and_recovers_on_fix(tmp_path, monkeypatch):
    """A malformed live config.yaml keeps the prior standing grant without raising, and once
    repaired without the key the cached read failure clears and revocation takes effect."""
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, f"model:\n  default: m\ncommand_allowlist:\n- {KEY}\n- other\n",
        action="corrupt",
    )
    assert KEY in snapshot["command_allowlist"]
    assert receipt == {"before": True, "corrupt_1": True, "corrupt_2": True, "recovered": False}
    _assert_saved(on_disk, ["other"])


def test_transient_live_config_read_error_recovers_without_a_file_edit(tmp_path, monkeypatch):
    """A transient I/O failure reading the live config.yaml keeps the prior grant, and the next
    check reads the file again: the failure is not cached on the unchanged mtime/size, so the
    operator's hand removal takes effect without another edit."""
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, f"model:\n  default: m\ncommand_allowlist:\n- {KEY}\n- other\n",
        action="transient",
    )
    assert KEY in snapshot["command_allowlist"]
    assert receipt == {"before": True, "during": True, "untouched": True, "recovered": False}
    _assert_saved(on_disk, ["other"])


@pytest.mark.parametrize(
    "live_yaml, bind, expected",
    [
        ("model:\n  default: m\ncommand_allowlist: []\n", True, [KEY]),
        ("model:\n  default: m\ncommand_allowlist:\n- other\n", True, ["other", KEY]),
        ("model:\n  default: m\n", False, [KEY]),
    ],
    ids=["explicit-empty", "existing-list", "in-process"],
)
def test_controls_persist(tmp_path, monkeypatch, live_yaml, bind, expected):
    receipt, on_disk, _ = _always_in_worker(tmp_path, monkeypatch, live_yaml, bind=bind)
    assert receipt["in_memory"] is True
    _assert_saved(on_disk, expected)


def _bind_snapshot(monkeypatch, snapshot):
    import copy
    from hermes_cli import config as cfg
    monkeypatch.setattr(cfg, "_worker_config_snapshot", lambda: copy.deepcopy(snapshot))
    return cfg


def test_rebase_applies_an_edit_to_a_default_only_list(monkeypatch):
    from hermes_cli.config_worker_save import rebase_for_save
    snapshot = {"model": {"default": "m"}}
    cfg = _bind_snapshot(monkeypatch, snapshot)
    desired = cfg.load_config()
    desired["command_allowlist"] = ["recursive delete"]
    saved = rebase_for_save(desired, {"model": {"default": "m"}}, False)
    assert saved["command_allowlist"] == ["recursive delete"]


def test_rebase_keeps_a_list_the_snapshot_carried_and_the_operator_deleted(monkeypatch):
    from hermes_cli.config_worker_save import rebase_for_save
    snapshot = {"model": {"default": "m"}, "command_allowlist": ["a *"]}
    cfg = _bind_snapshot(monkeypatch, snapshot)
    desired = cfg.load_config()
    desired["command_allowlist"] = ["a *", "b *"]
    saved = rebase_for_save(desired, {"model": {"default": "m"}}, False)
    assert "command_allowlist" not in saved


def test_rebase_applies_an_edit_to_a_default_only_mapping(monkeypatch):
    import copy
    from hermes_cli.config_worker_save import rebase_for_save
    snapshot = {"model": {"default": "m"}}
    cfg = _bind_snapshot(monkeypatch, snapshot)
    base = cfg.load_config()
    desired = copy.deepcopy(base)
    desired["approvals"]["mode"] = "off"
    saved = rebase_for_save(desired, {"model": {"default": "m"}}, False)
    expected = copy.deepcopy(base["approvals"])
    expected["mode"] = "off"
    assert saved["approvals"] == expected
    assert saved["model"] == {"default": "m"}
    assert set(saved) == {"model", "approvals"}


def test_rebase_keeps_a_mapping_the_snapshot_carried_and_the_operator_deleted(monkeypatch):
    from hermes_cli.config_worker_save import rebase_for_save
    snapshot = {"model": {"default": "m"}, "approvals": {"mode": "manual"}}
    cfg = _bind_snapshot(monkeypatch, snapshot)
    desired = cfg.load_config()
    desired["approvals"]["mode"] = "off"
    saved = rebase_for_save(desired, {"model": {"default": "m"}}, False)
    assert "approvals" not in saved


def test_rebase_applies_an_edit_to_a_nested_default_only_list(monkeypatch):
    from hermes_cli.config_worker_save import rebase_for_save
    # The parent is in the snapshot and the live file. ``deny`` is not: it comes
    # only from the schema defaults under that parent.
    snapshot = {"model": {"default": "m"}, "approvals": {"mode": "manual"}}
    live = {"model": {"default": "m"}, "approvals": {"mode": "manual"}}
    cfg = _bind_snapshot(monkeypatch, snapshot)
    desired = cfg.load_config()
    desired["approvals"]["deny"] = ["rm -rf"]
    saved = rebase_for_save(desired, live, False)
    assert saved["approvals"] == {"mode": "manual", "deny": ["rm -rf"]}


_BYPASS_FRESH = "model:\n  default: m\ndisplay:\n  skin: mono\n"


def _assert_kept(on_disk, **extra):
    assert on_disk.get("model") == {"default": "m"}, on_disk
    assert on_disk.get("display") == {"skin": "mono"}, on_disk
    for key, value in extra.items():
        assert on_disk.get(key) == value, on_disk
    assert set(on_disk) <= {"model", "display", "_config_version", *extra}, on_disk


@pytest.mark.parametrize("safe_mode", [True, False], ids=["safe-mode", "ignore-user-config"])
def test_first_always_in_bypass_worker_persists(tmp_path, monkeypatch, safe_mode):
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, _BYPASS_FRESH, bind="bypass", safe_mode=safe_mode,
    )
    assert snapshot.get("command_allowlist") == []
    assert receipt["in_memory"] is True
    _assert_kept(on_disk, command_allowlist=[KEY])


@pytest.mark.parametrize("safe_mode", [True, False], ids=["safe-mode", "ignore-user-config"])
def test_bypass_worker_persists_a_default_only_mapping_edit(tmp_path, monkeypatch, safe_mode):
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, _BYPASS_FRESH, bind="bypass", safe_mode=safe_mode, action="approvals",
    )
    assert snapshot.get("approvals", {}).get("mode") == "smart"
    assert receipt == {"ok": True}
    _assert_kept(on_disk, approvals={"mode": "off"})


def test_bypass_worker_keeps_an_existing_allowlist_and_unrelated_keys(tmp_path, monkeypatch):
    receipt, on_disk, snapshot = _always_in_worker(
        tmp_path, monkeypatch, _BYPASS_FRESH + "command_allowlist:\n- other\n",
        bind="bypass", safe_mode=True,
    )
    assert snapshot.get("command_allowlist") == []
    assert receipt["in_memory"] is True
    _assert_kept(on_disk, command_allowlist=["other", KEY])


def test_rebase_keeps_an_explicit_empty_list_the_operator_deleted(monkeypatch):
    from hermes_cli.config_worker_save import rebase_for_save
    snapshot = {"model": {"default": "m"}, "command_allowlist": []}
    cfg = _bind_snapshot(monkeypatch, snapshot)
    desired = cfg.load_config()
    desired["command_allowlist"] = ["recursive delete"]
    saved = rebase_for_save(desired, {"model": {"default": "m"}}, False)
    assert "command_allowlist" not in saved


@pytest.mark.parametrize(
    "snapshot_list, live, expected",
    [
        (None, {"command_allowlist": ["a *"]}, ["a *", "b *"]),  # a concurrent first grant created the list
        (["old *"], {"command_allowlist": ["a *"]}, ["a *", "b *"]),  # ... after the operator deleted it
        (["old *"], {"command_allowlist": []}, ["b *"]),  # the concurrent grant was revoked again
        (None, {}, ["b *"]),  # control: still absent
    ],
    ids=["fresh", "revoked-list", "revoked-concurrent-grant", "still-absent"],
)
def test_rebase_adds_to_a_list_created_since_it_was_read_absent(monkeypatch, snapshot_list, live, expected):
    from hermes_cli.config_worker_save import ABSENT, rebase_for_save
    snapshot = {"model": {"default": "m"}}
    if snapshot_list is not None:
        snapshot["command_allowlist"] = snapshot_list
    cfg = _bind_snapshot(monkeypatch, snapshot)
    desired = cfg.load_config()
    desired["command_allowlist"] = ["b *"]
    saved = rebase_for_save(desired, {"model": {"default": "m"}, **live}, False,
                            edit_base={"command_allowlist": ABSENT})
    assert saved["command_allowlist"] == expected


def test_rebase_keeps_a_nested_list_the_snapshot_carried_and_the_operator_deleted(monkeypatch):
    from hermes_cli.config_worker_save import rebase_for_save
    snapshot = {"model": {"default": "m"}, "approvals": {"mode": "manual", "deny": ["old"]}}
    live = {"model": {"default": "m"}, "approvals": {"mode": "manual"}}
    cfg = _bind_snapshot(monkeypatch, snapshot)
    desired = cfg.load_config()
    desired["approvals"]["deny"] = ["old", "new"]
    saved = rebase_for_save(desired, live, False)
    assert saved["approvals"] == {"mode": "manual"}
