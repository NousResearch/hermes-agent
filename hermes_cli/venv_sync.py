"""Pre-venv entry point for PM's dependency transaction.

Stdlib-only at import: launch (``hermes_bootstrap``) imports it before dependencies exist.
All checkout roots use PM's selected generation and facts; sealed payloads
remain build-owned. ``--check`` is passive and never provisions tools.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

from hermes_cli.steward import UPDATE_MECHANISMS


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _is_sealed(project_root: Path) -> bool:
    """A sealed tree ships its interpreter; only checkouts own a venv.

    The stamp file is the authority (shared with hermes_cli.steward).
    A tree with BOTH a stamp and .git is a dev tree — treat as checkout.

    A stamp without a valid ``updateMechanism`` is a build-lane bug and
    must not be silently read as "not sealed" (that is exactly the
    misclassification that made sealed trees look updatable) — same
    guard as hermes_cli.version_info._stamp_version_info.
    """
    if (project_root / ".git").exists():
        return False
    from hermes_cli.steward import read_install_stamp
    from pm.paths import install_stamp_path
    stamp_path = install_stamp_path(project_root)
    data = read_install_stamp(project_root)
    if not data:
        return False
    if data.get("updateMechanism") not in UPDATE_MECHANISMS:
        raise RuntimeError(
            f"install-stamp.json at {stamp_path.parent} is missing a valid "
            f"'updateMechanism' (one of {', '.join(UPDATE_MECHANISMS)}). The "
            "build lane that wrote this stamp must pass --update-mechanism to "
            "scripts/write_install_stamp.py."
        )
    return True


_healthy_venv_launch_root: Path | None = None


def _remember_healthy_venv(project_root: Path) -> None:
    """Record that prepare_launch proved this checkout's venv current with no repair run.

    Only a CLEAN verdict is recorded. ``check_runtime`` then re-asks the store packages
    (PATH activation included) but not the ~1.2 s dependency stamp the launch probe had
    just computed for the same tree (t_fa5d1f82)."""
    global _healthy_venv_launch_root
    _healthy_venv_launch_root = Path(project_root).resolve()


def clear_healthy_venv_verdict() -> None:
    """Void the reuse record. Anything that may have changed membership between
    prepare_launch and check_runtime (update-debt recovery, boot maintenance) calls this."""
    global _healthy_venv_launch_root
    _healthy_venv_launch_root = None


def _venv_verdict_is_healthy(project_root: Path) -> bool:
    return (_healthy_venv_launch_root is not None
            and _healthy_venv_launch_root == Path(project_root).resolve())


def check_runtime(project_root: Path) -> str | None:
    """One passive startup verdict; callers only choose stderr or logging."""
    import pm
    from hermes_cli.steward import read_install_stamp, sealed_steward

    if (Path(project_root) / ".git").exists() and read_install_stamp(project_root).get("updateMechanism") != "self":
        return None  # A developer's checkout does not owe managed products.

    # A clean launch probe already vouched for the venv half on this very boot;
    # allow_incomplete re-asks only the store packages, and still activates PATH.
    problems = pm.activate(allow_incomplete=True) if _venv_verdict_is_healthy(project_root) else pm.activate()
    if not problems:
        return None
    steward = sealed_steward(Path(project_root))
    remedy = (f"this {steward}-managed install must rebuild the artifact to fix"
              if steward else "run `hermes pm install`")
    return f"install out of sync ({'; '.join(problems)}) — {remedy}"


def publish_launchers(project_root: Path, *, create: bool = True) -> None:
    """Refresh durable commands; bootstrap repairs only existing PATH exposure."""
    import logging

    from hermes_cli._launchers import ENTRY_POINTS, ensure_install_launchers, expose_cli, resolve_store_python
    from hermes_cli.steward import read_install_stamp

    root = Path(project_root)
    log = logging.getLogger(__name__)
    if _is_sealed(root):
        log.info("launchers: sealed tree at %s keeps its own", root)
        return  # Sealed and external/Nix interpreters retain their own launchers.
    if read_install_stamp(root).get("updateMechanism") == "external":
        log.info("launchers: external runtime at %s keeps its own", root)
        return
    if resolve_store_python(root) is None:
        # A PM tree promises its launchers (tests/install/e2e-assets/
        # source-driver.sh refuses to let --version paper over the gap), so
        # this skip is a half-finished update, never a quiet no-op.
        log.warning("launchers: no managed interpreter under %s; %s not published",
                    root, root / ".hermes" / "bin")
        return
    written = ensure_install_launchers(root, root / ".hermes" / "bin")
    if len(written) != len(ENTRY_POINTS):
        from pm.package import InstallError

        raise InstallError("launchers", "source launcher publication failed", "retry the source update")
    result = expose_cli(root, create=create)
    if not result["ok"]:
        import logging

        logging.getLogger(__name__).warning("CLI exposure failed: %s", result["error"])


def sync(project_root: Path | None = None, *, check: bool = False) -> dict:
    """Report or sync dependencies. A malformed install stamp is a build error."""
    from hermes_cli.update_stage import publish_stage

    root = Path(project_root) if project_root is not None else _project_root()
    if _is_sealed(root):
        return {"state": "sealed", "ok": True}
    if not (root / "pyproject.toml").is_file():
        return {"state": "failed", "ok": False, "detail": f"no pyproject.toml under {root}"}
    try:
        import pm

        if pm.venv_is_current(project_root=root):
            if not check:
                publish_launchers(root)
            return {"state": "current", "ok": True}
        if check:
            return {"state": "would-sync", "ok": True}
        publish_stage("Updating Python dependencies")
        refuse_foreign_owned_venv(root)
        from pm.extras import first_generation_selection

        pm.sync_venv(first_generation_selection(root), explicit=True, project_root=root,
                     evict_incompatible_plugins=True)
        collect_superseded_generations(root)
        publish_launchers(root)
        return {"state": "synced", "ok": True}
    except Exception as exc:
        return {"state": "failed", "ok": False, "detail": str(exc)}


def collect_superseded_generations(project_root: Path) -> None:
    """Collect what a publish just superseded, as the Docker boot already does.

    Without this only a manual `hermes pm gc` reclaimed old environments. Safe
    right after a sync: the collectors skip leased, selected and day-young
    generations and yield to any in-flight install instead of waiting.
    """
    import logging

    from hermes_cli.runtime_state import collect_generations
    from pm.environments import install_state_dir
    from pm.runtime import collect_runtime_generations

    try:
        removed = collect_generations(project_root) + collect_runtime_generations(
            install_state_dir(project_root) / "pm-runtime")
    except (OSError, ValueError) as exc:
        # Reclaiming space must never turn a committed update into a failure.
        logging.getLogger(__name__).warning("dependency generation cleanup skipped: %s", exc)
        return
    if removed:
        logging.getLogger(__name__).info("collected %d unused dependency generations", len(removed))


#: Answered from the tree alone; a metadata query must never wait on (or fail with)
#: a network-bound source-update completion.
_METADATA_FLAGS = frozenset({"-h", "--help", "-V", "--version"})


def _is_read_only_gateway_status(command: list[str]) -> bool:
    """Whether *command* is the recovery diagnostic that must not run an update tail."""
    return command[:2] == ["gateway", "status"]


def completion_pending_path(project_root: Path) -> Path:
    """Marker for a source update whose dependency sync committed but whose tail
    (launchers, products, maintenance) has not finished.

    Lives beside PM's facts, not in the checkout: it is per-install state, and a
    root-level file would trip the ZIP updater's dirty-tree check.
    """
    from pm.environments import install_state_dir

    return install_state_dir(project_root) / "source-completion-pending"


def arm_completion(project_root: Path) -> Path:
    """Persist the tail obligation before selecting a new dependency generation."""
    pending = completion_pending_path(project_root)
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text("source update tail not finished\n", encoding="utf-8")
    return pending


#: Relaunch-driven completion retries are bounded (#122206): a tail that keeps
#: failing re-runs on every launch ("every launch burns ~4 minutes"), so after
#: this many consecutive failures the tail waits out a backoff window before
#: trying again, and past the cap it stops self-starting entirely and leaves
#: the marker for an explicit ``hermes update`` instead. The counter is the
#: tail's own attempt record beside the pending marker: same lifetime, same
#: install scope, cleared by the same success path.
COMPLETION_RETRY_BACKOFF_ATTEMPTS = 2
COMPLETION_RETRY_BACKOFF_SECONDS = 15 * 60
COMPLETION_RETRY_MAX_ATTEMPTS = 6


def _completion_attempts_path(project_root: Path) -> Path:
    return completion_pending_path(project_root).with_name("source-completion-attempts")


#: What a launch-time dependency sync consumes. A failed sync is recorded against
#: these inputs (#139952): relaunching over the same inputs repeats the same doomed
#: repair and backs off, while a corrected source update is a fresh repair.
_SYNC_INPUTS = ("pyproject.toml", "setup.py", "uv.lock", "pm/lock.json")


def _sync_inputs_digest(root: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    for name in _SYNC_INPUTS:
        try:
            digest.update((root / name).read_bytes())
        except OSError:
            digest.update(b"-")
        digest.update(b"\0")
    return digest.hexdigest()


def _read_completion_attempts(record: Path) -> tuple[int, str | None]:
    """``(attempts, inputs digest or None)``; raises OSError/ValueError when unreadable."""
    lines = record.read_text(encoding="utf-8-sig").split()
    return int(lines[0]) if lines else 0, lines[1] if len(lines) > 1 else None


def _record_completion_attempt(root: Path, *, failed: bool, inputs: str | None = None) -> None:
    """Track consecutive completion-tail failures beside the pending marker.

    The pending marker itself is armed *before* the tail runs (a crash between
    the dependency commit and the tail must leave the obligation), so the
    marker alone cannot distinguish "never tried" from "tried and failed N
    times". The attempts record can: success clears both, failure bumps it.
    *inputs* (a failed dependency sync's input digest) restarts the count when
    the failures before it were for other inputs.
    """
    record = _completion_attempts_path(root)
    if not failed:
        record.unlink(missing_ok=True)
        return
    try:
        attempts, recorded = _read_completion_attempts(record)
    except (OSError, ValueError):
        attempts, recorded = 0, None
    if inputs is not None and recorded is not None and recorded != inputs:
        attempts = 0
    try:
        record.write_text(f"{attempts + 1}\n" + (f"{inputs}\n" if inputs else ""), encoding="utf-8")
    except OSError:
        pass  # a read-only install state degrades to unbounded retries, never blocks boot


def completion_retry_state(project_root: Path, *, now=None) -> tuple[bool, int, int]:
    """``(may_retry_now, attempts, backoff_seconds)`` for the owed tail.

    Never raises; an unreadable record answers ``(True, 0, 0)`` — the
    historical unbounded behavior — because a bookkeeping failure must not
    stop a launch from finishing its own update.
    """
    import time as _time

    record = _completion_attempts_path(project_root)
    try:
        attempts, inputs = _read_completion_attempts(record)
    except (OSError, ValueError):
        return True, 0, 0
    if attempts <= 0 or (inputs is not None and inputs != _sync_inputs_digest(project_root)):
        # Failed syncs of other inputs say nothing about this tree's repair.
        return True, 0, 0
    if attempts >= COMPLETION_RETRY_MAX_ATTEMPTS:
        return False, attempts, 0
    if attempts < COMPLETION_RETRY_BACKOFF_ATTEMPTS:
        # A single failure is the historical case (a flaky tail that a plain
        # relaunch fixes): retry immediately, exactly as before (#122206's
        # "the next launch owes the tail only" contract).
        return True, attempts, 0
    try:
        mtime = record.stat().st_mtime
    except OSError:
        return True, attempts, 0
    reference = (now or _time.time)()
    age = max(0.0, reference - mtime)
    if age >= COMPLETION_RETRY_BACKOFF_SECONDS:
        return True, attempts, COMPLETION_RETRY_BACKOFF_SECONDS
    return False, attempts, int(COMPLETION_RETRY_BACKOFF_SECONDS - age)


def clear_completion(root: Path) -> None:
    completion_pending_path(root).unlink(missing_ok=True)
    _completion_attempts_path(root).unlink(missing_ok=True)


def refuse_foreign_owned_venv(project_root: Path) -> None:
    """Refuse cross-user mutation before PM changes the selected environment (#83529)."""
    if not hasattr(os, "geteuid"):
        return
    uid = os.geteuid()  # windows-footgun: ok — guarded POSIX ownership check
    root = Path(project_root)
    # A root-run update on a user's checkout is not safe even if a fresh
    # generation would be allocated: it publishes root-owned state for them.
    from pm.environments import selected_venv
    candidates = [root, root / "venv", root / ".venv", root / ".hermes", selected_venv(root)]
    for venv in (root / "venv", root / ".venv", candidates[-1]):
        for directory in (venv / ("Scripts" if os.name == "nt" else "bin"),
                          *venv.glob("lib/python*/site-packages")):
            if directory.is_dir():
                candidates.append(directory)
                for entry in list(directory.iterdir())[:2000]:
                    candidates.append(entry)
                    if entry.name.endswith(".dist-info") and entry.is_dir():
                        candidates.extend(list(entry.iterdir())[:100])
    for path in candidates:
        try:
            owner = path.lstat().st_uid
        except FileNotFoundError:
            continue
        if owner != uid:
            raise RuntimeError(
                f"refusing to update {root}: {path} is owned by uid {owner}, "
                f"not the current uid {uid}; repair ownership before retrying"
            )


#: The completion tails import the CLI (so prepare_launch) while the pending marker is armed.
#: The lock-ancestry check covers that only under a live claim; an unwritable, expired or
#: absent one (an installer run) would start a tail inside the tail, recursively.
_TAIL_SCRIPTS = frozenset({"source_completion.py", "update_completion.py"})


def _is_tail_script(root: Path, argv0: str) -> bool:
    """Exact own-script identity; argv is not inherited by the processes a tail spawns."""
    script = Path(argv0)
    return script.name in _TAIL_SCRIPTS and script.resolve().parent == root / "hermes_cli"


def _supervised_child() -> bool:
    """A launcher-marked child: booted by a manager, not a user's shell.

    Launcher markers only — not INVOCATION_ID, which systemd exports to every
    descendant: an ordinary hermes command inside a CI runner still owes its repair.
    Parsed as a truthy flag, so an explicit ``0``/``false`` does not suppress the tail.
    """
    return any(
        os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")
        for name in ("HERMES_SUPERVISED_CHILD", "HERMES_S6_SUPERVISED_CHILD")
    )


MANAGED_WORKER_ENTRY = "agent.managed_worker"


def managed_worker_launch() -> bool:
    """True inside the gateway's one-turn worker (``python -m agent.managed_worker``).

    Read off the entry point, not an environment marker: the spawn site hands a routed profile's
    worker a scrubbed environment, and a marker any caller can set is one the dependency repair
    could be skipped by accident.
    """
    import sys

    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return getattr(spec, "name", None) == MANAGED_WORKER_ENTRY


def launch_repair_not_owed(root: Path) -> bool:
    """Cheap proof that no dependency repair can start for this launch.

    Two states put real work past the currency probe in :func:`prepare_launch`: the update's
    completion marker is armed (its tail is still owed), and the checkout is borrowed from
    another data root, which builds its own environment (#123238). Both answer from a stat and
    a launcher read; neither needs PM's stamp.
    """
    from pm.environments import owning_home_root

    if owning_home_root(root) is not None:
        return False
    return not completion_pending_path(root).is_file()


def _tree_matches_completed_stamp(root: Path) -> bool:
    """True when the checkout is the exact clean tree the last install/update completed.

    Every finished tail records its tree in install-stamp.json (write_source_stamp);
    when that commit is a clean HEAD, the products in the tree were built for it, so a
    stale venv only needs re-provisioning and a marker armed BEFORE that stamp is a
    leftover from a previous home/install, never a rebuild of the same SHA (fresh
    Windows installs and pristine HERMES_HOMEs hit exactly this: #123314). A marker
    armed after the stamp is newer debt (a same-commit ``hermes update`` that failed
    or was killed) and is still owed. Boot-time adoption also stamps HEAD but builds
    nothing, so its stamp (``adoptedAt``) is not evidence; neither is a dirty tree.
    """
    from hermes_cli.steward import read_install_stamp
    from hermes_cli.version_info import _git_version_info

    stamp = read_install_stamp(root)
    commit = stamp.get("commit")
    if not isinstance(commit, str) or not commit or "adoptedAt" in stamp or stamp.get("dirty") is not False:
        return False
    pending = completion_pending_path(root)
    if pending.is_file() and pending.stat().st_mtime >= (root / "install-stamp.json").stat().st_mtime:
        return False
    info = _git_version_info(root, include_untracked=True)
    return info.commit == commit and not info.dirty


# `hermes update` flags that report and exit without changing anything (subcommands/update.py).
_REPORT_ONLY_UPDATE_FLAGS = frozenset({"--check", "--plan", "--list-venv-holders"})


def _may_retry_completion(root: Path, command: list[str], *, current: bool) -> bool:
    """Whether this launch runs the owed repair now; a suppressed one says why when it matters."""
    import sys

    if not current and command[:1] == ["update"] and not _REPORT_ONLY_UPDATE_FLAGS & set(command):
        # `hermes update` is the remedy every backed-off launch names: it always tries the repair.
        # Its report-only forms change nothing, so they stay inside the backoff like any launch.
        return True
    may_retry, attempts, backoff = completion_retry_state(root)
    if not may_retry and attempts >= COMPLETION_RETRY_MAX_ATTEMPTS:
        # The tail has failed often enough that every relaunch re-running it
        # does more harm than good (#122206: "every launch burns ~4 minutes").
        # Leave the marker for an explicit `hermes update`; say so once.
        print(
            f"hermes: a source update could not be finished automatically "
            f"({attempts} attempts); run `hermes update` from a shell to finish it",
            file=sys.stderr, flush=True,
        )
    elif not may_retry and not current:
        # Inside the backoff window a finished-dependencies tail waits silently (the record's age
        # tracks the wait); stale dependencies are worth one line in front of the user.
        print(
            f"hermes: running with the previous dependencies after {attempts} failed syncs; "
            f"next automatic retry in {max(1, backoff // 60)} min, or run `hermes update` to finish it",
            file=sys.stderr, flush=True,
        )
    return may_retry


def _relaunch_target(root: Path, python: Path, *, same: bool) -> Path | None:
    """*python*, unless this process is a relaunch into that same interpreter and is still stale.

    A relaunched child that is still stale would find the same install state in the next child
    too: exec'ing would loop forever (#122513), so it boots as it is. The marker can outlive the
    relaunch that set it (a restore re-execs ``sys.orig_argv``), so a marked child whose sync DID
    make the install current relaunches once more: that next child boots current, never here.
    """
    import sys

    import pm

    if same and getattr(sys, "_hermes_relaunched", False) and not pm.venv_is_current(project_root=root):
        print("hermes: relaunching did not leave this install current; running with the "
              "dependencies it has — run `hermes update` to finish it", file=sys.stderr, flush=True)
        return None
    return python


def _memory_pressure_deferral(*, current: bool) -> str | None:
    """A stderr line when memory says a minutes-long repair must wait; None to proceed.

    The Dec 6 incident receipts — a PM worker's ``BrokenPipeError`` at 17:22-17:24 and the
    ``an update is still running`` lock refusal at 17:24:56 — were that repair doing page
    reclaim inside an over-committed cgroup, not a real update. When this cgroup is already
    above its throttle point (leftovers) or the host sits in the critical tier, boot on the
    dependencies we have; the pending marker keeps the tail owed to the next launch. Stale
    dependencies still sync: ``None`` makes that branch boot on an install built for another
    interpreter, and a uv sync is seconds against the tail's minutes. Fail-open: probes that
    cannot read say nothing and the repair runs as today."""
    try:
        from hermes_cli.memory_pressure import heavy_build_deferral_reason

        reason = heavy_build_deferral_reason()
    except Exception:  # health: allow BLE001 -- the probe runs pre-site-packages over procfs;
                       # any probe blowup must degrade to "proceed as today", never block a launch
        return None
    if reason is None or (not current and not _supervised_child()):
        return None
    if not current:
        return ("hermes: deferring the dependency sync to the next launch "
                f"({reason}); booting on the previous dependencies")
    return ("hermes: deferring the update tail to the next launch "
            f"({reason}); booting on the previous dependencies")


def _record_borrowed_launch_verdict(root: Path, outcome: Path | None, *, current: bool) -> None:
    """Bank a borrowed launch's clean verdict so check_runtime need not re-stamp (t_fa5d1f82).

    ``outcome`` is None when the launch proceeds in this process (no relaunch); together
    with a current venv that is exactly the CLEAN verdict prepare_launch banks on its own
    path. A relaunch target means the next child boots the install, not this process.
    """
    if outcome is None and current:
        _remember_healthy_venv(root)


def _note_owed_tail_or_remember_verdict(root: Path, *, owed_to_cli: bool) -> None:
    """End a launch that boots here: name the owed tail, or bank the clean verdict."""
    import sys

    if owed_to_cli:
        # Left owed, not dropped: say so (once, in the process that boots) where an
        # operator of the unit will read it.
        print("hermes: a source update is unfinished; run `hermes update` from a shell to finish it",
              file=sys.stderr, flush=True)
    else:
        # current and no repair ran in this process: the launch probe's clean verdict is
        # good for check_runtime's venv half on this same boot (t_fa5d1f82).
        _remember_healthy_venv(root)


def prepare_launch(project_root: Path, argv: list[str]) -> Path | None:
    """Finish a self-managed source update before importing app dependencies.

    PM's successful input stamp signals a finished dependency sync; the
    ``source-completion-pending`` marker signals the tail still owed after it,
    so a tail that failed is retried on the next launch WITHOUT rebuilding
    dependencies that are already current. Old updaters need not write a
    marker (and cannot accidentally clear this obligation).
    A supervised child leaves that tail to ``hermes update`` when its dependencies
    are current: its manager restarts it on every start, so a sticky marker would
    re-run the tail (and its environment builds) on each boot until the disk fills.
    Return the store interpreter when this process must restart cleanly.
    """
    import os
    import sys

    root = Path(project_root).resolve()
    # sys.argv[0] is this process's script identity; *argv* carries only the command.
    if _is_tail_script(root, sys.argv[0]):
        return None

    from hermes_cli._parser import command_argv
    from hermes_cli.steward import read_install_stamp

    command = command_argv(argv)
    if (command[:1] == ["pm"]
            or _METADATA_FLAGS & set(argv)
            # This is the recovery path shown by the Desktop when a pending update has
            # fenced the gateway. Completing that same tail first can take minutes and
            # leaves the user without the fence diagnosis or a usable restart remedy.
            or _is_read_only_gateway_status(command)
            or os.environ.get("HERMES_DISABLE_LAZY_INSTALLS", "").lower() in ("1", "true", "yes")
            or not (root / ".git").exists()
            or not (root / "pyproject.toml").is_file()):
        return None
    from pm.environments import named_install_state_dir

    if named_install_state_dir() is not None:
        return None  # It keeps the interpreter its launcher chose; the install's update is not its to finish.
    stamp = read_install_stamp(root)
    if not stamp:
        from hermes_cli.post_update import step_adopt_blessed_checkout

        step_adopt_blessed_checkout(root)
        stamp = read_install_stamp(root)
    if stamp.get("updateMechanism") != "self":
        return None  # Developer checkouts and packaged runtimes retain their owner.

    # t_38098310: the gateway's one-turn worker owns no update tail — its parent's launch does —
    # so past this point its only possible outcome is the answer None. Getting there costs it a
    # PM currency probe, and a probe from a boot interpreter that has no dependencies yet
    # (``hermes_bootstrap`` prepares the launch BEFORE activating the recorded generation) cannot
    # be answered in-process: ``pm.client.venv_is_current`` falls back to a PM worker child.
    # Measured 2026-12-12: 2.4 s of child startup per ask, ~30% of the worker's spawn->ready
    # wall, because the one-turn worker spawns fresh for every chat message.
    #
    # With nothing owed and nothing borrowed the rest of this function returns None whenever the
    # dependencies are current, which is the steady state. The one state this skips is
    # dependencies that went stale AFTER the parent's own launch (a plugin toggle, a pull): the
    # worker no longer rebuilds them inside someone's chat turn. PM retains the previous
    # generation and keeps it selected, so the worker boots on it; `hermes update`, a lazy
    # install at first use, or the parent's next launch remain the remedies — the same division
    # of labour #122206 and :func:`_memory_pressure_deferral` chose for repeated launches.
    if managed_worker_launch() and launch_repair_not_owed(root):
        return None

    import pm
    from hermes_cli._launchers import resolve_store_python
    from hermes_cli.update_lock import UpdateLock, read_live_update

    current = pm.venv_is_current(project_root=root)
    from pm.environments import owning_home_root

    owner = owning_home_root(root)
    if owner is not None:
        outcome = _prepare_borrowed_launch(root, owner, current=current)
        _record_borrowed_launch_verdict(root, outcome, current=current)
        return outcome
    pending = completion_pending_path(root)
    owed_to_cli = current and pending.is_file() and _supervised_child()
    if not _may_retry_completion(root, command, current=current):
        if not current:
            # No repair ran, so this install is exactly as stale as it was: a relaunch would land
            # back here with the same answer and exec again, forever. Boot on the previous
            # dependency generation, as a launch whose sync failed does.
            return None
    elif not owed_to_cli and (not current or pending.is_file()):
        # Incident t_5c732c6d: the previous generation's leftovers can still be pinning the
        # unit's cgroup above memory.high when a restarted gateway launches. Reap them before
        # ANY heavy work here (imports, sync, the multi-minute build) — otherwise the boot
        # throttles on page reclaim inside the same cgroup, which is how Dec 6 lost four
        # restarts in a row. Runs before the deferral check on purpose: deferral is exactly
        # the pressured case that needs containment first. Never raises; a minimal runtime
        # without the gateway package simply skips the hygiene.
        try:
            from gateway.cgroup_cleanup import maybe_contain_own_cgroup

            maybe_contain_own_cgroup()
        except ImportError:
            pass
        deferred = _memory_pressure_deferral(current=current)
        if deferred is not None:
            # Check BEFORE the lock: the incident's receipt was precisely this branch's
            # "an update is still running" refusal, raised while a wedged updater held
            # the lock and the gateway could not boot at all.
            print(deferred, file=sys.stderr, flush=True)
            return None
        # The marker alone first (a process the live update spawned runs under its claim and
        # inherits no checkout lock); install_root still names the checkout whose held lock
        # keeps a dead update's marker (R6: refused as held, never reclaimed).
        lock = UpdateLock(install_root=root, checkout_first=False)
        if not lock.acquire():
            raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
        try:
            # Under the launching update's own claim (its pid is our ancestor) a process it
            # spawned owes no tail: that obligation is the updater's.
            if not lock.acquired and read_live_update(install_root=root) is not None:
                if current:
                    return None
                # A process the update spawns before its dependencies are current (a restarted
                # gateway) would boot on a tree built for another interpreter. Sync — never the
                # tail, which is the updater's — then relaunch below into a current install.
                _sync_source_dependencies(root, arm=False)
                if not pm.venv_is_current(project_root=root):
                    # Relaunching would land back here and sync again, forever.
                    raise RuntimeError("dependency sync left this install out of date")
            else:
                # The tail mutates the checkout: ACQUIRE its lock (R2), never sample it. A free
                # marker over a held checkout lock is a killed update whose tree (its completion
                # child) still runs.
                if not lock.acquire_checkout(root):
                    raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
                _finish_source_update(root, current=current, pending=pending)
        finally:
            lock.release()
    python = resolve_store_python(root)
    if python is None:
        raise RuntimeError("source update has no managed Python; run `hermes pm install`")
    # Lexical identity, never resolve(): PM spells the store path through
    # HERMES_HOME (which may carry '..') while sys.executable arrives
    # normalized, so a raw compare re-execs every child forever (#122513). A
    # venv interpreter symlinked to the same binary is still a different
    # interpreter (its own sys.prefix) and must re-exec once.
    same = os.path.normcase(os.path.abspath(python)) == os.path.normcase(os.path.abspath(sys.executable))
    if not current or not same:
        publish_launchers(root)
        return _relaunch_target(root, python, same=same)
    _note_owed_tail_or_remember_verdict(root, owed_to_cli=owed_to_cli)
    return None


def _prepare_borrowed_launch(root: Path, owner: Path, *, current: bool) -> Path | None:
    """Launch a checkout that another data root owns (#123238).

    Dependency state is per data root, so a borrowing root -- a test's temporary
    ``HERMES_HOME``, a per-task home -- still gets an environment of its own, synced exactly
    as a process spawned under a live update syncs. The rest is the checkout's, and so the
    owner's: launchers, product builds, post-update maintenance, the install stamp and the
    owner's own update markers. None of it is armed, run or published from here, so a
    borrowing launch cannot rebind the shared launchers, rebuild products another root is
    serving, or race the owner's tail under a lock that lives in a different home.
    """
    import os
    import sys
    import pm
    from hermes_cli._launchers import resolve_store_python
    from hermes_cli.update_lock import UpdateLock

    if not current:
        lock = UpdateLock(install_root=root, checkout_first=False)  # R6, as in prepare_launch
        if not lock.acquire():
            raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
        try:
            _sync_source_dependencies(root, arm=False, borrowed_from=owner)
        finally:
            lock.release()
        if not pm.venv_is_current(project_root=root):
            # Relaunching would land back here and sync again, forever.
            raise RuntimeError("dependency sync left this install out of date")
    python = resolve_store_python(root)
    if python is None:
        raise RuntimeError("source update has no managed Python; run `hermes pm install`")
    same = os.path.normcase(os.path.abspath(python)) == os.path.normcase(os.path.abspath(sys.executable))
    return python if not current or not same else None


def _finish_source_update(root: Path, *, current: bool, pending: Path) -> None:
    """Sync dependencies when they are stale, then run the tail the marker still owes."""
    import sys
    from hermes_cli._early_recovery import _marker_owner_is_live
    from pm.environments import activation_environment

    if not current:
        # Existing markers guard liveness, never create the completion obligation.
        # Current post-sync verification children can boot under a live updater.
        legacy_markers = (root / ".update-incomplete", root / ".lazy-refresh-incomplete")
        if any(_marker_owner_is_live(marker) for marker in legacy_markers):
            raise RuntimeError("an update is still running; wait for it to exit, then relaunch Hermes")
        print("hermes: completing source-update dependencies...", file=sys.stderr, flush=True)
        completed = _tree_matches_completed_stamp(root)
        # ponytail: commit-only match; a product dir deleted by hand is rebuilt on demand
        # by its own entry point (the TUI/web freshness gates), not here.
        try:
            _sync_source_dependencies(root, arm=not completed)
        except Exception:
            # The pending marker is armed before this sync. A sync failure is
            # therefore an automatic completion failure too: without recording
            # it, every Desktop relaunch bypasses the retry backoff and starts
            # the same expensive repair again.
            if not completed:
                _record_completion_attempt(root, failed=True, inputs=_sync_inputs_digest(root))
            raise
        if completed:
            clear_completion(root)
            return
    elif _tree_matches_completed_stamp(root):
        # The stamp names HEAD, so the last install/update already built this tree:
        # a pending marker is a leftover from a previous home/install, not an
        # interrupted update, and owing nothing is quieter than announcing one.
        clear_completion(root)
        return
    else:
        print("hermes: finishing an interrupted source update...", file=sys.stderr, flush=True)
    # Sync commits the dependency generation, but a source update also owes
    # the product builds and the post-build maintenance -- the tail every
    # install and finished update shares (hermes_cli/source_completion.py).
    # Those builds need PM's selected interpreter with its dependencies
    # activated, so hand that file THIS interpreter and let it re-exec
    # itself, exactly as the installers do.
    desktop_app = root / "apps/desktop"
    desktop = ((desktop_app / "dist/index.html").is_file()
               or any((desktop_app / "release").glob("*")))
    # The tail's progress lines go to stderr: this is an automatic repair in
    # front of whatever command the user ran, and that command may be
    # emitting machine-readable stdout (a JSON probe, a piped query).
    from hermes_cli.update_custody import CustodyRefused, run

    # The completion child stays in this launch's checkout custody (POSIX: it inherits the lock
    # fd; Windows: created suspended and bound to the lock owner's kill-on-close job), so a
    # contender never sees the checkout free while it builds. A child the job refuses never runs:
    # the tail stays owed.
    try:
        code = run(
            [sys.executable, "-I", "-B", "-u",
             str(root / "hermes_cli/source_completion.py"),
             "--source", str(root), "--finish-update",
             *(("--desktop",) if desktop else ())],
            inherit_lock=True, cwd=root, env=activation_environment(root), stdout=sys.__stderr__,
        ).returncode
    except CustodyRefused as exc:
        print(f"hermes: {exc.reason}", file=sys.stderr, flush=True)
        code = 1
    if code != 0:
        _record_completion_attempt(root, failed=True)
        raise RuntimeError(
            "source update completion failed; run `hermes update` to finish it"
        )
    clear_completion(root)


def _sync_source_dependencies(root: Path, *, arm: bool, borrowed_from: Path | None = None) -> None:
    """Commit the tree's dependency generation; *arm* also owes the tail afterwards.

    *borrowed_from* names the data root that owns the checkout when this one only borrows
    it: the sync is this root's own, but the checkout's update markers stay the owner's.
    """
    import sys
    import pm
    from pm.client import ensure_tools_for_sync
    from pm.extras import first_generation_selection

    if borrowed_from is not None:
        print(f"hermes: preparing dependencies for this data root (the checkout's updates belong to "
              f"{borrowed_from})...", file=sys.stderr, flush=True)
    elif not arm:
        print("hermes: preparing dependencies for this update...", file=sys.stderr, flush=True)
    refuse_foreign_owned_venv(root)
    if arm:
        # Owed from before the sync commits: a crash between the commit and the
        # tail must leave the tail, not a "current" install with nothing built.
        arm_completion(root)
    # Main-era installs have no PM ledger; carry what their venv held.
    # Established PM installs retain their recorded extras and plugin union instead.
    extras = first_generation_selection(root)
    # Same order as `hermes update`: an interrupted update or a hand-run
    # `git pull` leaves this tree's lockfile ahead of the installed tools.
    ensure_tools_for_sync()
    pm.sync_venv(extras, explicit=True, project_root=root, evict_incompatible_plugins=True)
    collect_superseded_generations(root)
    if borrowed_from is not None:
        return  # The checkout's markers describe the owner's environment, not this one.
    # These can predate the swap. Once PM commits the replacement they
    # must not make early recovery immediately rebuild it a second time.
    for name in (".update-incomplete", ".lazy-refresh-incomplete"):
        (root / name).unlink(missing_ok=True)


def relaunch_command(
    python: Path, root: Path, argv: list[str], original: list[str], module: str | None,
) -> list[str]:
    """Re-enter the same script/module/launcher with the managed interpreter.

    An old venv may use a different Python ABI. Do not add the new generation
    to that interpreter, and do not depend on its obsolete editable finder.
    """
    # Preserve interpreter options, not application flags with the same names.
    options: list[str] = []
    index = 1
    while index < len(original):
        option = original[index]
        if option in ("-c", "-m", "--", "-") or not option.startswith("-"):
            break
        options.append(option)
        index += 1
        if option in ("-W", "-X") and index < len(original):
            options.append(original[index])
            index += 1
    # _hermes_relaunched marks the child this starts (not processes it spawns) for _relaunch_target;
    # a restore re-execs sys.orig_argv and keeps it, which is why that guard re-checks currency.
    prefix = (f"import sys, runpy; sys.path.insert(0, {str(root)!r}); sys.argv = {argv!r}; "
              "sys._hermes_relaunched = True; ")
    if argv[0] == "-m" and original[index:index + 1] == ["-m"]:
        # Python is still locating the module (a package's __init__ imported the bootstrap):
        # argv[0] is "-m" and __main__ has no spec yet, so the module name is on the command line.
        module = original[index + 1]
    if argv[0] == "-c":
        body = f"exec({original[index + 1]!r})"
    elif module and module != "__main__":
        body = f"runpy.run_module({module!r}, run_name='__main__', alter_sys=True)"
    else:
        # distlib .exe launchers are executable zip files with __main__, not
        # importable modules named '__main__'. run_path handles both shapes.
        body = f"runpy.run_path({str(Path(argv[0]).absolute())!r}, run_name='__main__')"
    return [str(python), *options, "-I", "-c", prefix + body]


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermes_cli.venv_sync")
    parser.add_argument("--project-root", default=None)
    parser.add_argument(
        "--check", action="store_true", help="report; change nothing"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    result = sync(
        Path(args.project_root) if args.project_root else None, check=args.check
    )

    if args.json:
        print(json.dumps(result))
    else:
        detail = f" ({result['detail']})" if result.get("detail") else ""
        print(f"venv sync: {result['state']}{detail}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
