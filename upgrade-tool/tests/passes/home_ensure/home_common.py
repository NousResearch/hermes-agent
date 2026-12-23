"""Shared runner for the home and identity pass tests: one pass, one migration, injected machine."""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import (
    boot_record,
    dotenv_start,
    home_ensure,
    install_identity,
    plan,
    returning_user,
    seed_profile_env,
    setup_adopt,
    stock_persona,
    welcome_guest,
)
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

MODULES = {
    "home-ensure": home_ensure, "stock-persona": stock_persona, "dotenv-start": dotenv_start,
    "seed-profile-env": seed_profile_env, "boot-record": boot_record,
    "install-identity": install_identity, "setup-adopt": setup_adopt, "returning-user": returning_user,
    "welcome-guest": welcome_guest,
}


def machine(env: dict[str, str] | None = None, hosts: dict[str, bytes] | None = None, **changes) -> Machine:
    """No switches and no container unless given; the reference lineages used umask 022."""
    env, hosts = env or {}, hosts or {}
    base = replace(
        Machine.current(), umask=0o022, hermes_env=lambda name: env.get(name),
        host_file=lambda name: hosts.get(name),
    )
    return replace(base, **changes)


def apply(root: Path, target: str, pass_id: str, m: Machine | None = None, *, owed_ok: bool = False,
          more_holds: tuple = (), before: tuple = ()):
    """Run one pass as the migration into ``target``; return (skipped flags, owed entries).
    ``more_holds`` adds engine holds (a fixture-held profile, owner ruling D7); ``before`` adds
    engine steps ahead of the pass (an earlier pass's staged work in the same transaction)."""
    module = MODULES[pass_id]
    m = m or machine()
    binding = replace(module.BINDING, machine=m)
    # Holds and notices that read machine facts get the injected machine too.
    holds = {pass_id: module.holds(m)} if hasattr(module, "holds") else None
    predicates = module.notices(m) if hasattr(module, "notices") else getattr(module, "NOTICES", {})
    registry = Registry(
        plan.PLANS, plan.PASSES, {pass_id: binding}, module.VARIANTS, holds,
        notice_rows=plan.NOTICES, notice_predicates=predicates,
    )
    source = RELEASES[RELEASES.index(target) - 1]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    migration = Migration(source, target, (*before, *registry.steps(target)),
                          notices=registry.notices(target), holds=(*registry.holds(target), *more_holds))
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    if not owed_ok:
        assert not result.owed, result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], list(result.owed)


def crash_after_intent(root: Path, target: str, pass_id: str, env: dict[str, str] | None = None) -> None:
    """Kill a child right after its commit intent is fsynced, then recover in this process.

    A copy of the untouched installation is run first to learn the intent's journal sequence.
    ``env`` is the machine's switches (``machine(env)``), in the probe and the child alike.
    """
    assert not (root / ".upgrade").exists()
    probe = root.parent / (root.name + "-probe")
    shutil.copytree(root, probe, symlinks=True)
    apply(probe, target, pass_id, machine(env), owed_ok=True)
    records = [json.loads(line) for line in (probe / ".upgrade" / "journal.jsonl").read_text().splitlines()]
    shutil.rmtree(probe)
    (intent,) = [r["seq"] for r in records if r["type"] == "COMMIT_INTENT"]
    code = (
        "import json, sys; from pathlib import Path; from home_common import apply, machine; "
        "apply(Path(sys.argv[1]), sys.argv[2], sys.argv[3], machine(json.loads(sys.argv[4])), owed_ok=True)"
    )
    child = subprocess.run(
        [sys.executable, "-c", code, str(root), target, pass_id, json.dumps(env or {})],
        cwd=Path(__file__).parent, capture_output=True, timeout=120,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2] / "golden")]),
            "HERMES_UPGRADE_CRASH_AFTER": str(intent)},
    )
    assert child.returncode == 70, child.stderr.decode()[-2000:]
    result = recover(discover(root), reporter=Mock(spec=Reporter))
    assert result and result.outcome == "completed"
