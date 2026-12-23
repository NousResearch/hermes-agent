"""Golden comparison of the home and identity passes over every pair the driver exercised.

Reference gap: the published lineages hold NO pair for boot-record, setup-adopt, returning-user or
welcome-guest (the driver never ran those passes' triggers: no guided onboarding, no keyless
free-model guest, no bootstrap). Those passes are validated only by their hand-built tests;
`test_reference_gap` keeps that fact visible instead of counting empty parametrizations.
"""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.passes import (
    dotenv_start,
    home_ensure,
    install_identity,
    plan,
    seed_profile_env,
    stock_persona,
)
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine

MODULES = {
    "home-ensure": home_ensure, "stock-persona": stock_persona, "dotenv-start": dotenv_start,
    "seed-profile-env": seed_profile_env, "install-identity": install_identity,
}
NO_REFERENCE = ("boot-record", "setup-adopt", "returning-user", "welcome-guest")
# Owner ruling D2: the runtime directories are created as the release creates them.
DURABLE = [".", "cron", "sessions", "memories", "pairing", "hooks", "skills",
           "logs", "logs/curator", "image_cache", "audio_cache"]
OWNED = {
    "home-ensure": [harness.Owned(p, metadata=True) for p in DURABLE],
    "stock-persona": [harness.Owned("SOUL.md", metadata=True)],
    # No reference stage holds a `.env` the startup repair changes (harness.witnesses is empty); the TO
    # changes of `.env` at 0.21.4 and 0.21.6 are config-migration's and relay-exporters' edits. The
    # golden is a no-write proof against FROM; the repair itself is proved by hand-built inputs.
    "dotenv-start": [],
    # No reference stage has a named profile without `.env` (no witness): the pass must not write.
    "seed-profile-env": [],
    # The minted id is random: the case injects the reference's id as the machine's uuid4.
    "install-identity": [harness.Owned("install_id", metadata=True),
                         harness.Owned(".install_id.lock", metadata=True)],
}
ENGINE = [harness.Owned(".upgrade", metadata=True), harness.Owned(".upgrade/**", metadata=True)]


def machine(**changes) -> Machine:
    # The reference lineages were built with umask 022, no switches and outside a container.
    base = replace(Machine.current(), umask=0o022, hermes_env=lambda _: None, host_file=lambda _: None)
    return replace(base, **changes)


def apply(root: Path, after: str, pass_id: str, m: Machine | None = None) -> list[bool]:
    module = MODULES[pass_id]
    binding = replace(module.BINDING, machine=m or machine())
    registry = Registry(plan.PLANS, plan.PASSES, {pass_id: binding}, module.VARIANTS)
    before = RELEASES[RELEASES.index(after) - 1]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(before, after, registry.steps(after))], reporter=reporter,
                 evidence=detect(installation))
    assert not result.owed, result.owed
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


CASES = [
    (pass_id, *pair)
    for pass_id in MODULES
    for target in RELEASES[1:]
    for pair in harness.pass_pairs(pass_id, target)
]


@dataclass(frozen=True)
class InHome(harness.Owned):
    """Ownership of a path in one home only (Difference.home: "root" or "profile:<name>")."""

    home: str = "root"

    def includes(self, d, column: str = "") -> bool:
        return d.home == self.home and super().includes(d, column)


def _soul_home(key: str) -> str | None:
    if key == "SOUL.md":
        return "root"
    parts = key.split("/")
    return f"profile:{parts[1]}" if len(parts) == 3 and parts[0] == "profiles" and parts[2] == "SOUL.md" \
        else None


def owned(pass_id: str, lineage: str, before: str, after: str) -> list[harness.Owned]:
    if pass_id != "stock-persona":
        return OWNED[pass_id]
    # config-migration rung 41 removes the roster protocol section from SOUL.md in the same
    # stage (v2026.9.7 hermes_cli/config_migrations.py:534; PASSES.md section 6). A file that
    # carries it is a customized persona, which this pass leaves exactly as it was: only THAT
    # home's SOUL.md is left to the untouched comparison, every other home's is still owned.
    source, target = harness.expected(lineage, before), harness.expected(lineage, after)
    customized = {_soul_home(k) for k, e in source.items()
                  if _soul_home(k) and "## Messaging other agents" in (e.get("text") or "")}
    homes = {_soul_home(k) for k in (*source, *target)} - {None}
    return [InHome("SOUL.md", metadata=True, home=h) for h in sorted(homes - customized)]


@pytest.mark.parametrize("pass_id,lineage,before,after", CASES)
def test_golden(tmp_path, pass_id, lineage, before, after):
    root = harness.stage(lineage, before, tmp_path)
    m = None
    if pass_id == "install-identity":
        minted = (harness.expected(lineage, after).get("install_id") or {}).get("text") or ""
        m = machine(new_uuid_hex=lambda: minted.strip() or "0" * 32)
    apply(root, after, pass_id, m)
    mine = owned(pass_id, lineage, before, after)
    if mine:
        harness.assert_owned_matches(root, lineage, after, owned=mine)
    harness.assert_rest_untouched(root, lineage, before, owned=[*mine, *ENGINE])
    # A second run finds nothing to do.
    assert all(apply(root, after, pass_id, m))


def test_reference_gap():
    """Not a validation: records that no published pair exercises these passes."""
    for pass_id in NO_REFERENCE:
        assert not any(harness.pass_pairs(pass_id, t) for t in RELEASES[1:]), pass_id


def _machine(pass_id: str, lineage: str, after: str) -> Machine | None:
    if pass_id != "install-identity":
        return None
    minted = (harness.expected(lineage, after).get("install_id") or {}).get("text") or ""
    return machine(new_uuid_hex=lambda: minted.strip() or "0" * 32)


def _intent_seq(root: Path, after: str, pass_id: str, m: Machine | None) -> int | None:
    probe = root.parent / (root.name + "-probe")
    shutil.copytree(root, probe, symlinks=True)
    try:
        apply(probe, after, pass_id, m)
        journal = probe / ".upgrade" / "journal.jsonl"
        if not journal.exists():
            return None
        records = [json.loads(line) for line in journal.read_text().splitlines()]
        seqs = [r["seq"] for r in records if r["type"] == "COMMIT_INTENT" and r["data"]["operations"]]
        return seqs[0] if seqs else None
    finally:
        shutil.rmtree(probe)


# Passes whose published pairs never write (test_golden proves the no-write): no commit intent
# exists to crash after, so the crash comparison has no golden subject; their crash recovery is
# tested on hand-built inputs instead (test_home_ensure.py, test_soul_and_dotenv.py,
# test_seed_profile_env.py). The same holds for the passes without any published pair
# (NO_REFERENCE): test_setup_profile.py and test_welcome_guest.py; boot-record never writes.
NO_WRITING_PAIR = ("dotenv-start", "home-ensure", "seed-profile-env")


@pytest.mark.parametrize("pass_id", sorted(set(MODULES) - set(NO_WRITING_PAIR)))
def test_golden_after_recovery(tmp_path, pass_id):
    """Once per pass (docs/ROUTINES.md, Crash): a process killed right after the commit intent, on
    the first published pair where the pass writes, recovers to the same golden result as an
    uninterrupted run (owned data against TO, the rest against FROM)."""
    for _, lineage, before, after in (c for c in CASES if c[0] == pass_id):
        case = tmp_path / f"{lineage}-{after}"
        case.mkdir()
        root = harness.stage(lineage, before, case)
        m = _machine(pass_id, lineage, after)
        seq = _intent_seq(root, after, pass_id, m)
        if seq is None:
            shutil.rmtree(case, ignore_errors=True)
            continue
        uuid = m.new_uuid_hex() if m is not None else ""
        code = ("import sys; from pathlib import Path; import test_golden_home as g; "
                "g.apply(Path(sys.argv[1]), sys.argv[2], sys.argv[3], "
                "g.machine(new_uuid_hex=lambda: sys.argv[4]) if sys.argv[4] else None)")
        child = subprocess.run(
            [sys.executable, "-c", code, str(root), after, pass_id, uuid], cwd=Path(__file__).parent,
            capture_output=True, timeout=300,
            env={**os.environ, "HERMES_UPGRADE_CRASH_AFTER": str(seq), "PYTHONPATH": os.pathsep.join(
                [str(Path(__file__).parent), str(Path(__file__).resolve().parents[2] / "golden")])})
        assert child.returncode == 70, child.stderr.decode()[-2000:]
        result = recover(discover(root), reporter=Mock(spec=Reporter))
        assert result is not None and result.outcome == "completed"
        mine = owned(pass_id, lineage, before, after)
        if mine:
            harness.assert_owned_matches(root, lineage, after, owned=mine)
        harness.assert_rest_untouched(root, lineage, before, owned=[*mine, *ENGINE])
        return
    pytest.fail(f"{pass_id}: no published pair writes; list it in NO_WRITING_PAIR")
