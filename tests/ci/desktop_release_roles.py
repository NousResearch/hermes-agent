"""Find desktop release workflow jobs by what they do, not by their ids.

Job ids in desktop-bundled-release.yml change whenever the build graph is
reshaped (one ``build-win32-commit`` job became four per-arch legs). Tests that
index ``jobs['build-win32-x64-commit']`` break on every such rename while the
property they protect still holds. These lookups key each role on a stable
structural fact: the action a job uses, the receipt it stages, the jobs it
needs. A lookup that finds no match or more than one fails loudly, so a real
graph change cannot silently empty a test.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import hermes_yaml

from scripts.releases.desktop_targets import TARGETS
from scripts.releases.job_groups import JOB_GROUPS

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "desktop-bundled-release.yml"
SMOKE_WORKFLOW = "./.github/workflows/desktop-bundle-smoke.yml"
BUILD_CACHE_ACTION = "./.github/actions/desktop-build-cache"
SHA = "a" * 40
CANARY_TAG = "canary.20260818T101010Z-v0.28.0"
# Native build targets per platform, from the one release-side definition.
PLATFORM_ARCHES = {platform: tuple(a for p, a in TARGETS if p == platform) for platform, _ in TARGETS}
PLATFORMS = tuple(PLATFORM_ARCHES)
NATIVE_TARGETS = tuple(f"{platform}-{arch}" for platform, arch in TARGETS)
LINUX_TARGETS = tuple(group for group in JOB_GROUPS if group.startswith("linux-"))
# The release branch may write the shared dependency cache; commit and channel
# builds run unreviewed inputs and may only read it.
_MODE_BY_CACHE = {"write": "release", "read": "commit"}


def load(path: Path = WORKFLOW) -> dict:
    return hermes_yaml.safe_load(path.read_text(encoding="utf-8-sig"))


def needs_of(job: dict) -> list[str]:
    needs = job.get("needs") or []
    return [needs] if isinstance(needs, str) else list(needs)


def _only(matches: list[str], role: str) -> str:
    assert len(matches) == 1, f"expected exactly one {role} job, found {matches}"
    return matches[0]


def _build_legs(jobs: dict) -> dict[tuple[str, str], str]:
    legs: dict[tuple[str, str], str] = {}
    for name, job in jobs.items():
        if not any(step.get("uses") == BUILD_CACHE_ACTION for step in job.get("steps", [])):
            continue
        (target,) = [row["label"] for row in job["strategy"]["matrix"]["target"]]
        key = (target, _MODE_BY_CACHE[job["cache-mode"]])
        assert key not in legs, f"{name} and {legs[key]} both build {key}"
        legs[key] = name
    return legs


def native_builds(jobs: dict) -> dict[tuple[str, str], str]:
    """``(target, "release" | "commit")`` -> id of that native build leg."""
    legs = {key: name for key, name in _build_legs(jobs).items() if key[0] not in LINUX_TARGETS}
    assert {target for target, _ in legs} == set(NATIVE_TARGETS), legs
    assert len(legs) == 2 * len(NATIVE_TARGETS), legs
    return legs


def linux_builds(jobs: dict) -> dict[str, str]:
    """Linux target -> its one build job, which only tag builds run."""
    legs = {key: name for key, name in _build_legs(jobs).items() if key[0] in LINUX_TARGETS}
    assert set(legs) == {(target, "release") for target in LINUX_TARGETS}, legs
    return {target: name for (target, _mode), name in legs.items()}


def selection_gates(jobs: dict) -> dict[str, str]:
    """target -> the job that turns "one trust branch ran" into one result."""
    legs = native_builds(jobs)
    gates = {}
    for target in NATIVE_TARGETS:
        pair = {legs[(target, "release")], legs[(target, "commit")]}
        gates[target] = _only([name for name, job in jobs.items() if pair <= set(needs_of(job))],
                              f"{target} selection gate")
    return gates


def _smoke_callers(jobs: dict) -> dict[str, str]:
    callers: dict[str, str] = {}
    for name, job in jobs.items():
        if job.get("uses") == SMOKE_WORKFLOW:
            target = f"{job['with']['platform']}-{job['with']['arch']}"
            assert target not in callers, f"{name} and {callers[target]} both smoke {target}"
            callers[target] = name
    return callers


def smoke_callers(jobs: dict) -> dict[str, str]:
    """target -> the job that calls the reusable gating native smoke for it."""
    callers = {target: name for target, name in _smoke_callers(jobs).items() if target not in LINUX_TARGETS}
    assert set(callers) == set(NATIVE_TARGETS), callers
    return callers


def linux_smoke_callers(jobs: dict) -> dict[str, str]:
    """Linux target -> the job that calls the diagnostic AppImage smoke for it."""
    callers = {target: name for target, name in _smoke_callers(jobs).items() if target in LINUX_TARGETS}
    assert set(callers) == set(LINUX_TARGETS), callers
    return callers


def _stages(job: dict, receipt: str) -> bool:
    return any("scripts.releases.handoff stage" in step.get("run", "")
               and re.search(rf"--name\s+{re.escape(receipt)}\b", step["run"])
               for step in job.get("steps", []))


def workflow_jobs(name: str) -> dict:
    """Load the ``jobs`` mapping of a workflow under ``.github/workflows/``."""
    return load(ROOT / ".github/workflows" / name)["jobs"]


def universal_assembler(jobs: dict) -> str:
    return _only([name for name, job in jobs.items() if _stages(job, "windows-universal")],
                 "universal bundle assembly")


def termux_builds(jobs: dict) -> dict[str, str]:
    """``"release" | "commit"`` -> id of that Termux .deb build trust branch."""
    legs: dict[str, str] = {}
    for name, job in jobs.items():
        if needs_of(job) != ["validate"] or not _stages(job, "termux"):
            continue
        mode = _MODE_BY_CACHE[job["cache-mode"]]
        assert mode not in legs, f"{name} and {legs[mode]} both build termux ({mode})"
        legs[mode] = name
    assert set(legs) == {"release", "commit"}, legs
    return legs


def commit_claim_stagers(jobs: dict) -> dict[str, str]:
    """target (or ``"termux"``) -> fresh controller-only job that records/stages a commit claim."""
    stagers: dict[str, str] = {}
    expected = set(NATIVE_TARGETS) | {"termux"}
    for name, job in jobs.items():
        downloads = [step for step in job.get("steps", [])
                     if str(step.get("uses", "")).startswith("actions/download-artifact@")
                     and (step.get("with") or {}).get("artifact-ids") == "${{ env.COMMIT_ARTIFACT_ID }}"]
        if not downloads:
            continue
        env_target = (job.get("env") or {}).get("TARGET")
        target = env_target if env_target in NATIVE_TARGETS else "termux"
        assert target not in stagers, f"{name} and {stagers[target]} both stage commit claim {target}"
        stagers[target] = name
    assert set(stagers) == expected, stagers
    return stagers


def termux_builder(jobs: dict) -> str:
    """The Termux selection gate that turns one trust branch into one job result."""
    pair = set(termux_builds(jobs).values())
    return _only([name for name, job in jobs.items() if pair <= set(needs_of(job))], "termux deb gate")


def _renders(job: dict, flag: str) -> bool:
    return any("render-builds-table.py" in step.get("run", "") and flag in step["run"]
               for step in job.get("steps", []))


def channel_publisher(jobs: dict) -> str:
    return _only([name for name, job in jobs.items() if _renders(job, "--channel-build")],
                 "channel publisher")


def commit_summary(jobs: dict) -> str:
    return _only([name for name, job in jobs.items() if _renders(job, "--summary-commit")],
                 "commit build summary")


def phase_result(jobs: dict) -> str:
    """The stable-phase verdict: the job that judges every phase job's result."""
    return _only([name for name, job in jobs.items()
                  if any("RELEASE_NEEDS" in (step.get("env") or {})
                         and "phase_jobs" in step.get("run", "")
                         for step in job.get("steps", []))], "stable phase result")


def stage_step(job: dict, *, channel: bool = False) -> dict:
    """The step that stages this job's receipt, for a channel or tag/commit build."""
    flag = "--channel-request" if channel else "--commit-build"
    (step,) = [step for step in job["steps"]
               if "scripts.releases.handoff stage" in step.get("run", "") and flag in step["run"]]
    return step


def credential_gate(job: dict) -> dict:
    """The step that refuses to build when signing credentials are missing."""
    (step,) = [step for step in job["steps"]
               if step.get("env") and re.search(r"::error::required .*missing", step.get("run", ""))]
    return step


# Dispatch shapes that produce downloadable artifacts, keyed by trust branch.
DOWNLOADABLE_DISPATCHES = {
    "candidate": {"tag": "v0.28.0", "upload_release": False, "build_commit": "", "channel": "",
                  "release-phase": "candidate", "jobs": ",".join(JOB_GROUPS)},
    "commit": {"tag": "", "upload_release": False, "build_commit": SHA, "channel": "",
               "release-phase": "", "jobs": ",".join(JOB_GROUPS)},
    "channel": {"tag": "", "upload_release": False, "build_commit": SHA, "channel": "preview",
                "release-phase": "", "jobs": ",".join(JOB_GROUPS)},
}
# A dry build: nothing leaves the runner.
DRY_DISPATCH = {"tag": "v0.28.0", "upload_release": False, "build_commit": "", "channel": "",
                "release-phase": "", "jobs": ",".join(JOB_GROUPS)}


def admitted(names, *, channel=False):
    """Needs rows for jobs that all succeeded after validate admitted every group."""
    outputs = {"sha": SHA, **{group: "true" for group in JOB_GROUPS}}
    if channel:
        outputs["channel-build"] = "b" * 32
    return {name: {"result": "success", "outputs": dict(outputs)} for name in names}


def evaluate(expression, inputs, needs, *, cancelled=False, failed=False, job_if=True, github=None, env=None,
             steps=None):
    """Evaluate the workflow expression subset, including Actions' implicit success.

    This is not a scheduler simulation; native Actions still owns cancellation
    and skipped-ancestor propagation. Requiring a status function prevents an
    implicit success() from suppressing consumers of the skipped trust branch.
    ``job_if`` judges implicit success by the needs' results; a step ``if``
    (``job_if=False``) judges it by whether an earlier step ``failed``.
    """
    expression = str(expression).strip().removeprefix('${{').removesuffix('}}').strip()
    if not re.search(r'\b(always|cancelled|success|failure)\(', expression):
        if cancelled or failed:
            return False
        if job_if and any(row.get('result') != 'success' for row in needs.values()):
            return False

    def value(match):
        bits = match[0].split('.')
        result = {'inputs': inputs, 'needs': needs, 'github': github or {}, 'env': env or {}, 'steps': steps or {}}
        for bit in bits:
            result = result.get(bit, '') if isinstance(result, dict) else ''
        return repr(result)

    expression = re.sub(r'\b(?:inputs|needs|github|env|steps)(?:\.[\w-]+)+', value, expression)
    expression = expression.replace('&&', ' and ').replace('||', ' or ')
    expression = re.sub(r'!(?!=)', ' not ', expression)
    expression = re.sub(r'\btrue\b', 'True', expression)
    expression = re.sub(r'\bfalse\b', 'False', expression)
    return eval('(' + expression.strip() + ')', {'__builtins__': {}}, {  # noqa: S307 -- evaluates the repo's own workflow if: expressions, rewritten to Python, with no builtins
        'always': lambda: True, 'cancelled': lambda: cancelled,
        'success': lambda: not (cancelled or failed), 'failure': lambda: failed,
        'contains': lambda value, needle: needle in value,
        'startsWith': lambda value, prefix: str(value).startswith(prefix),
        # Expression strings reach eval already rewritten (true -> True), so read them as literals.
        'fromJSON': ast.literal_eval,
    })


def gate(expression, inputs, needs, **options) -> bool:
    return bool(evaluate(expression, inputs, needs, **options))
