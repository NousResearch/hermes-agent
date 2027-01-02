"""Stable runs on the default branch, so every lane must be told which commit to test."""
import re
from pathlib import Path

from ruamel.yaml import YAML

from scripts.releases.resume import OVERLAY_CALLERS, TESTED_COMMIT_CALLERS
from tests.ci.workflow_steps import is_checkout

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github/workflows"
LOCAL_CALL = re.compile(r"^\./\.github/workflows/(?P<name>[^/@]+)$")

# Reusable workflows that already named their commit input before this contract.
EXISTING_INPUT = {"pm-bundle.yml": "ref", "desktop-bundle-smoke.yml": "sha"}

# Reusable workflows that admit the claim themselves (via scripts.releases.stable verify)
# and check out the admitted SHA from validate rather than trusting an unverified commit input.
CLAIM_ADMITTING = frozenset({
    "desktop-bundled-release.yml",
    "desktop-release-light.yml",
    "desktop-release-linux.yml",
    "desktop-release-win32-bundle.yml",
    "desktop-release-publish.yml",
})
SKIP_COMMIT_THREADING = frozenset({"stable-release.yml", *CLAIM_ADMITTING})

# Checkouts that deliberately follow the controller (default-branch) tree, with the reason.
CONTROLLER_CHECKOUTS: dict[tuple[str, str], str] = {
    ("install-e2e.yml", "prepare-inputs[0]"): (
        "shared cache preparation only runs when the resolved candidate equals the controller SHA"
    ),
    ("install-e2e.yml", "pick-releases[1]"): (
        "the baseline picker is support policy, not code under test: a rerun of an older"
        " candidate must sample the same supported releases (v1.0.0 floor) as a fresh run"
    ),
}


def load(name: str) -> dict:
    return YAML(typ="base").load((WORKFLOWS / name).read_text(encoding="utf-8"))


def local_calls(doc: dict):
    for job_name, job in (doc.get("jobs") or {}).items():
        match = LOCAL_CALL.match(job.get("uses", ""))
        if match:
            yield job_name, job, match["name"]


def reachable(root: str = "stable-release.yml") -> dict[str, dict]:
    seen: dict[str, dict] = {}
    pending = [root]
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen[name] = load(name)
        pending.extend(called for _, _, called in local_calls(seen[name]))
    return seen


def commit_input(name: str) -> str:
    return EXISTING_INPUT.get(name, "commit")


def test_every_reusable_lane_accepts_a_commit():
    for name, doc in reachable().items():
        if name in SKIP_COMMIT_THREADING:
            continue  # The controller, and workflows that admit the claim themselves.
        inputs = (doc["on"]["workflow_call"] or {}).get("inputs") or {}
        assert commit_input(name) in inputs, f"{name} cannot be told which commit to test"


def test_claim_admitting_workflows_verify_custody_and_checkout_admitted_sha():
    for name in CLAIM_ADMITTING - {"desktop-bundled-release.yml"}:
        doc = load(name)
        validate = doc["jobs"]["validate"]
        assert any("scripts.releases.stable verify" in step.get("run", "") for step in validate["steps"]), name
        for job_name, job in doc["jobs"].items():
            if job_name in {"validate", "stable-phase-result"} or "uses" in job:
                continue
            checkouts = [step for step in job.get("steps") or [] if is_checkout(step)]
            assert checkouts, f"{name}:{job_name} has no checkout"
            for step in checkouts:
                ref = (step.get("with") or {}).get("ref", "")
                if ref == "${{ github.sha }}":
                    # Controller-only: it handles what a commit claim's unreviewed build left behind.
                    assert "startsWith(inputs.tag, 'commit.')" in job["if"], f"{name}:{job_name}"
                    continue
                assert "needs.validate.outputs.sha" in ref, f"{name}:{job_name} checks out {ref!r}"


def test_every_call_forwards_the_commit():
    for name, doc in reachable().items():
        for job_name, job, called in local_calls(doc):
            if called in CLAIM_ADMITTING:
                continue  # Admits the claim itself and checks out the admitted SHA.
            key = commit_input(called)
            assert key in (job.get("with") or {}), f"{name}:{job_name} does not pass {key} to {called}"
            if name not in SKIP_COMMIT_THREADING:
                # A nested call must pass its own commit down. An empty or hard-coded value
                # would silently test the controller tip.
                value = job["with"][key]
                assert "inputs.commit" in value, f"{name}:{job_name} passes {value!r} to {called}"


def test_every_checkout_follows_the_commit_input():
    for name, doc in reachable().items():
        if name in SKIP_COMMIT_THREADING:
            continue
        key = commit_input(name)
        for job_name, job in (doc.get("jobs") or {}).items():
            for index, step in enumerate(job.get("steps") or []):
                if not is_checkout(step):
                    continue
                if (name, f"{job_name}[{index}]") in CONTROLLER_CHECKOUTS:
                    continue
                ref = (step.get("with") or {}).get("ref", "")
                assert f"inputs.{key}" in ref, f"{name}:{job_name}[{index}] checks out {ref or 'the default sha'}"


OVERLAY = "${{ needs.admit.outputs.test-commit || needs.admit.outputs.commit }}"


def test_stable_release_calls_pass_the_admitted_commit():
    jobs = load("stable-release.yml")["jobs"]
    for job_name, job, called in local_calls({"jobs": jobs}):
        if called in CLAIM_ADMITTING:
            continue
        value = job["with"][commit_input(called)]
        # A retry's test overlay (release.py retry --test-ref) reaches only the source test
        # callers; every build and package-bound test keeps the admitted release commit.
        expected = (OVERLAY if job_name in OVERLAY_CALLERS else "${{ needs.admit.outputs.commit }}")
        assert value == expected, f"{job_name}: {value}"
        # Package-bound callers keep `commit` and take the overlay's test code separately.
        tested = job["with"].get("tested-commit")
        assert (tested == "${{ needs.admit.outputs.test-commit }}") == (job_name in TESTED_COMMIT_CALLERS), job_name
        needs = job.get("needs", [])
        assert "admit" in ([needs] if isinstance(needs, str) else needs), f"{job_name} reads admit without needing it"


# Groups that name the run keep a stable run away from pushes to the same branch.
RUN_SCOPED = ("github.run_id", ("inputs.commit", "inputs.release"))
# docker.yml keys its group on the release phase, which a push never uses.
PHASE_SCOPED = {"docker.yml": "inputs.release-phase"}


def test_no_lane_shares_a_concurrency_group_with_pushes_to_the_default_branch():
    for name, doc in reachable().items():
        if name in SKIP_COMMIT_THREADING:
            continue
        blocks = [("workflow", doc.get("concurrency"))]
        blocks += [(job_name, job.get("concurrency")) for job_name, job in (doc.get("jobs") or {}).items()]
        for where, block in blocks:
            group = block.get("group", "") if isinstance(block, dict) else block or ""
            if not group:
                continue
            if name in PHASE_SCOPED:
                assert PHASE_SCOPED[name] in group, f"{name}:{where} group {group!r}"
                continue
            needed, scopes = RUN_SCOPED
            assert needed in group and any(scope in group for scope in scopes), \
                f"{name}:{where} group {group!r} would share main's group with a push"


# Uses of the triggering ref or SHA that are not a commit under test, with the reason each is safe.
CONTROLLER_REFERENCES = (
    ("needs.pick-releases.outputs.candidate == github.sha", "only warm caches for the triggering commit"),
    ("github.event_name == 'push'", "a stable run is a workflow_dispatch, so push-only steps skip"),
    ("-${{ github.sha }}", "artifact display name, unique per run"),
    ("description:", "input documentation"),
    ("HEAD_REF:", "label on the lint summary"),
    ("key: visual-baselines-${{ github.ref_name }}", "restores main's baselines and never writes them for a stable run"),
    ("GITHUB_SHA=$(git rev-parse HEAD)", "desktop-perf stamps each benchmarked checkout with its own commit"),
    ("inputs.ref == github.sha", "saves candidates only for the triggering commit, so a stable claim never writes"),
    ("(inputs.channel-build != '' || startsWith(inputs.tag, 'commit.')) && inputs.controller-sha",
     "smoke tests a staged channel or commit-claim artifact with the controller's scripts"),
    ("cancel-in-progress: ${{ inputs.release != true &&", "only decides whether a side-branch dispatch supersedes its predecessor; a stable run short-circuits on inputs.release"),
)
FALLBACK = re.compile(r"inputs\.(commit|ref|sha) \|\|")
REFERENCE = re.compile(r"GITHUB_SHA|github\.sha|github\.ref_name|github\.ref\b|GITHUB_REF")


def test_no_lane_uses_the_controller_commit_as_the_commit_under_test():
    for name in reachable():
        if name in SKIP_COMMIT_THREADING:
            continue
        for number, line in enumerate((WORKFLOWS / name).read_text(encoding="utf-8").splitlines(), 1):
            text = line.strip()
            if text.startswith(("#", "group:")) or not REFERENCE.search(text):
                continue
            if FALLBACK.search(text) or "inputs.commit" in text:
                continue
            assert any(allowed in text for allowed, _reason in CONTROLLER_REFERENCES), \
                f"{name}:{number} uses the triggering ref or SHA: {text}"


TESTED_COMMIT_WORKFLOWS = ("install-e2e.yml", "install-e2e-windows-bundled.yml", "install-e2e-macos-bundled.yml",
                           "install-e2e-run.yml", "install-e2e-windows-run.yml", "install-e2e-macos-run.yml")


def test_a_test_overlay_reaches_every_install_e2e_checkout_but_never_the_package_identity():
    """`tested-commit` (release.py retry --test-ref) replaces the test code every install-e2e
    and signed-package job checks out; HERMES_TESTED_COMMIT, which the packaged legs compare
    with the packages' commit, stays the release commit."""
    for name in TESTED_COMMIT_WORKFLOWS:
        doc = load(name)
        assert "tested-commit" in doc["on"]["workflow_call"]["inputs"], name
        env = str((doc.get("env") or {}).get("HERMES_TESTED_COMMIT", "inputs.commit"))
        assert "tested-commit" not in env, name
        for job_name, job in (doc.get("jobs") or {}).items():
            for step in job.get("steps") or []:
                if is_checkout(step) and "inputs.commit" in str((step.get("with") or {}).get("ref", "")):
                    assert "inputs.tested-commit ||" in step["with"]["ref"], f"{name}:{job_name}"
            if str(job.get("uses", "")).startswith("./.github/workflows/install-e2e"):
                assert job["with"]["tested-commit"] == "${{ inputs.tested-commit }}", f"{name}:{job_name}"
