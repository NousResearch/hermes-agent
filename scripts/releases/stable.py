"""Stable release admission, signed-package transitions and final release receipt."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote, urlsplit

from hermes_cli.update_channel import STABLE_TAG_RE
from scripts.releases import failure_report, lanes as lane_set, resume, waiver
from scripts.releases.desktop_targets import MANIFEST_TARGETS
from scripts.releases.draft_warning import strip_draft_warning
from scripts.releases.versioning import parse_attempt_ref, tag_record
SHA = re.compile(r"[a-f0-9]{40}")
DIGEST = re.compile(r"[a-f0-9]{64}")
DESKTOP_TARGETS = tuple(f"{platform}/{arch}" for platform, arch in MANIFEST_TARGETS)
ALL_TARGETS = tuple(lane_set.TARGET_LANE)
SMOKE_JOBS = {
    "smoke-darwin-arm64": "macOS DMG + ZIP (arm64)",
    "smoke-win32-arm64": "Windows MSIX (arm64)",
    "smoke-win32-x64": "Windows MSIX (x64)",
}
SMOKE_TARGETS = {"smoke-darwin-arm64": "macos/arm64",
                 "smoke-win32-arm64": "windows/arm64", "smoke-win32-x64": "windows/x64"}


# Stable releases are cut from ``main`` or from a ``release/*`` maintenance branch.
RELEASE_LINE_BRANCHES = ("main", "release/*")


def release_line_refspecs(remote_prefix: str) -> list[str]:
    """Fetch refspecs that mirror every release-line branch under ``refs/remotes/<remote_prefix>/``."""
    return [f"+refs/heads/{branch}:refs/remotes/{remote_prefix}/{branch}"
            for branch in RELEASE_LINE_BRANCHES]


def release_line_contains(commit: str, remote_prefix: str) -> list[str]:
    """The git command that lists the fetched release-line branches holding ``commit``.

    Empty output means the commit is on no release line. Git matches the
    ``release/*`` pattern across the slash, so ``release/0.22.1`` qualifies.
    """
    return ["git", "for-each-ref", "--contains", commit, "--format=%(refname)",
            *(f"refs/remotes/{remote_prefix}/{branch}" for branch in RELEASE_LINE_BRANCHES)]


def admit_claim(tag: str, commit: str, *, on_main) -> dict:
    """Admit a release from its attempt ref. The checkout version is not read.

    ``main`` carries ``0.0.0`` on purpose, so the version and the attempt come
    from ``rc.<N>-vX.Y.Z`` and the only question about the commit is whether
    it is on a release line: ``main`` or a ``release/*`` branch. ``on_main`` is
    that predicate; the name predates release branches.
    """
    from scripts.releases.versioning import parse_attempt_ref

    parsed = parse_attempt_ref(tag)
    if parsed is None:
        raise ValueError(f"{tag} is not a claim tag")
    version, attempt = parsed
    if not on_main(commit):
        raise ValueError(f"{commit} is not on main or a release/* branch")
    return {"claim_tag": tag, "tag": f"v{version}", "version": version, "attempt": attempt,
            "commit": commit}


def require_stable_identity(tag: str, commit: str) -> None:
    """Validate the final payload identity without requiring its future ref."""
    if not isinstance(tag, str) or not STABLE_TAG_RE.fullmatch(tag) or not SHA.fullmatch(commit or ""):
        raise ValueError("Invalid stable payload identity")


def is_canary_claim(tag: object) -> bool:
    """A canary runs the stable pipeline on its own annotated ``canary.<stamp>-vX.Y.Z`` tag."""
    from hermes_cli.update_channel import is_canary_tag

    return is_canary_tag(tag)


def is_commit_claim(tag: object) -> bool:
    """A commit build runs the stable pipeline on its own annotated ``commit.<stamp>-vX.Y.Z`` tag."""
    from hermes_cli.update_channel import is_commit_tag

    return is_commit_tag(tag)


def is_stamped_claim(tag: object) -> bool:
    """A claim tag that is its own release identity and carries its build time (canary, commit)."""
    return is_canary_claim(tag) or is_commit_claim(tag)


def _deb_version(tag: str) -> str:
    # Imported here: release.py's isolated entrypoint copies scripts/releases alone.
    from scripts.termux.deb_version import deb_version_for_tag

    return deb_version_for_tag(tag)


def payload_version(tag: str) -> str:
    """The version a stable or canary tag publishes (update_channel.release_version)."""
    from hermes_cli.update_channel import release_version

    version = release_version(tag)
    if version is None:
        raise ValueError("Invalid release payload identity")
    return version


def require_release_identity(tag: str, commit: str) -> None:
    """A payload the pipeline may validate: a stable release, canary or commit claim.

    Only the stable shape may ever receive a final receipt tag (require_stable_identity)."""
    if not isinstance(tag, str) or not (STABLE_TAG_RE.fullmatch(tag) or is_stamped_claim(tag)) \
            or not SHA.fullmatch(commit or ""):
        raise ValueError("Invalid release payload identity")


def canary_epoch(tag: str) -> int:
    """The canary's immutable build time: the UTC stamp its tag name carries."""
    if not is_canary_claim(tag):
        raise ValueError("Invalid canary release identity")
    return stamped_epoch(tag)


def stamped_epoch(tag: str) -> int:
    """A canary's or commit build's immutable build time: the UTC stamp its tag name carries."""
    from hermes_cli.update_channel import canary_timestamp, commit_timestamp

    stamp = canary_timestamp(tag) or commit_timestamp(tag)
    if stamp is None:
        raise ValueError("Invalid canary release identity")
    try:
        instant = datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    except ValueError as error:
        raise ValueError(f"Invalid canary calendar timestamp: {stamp}") from error
    if instant.strftime("%Y%m%dT%H%M%SZ") != stamp:
        raise ValueError("Invalid canary calendar timestamp")
    return int(instant.timestamp())


def canary_windows_version(tag: str) -> str:
    """The canary package quad ``yy.mmdd.hh.mmss`` (scripts/msix-shared.mjs canaryPackageVersionAt)."""
    if not is_canary_claim(tag):
        raise ValueError("Invalid canary release identity")
    return stamped_windows_version(tag)


def stamped_windows_version(tag: str) -> str:
    """The package quad ``yy.mmdd.hh.mmss`` of a canary or commit build, from its tag stamp."""
    instant = datetime.fromtimestamp(stamped_epoch(tag), tz=UTC)
    return (f"{instant.year % 100}.{instant.month * 100 + instant.day}.{instant.hour}."
            f"{instant.minute * 100 + instant.second}")


def release_windows_version(tag: str, epoch: object) -> str:
    """The Windows package version a release must carry: a canary's or commit build's comes from its
    tag stamp, a stable release's from its claim epoch."""
    return stamped_windows_version(tag) if is_stamped_claim(tag) else stable_windows_version(epoch)


def require_success(needs: dict, required: list[str]) -> None:
    if not required or len(set(required)) != len(required):
        raise ValueError("Invalid required-job list")
    failures = [f"{name}={needs.get(name, {}).get('result', 'missing')}"
                for name in required if needs.get(name, {}).get("result") != "success"]
    if failures:
        raise ValueError("Release blocked: " + ", ".join(failures))


# Each packaged arm (and windows-packaged-wait) runs on its planner's "is there an OLD" decision;
# the Windows arm starts at admit, so windows-baseline (not transitions-win32) is its planner.
PACKAGED_BY = {"macos-packaged-arm64": "transitions-darwin-arm64",
               "windows-packaged": "windows-baseline",
               "windows-packaged-wait": "windows-baseline"}
# A planner's `baseline` output that skips its upgrade arm: no published OLD (`none`), or an
# OLD whose in-app update cannot work in the acceptance (`not-applicable`, windows_baseline).
NO_UPGRADE_ARM = frozenset({"none", "not-applicable"})


def gate_expectations(required: list[str], lanes: Iterable[str], policy: str = "stable") -> dict:
    """Each gated job's required result under the claim's lanes: `skipped` for a job a
    lane it needs is off for (or that belongs to the other release policy), `success` for every other."""
    runs = lane_set.jobs_to_run(lanes, policy)
    return {name: "success" if runs.get(name, True) else "skipped" for name in required}


def require_gate(needs: dict, required: list[str], *, lanes: Iterable[str], policy: str = "stable") -> None:
    """``require_success`` that also demands a lane-removed job really was skipped."""
    if not required or len(set(required)) != len(required):
        raise ValueError("Invalid required-job list")
    expected = gate_expectations(required, lanes, policy)
    for packaged, planner in PACKAGED_BY.items():
        # Without a published baseline there is no OLD package, and an OLD that cannot update
        # in-app is not applicable (windows_baseline), so the planner skips the upgrade arm.
        # Only that planner's own successful output can excuse it, and then the arm must really
        # have been skipped: a run arm is not read as a pass for an arm that did not apply.
        planned = needs.get(planner, {})
        if (expected.get(packaged) == "success" and planned.get("result") == "success"
                and (planned.get("outputs") or {}).get("baseline") in NO_UPGRADE_ARM):
            expected[packaged] = "skipped"
    failures = [f"{name}={needs.get(name, {}).get('result', 'missing')} (expected {want})"
                for name, want in expected.items() if needs.get(name, {}).get("result") != want]
    if failures:
        raise ValueError("Release blocked: " + ", ".join(failures))


def accepted_smoke_results(needs: object, *, absent: tuple[str, ...] | frozenset = ()) -> dict:
    """Persist only observed native groups, never infer them from artifacts.

    Every group passed, or every group was skipped. Only a claim whose lanes run
    no smoke may produce the second shape. ``smokes_skipped`` lets claim-aware
    readers check that. A group whose target the release did not build
    (``absent``) ran no smoke, so it must be recorded as skipped.
    """
    if not isinstance(needs, dict):
        raise ValueError("Candidate smoke results must be a job-result object")
    results = {}
    for job in SMOKE_JOBS:
        row = needs.get(job)
        results[job] = {"result": row.get("result") if isinstance(row, dict) else None}
    if {row["result"] for row in results.values()} != {"skipped"}:
        built = [job for job in SMOKE_JOBS if SMOKE_TARGETS[job] not in absent]
        require_success(results, built)
        unbuilt = [f"{job}={results[job]['result']}" for job in SMOKE_JOBS
                   if job not in built and results[job]["result"] != "skipped"]
        if unbuilt:
            raise ValueError("Smoke results name targets this release did not build: "
                             + ", ".join(unbuilt))
    return results


def smokes_skipped(manifest: dict) -> bool:
    results = manifest.get("smoke_results") or {}
    return all((results.get(job) or {}).get("result") == "skipped" for job in SMOKE_JOBS)


def require_smokes_match_claim(manifest: dict, lanes: Iterable[str]) -> None:
    if smokes_skipped(manifest) == lane_set.runs_smokes(lanes):
        raise ValueError("Candidate smoke results differ from the claim's test policy")


def require_targets_match_claim(manifest: dict, lanes: Iterable[str]) -> None:
    """The manifest carries exactly the targets the claim's build lanes produce."""
    present = {f"{row.get('platform')}/{row.get('arch')}" for row in manifest.get("packages", [])}
    wanted = lane_set.targets(lanes)
    if present != wanted:
        raise ValueError(f"Candidate manifest targets {sorted(present)} differ from the claim's {sorted(wanted)}")


def stable_windows_version(epoch: object) -> str:
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Stable release epoch must be a non-negative integer")
    instant = datetime.fromtimestamp(epoch, tz=UTC)
    start = datetime(instant.year, 1, 1, tzinfo=UTC)
    hour_of_year = (instant - start).days * 24 + instant.hour
    second_of_hour = instant.minute * 60 + instant.second
    return f"{instant.year}.{hour_of_year}.{second_of_hour}.0"


RECEIPT_TARGETS = {
    "darwin-arm64": ("macos/arm64",),
    "win32-bundle": ("windows/x64", "windows/arm64"),
}

# The staged handoffs each receipt is assembled from. The Windows bundle
# receipt reads the per-arch metadata handoffs plus the universal bundle
# handoff. Only the metadata is downloaded: package bytes are bound by their
# handoff receipt digests here and re-downloaded and digest-checked by
# release_artifacts.publish before anything goes live. validate_receipt
# enforces the signing facts (teamId, publisher).
RECEIPT_HANDOFFS = {
    "darwin-arm64": ("darwin-arm64",),
    "win32-bundle": ("win32-x64", "win32-arm64", "windows-universal"),
}
RECEIPT_INCLUDES = ("metadata-*.json",)


def _validate_package_platform_row(item: dict, tag: str, expected_windows_version: str,
                                   url) -> None:
    """Validate platform-specific version and signing metadata for one candidate package row.

    A commit claim built from a pre-PR commit (legacyCommitBuild=True) carries tagless commit
    versions (X.Y.Z.0 / X.Y.Z / X.Y.Z+commit<sha12>); stable and canary releases never admit
    legacyCommitBuild.
    """
    legacy = bool(item.get("legacyCommitBuild"))
    if legacy and not is_commit_claim(tag):
        raise ValueError("Legacy commit build metadata is only allowed for commit claims")
    core = None
    if legacy:
        from hermes_cli.update_channel import tag_core

        core = tag_core(tag)
    if item["platform"] == "windows":
        if legacy:
            expected_quad = f"{core}.0"
            if (item.get("version") != expected_quad
                    or item.get("executableVersion") not in (core, expected_quad)):
                raise ValueError("Windows legacy commit candidate version differs from the claim core")
        elif (item.get("version") != expected_windows_version
              or item.get("executableVersion") != expected_windows_version):
            raise ValueError("Windows candidate version differs from the admitted release epoch")
        windows_version(item["version"])
        if not item.get("publisher") or not item.get("applicationId") or not url.path.endswith(".msixbundle"):
            raise ValueError("Windows candidate needs publisher, applicationId and MSIX bundle")
    elif item["platform"] == "macos":
        expected_mac = core if legacy else payload_version(tag)
        if item.get("version") != expected_mac or not re.fullmatch(r"[A-Z0-9]{10}", item.get("teamId", "")) or not url.path.endswith(".zip"):
            raise ValueError("macOS candidate needs matching version, signing team and app ZIP")
    else:
        expected_deb = f"{core}+commit{item['commit'][:12]}" if legacy else _deb_version(tag)
        if item.get("version") != expected_deb:
            raise ValueError("Termux candidate version differs from the admitted release")


def _validated_rows(manifest: dict, tag: str, commit: str, public_base: str,
                    release_epoch: int | None, *, archive: str) -> dict:
    """The per-row checks shared by the full-manifest and receipt validators."""
    require_release_identity(tag, commit)
    if manifest.get("schema") != 2 or manifest.get("tag") != tag or manifest.get("commit") != commit or not isinstance(manifest.get("packages"), list):
        raise ValueError("Candidate manifest does not match release identity")
    if manifest.get("archive") != archive:
        raise ValueError("Candidate manifest names a different release archive")
    admitted_epoch = manifest.get("releaseEpoch")
    expected_windows_version = release_windows_version(tag, admitted_epoch)
    if release_epoch is not None and admitted_epoch != release_epoch:
        raise ValueError("Candidate release epoch differs from the admitted claim")
    prefix = urlsplit(f"{public_base.rstrip('/')}/releases/tag/{archive}/")
    if prefix.scheme != "https" or prefix.username or prefix.password or not prefix.netloc:
        raise ValueError("Public release origin must use HTTPS")
    rows = {}
    for item in manifest["packages"]:
        target = f"{item.get('platform')}/{item.get('arch')}"
        if target not in ALL_TARGETS or target in rows or item.get("tag") != tag or item.get("commit") != commit:
            raise ValueError(f"Invalid or duplicate candidate target: {target}")
        artifact = item.get("artifact", {})
        url = urlsplit(artifact.get("url", ""))
        decoded = unquote(url.path)
        if any(part in (".", "..") for part in decoded.split("/")) or "\\" in decoded or "%" in decoded:
            raise ValueError("Invalid artifact path encoding")
        if (url.scheme, url.netloc) != (prefix.scheme, prefix.netloc) or not url.path.startswith(prefix.path) or url.query or url.fragment or url.username or url.password:
            raise ValueError(f"Candidate package is outside its immutable tag archive: {target}")
        if not DIGEST.fullmatch(artifact.get("sha256", "")) or not item.get("identity"):
            raise ValueError(f"Invalid candidate digest or identity: {target}")
        _validate_package_platform_row(item, tag, expected_windows_version, url)
        rows[target] = item
    return rows


def validate_candidates(manifest: dict, tag: str, commit: str, public_base: str,
                        release_epoch: int | None = None, *, archive: str) -> dict:
    """`tag` is the plain payload identity; `archive` is the releases/tag/<ref>/
    prefix every artifact URL must live under. Stable attempts name the attempt
    ref as their archive; the two are separate fields and never overloaded.

    The smoke requirement lives here and not in the shared row checks:
    per-arch receipts are staged before the smokes run (decision 11), so a
    receipt without `smoke_results` is accepted while the final manifest
    never is.
    """
    rows = _validated_rows(manifest, tag, commit, public_base, release_epoch, archive=archive)
    # A Store-only release has no package rows: the Store bundle is a file, never an update target.
    if not rows and not manifest.get("files"):
        raise ValueError("Candidate manifest has no packages")
    # Which targets a release must carry is its claim's business (require_targets_match_claim),
    # not the manifest's: a release may build any subset of the lanes.
    accepted_smoke_results(manifest.get("smoke_results"),
                           absent=frozenset(t for t in ALL_TARGETS if t not in rows))
    return rows


def validate_receipt(manifest: dict, receipt: str, tag: str, commit: str, public_base: str,
                     release_epoch: int | None = None, *, archive: str) -> dict:
    """One per-arch or bundle receipt: exactly that group's rows and no others."""
    targets = RECEIPT_TARGETS.get(receipt)
    if targets is None:
        raise ValueError(f"Unknown receipt: {receipt}")
    rows = _validated_rows(manifest, tag, commit, public_base, release_epoch, archive=archive)
    if set(rows) != set(targets):
        raise ValueError(
            f"Receipt {receipt} requires exactly {', '.join(targets)} and nothing else")
    return rows


def windows_version(value: str) -> tuple[int, ...]:
    if not isinstance(value, str) or not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", value):
        raise ValueError("Windows package version must have four numeric components")
    result = tuple(map(int, value.split(".")))
    if any(n > 65535 for n in result):
        raise ValueError("Windows package version exceeds 16 bits")
    return result


def _transition_row(target: str, left: dict, right: dict) -> dict:
    if left["identity"] != right["identity"] or left["commit"] == right["commit"] or left["artifact"]["sha256"] == right["artifact"]["sha256"]:
        raise ValueError("Update must preserve package identity and change the build")
    if right["platform"] == "windows":
        if (left["publisher"], left["applicationId"]) != (right["publisher"], right["applicationId"]):
            raise ValueError("Update must preserve publisher and applicationId")
        newer = windows_version(right["version"]) > windows_version(left["version"])
    else:
        if left["teamId"] != right["teamId"]:
            raise ValueError("Update must preserve signing team")
        newer = tuple(map(int, right["version"].split("."))) > tuple(map(int, left["version"].split(".")))
    if not newer:
        raise ValueError("New package version must increase")
    return {"target": target.replace("/", "-"), "transition": {
        "schema": 1, "platform": right["platform"], "arch": right["arch"], "old": left, "new": right,
    }}


def plan_transitions(previous: dict, candidate: dict, public_base: str) -> list[dict]:
    old = validate_candidates(previous, previous.get("tag"), previous.get("commit"), public_base,
                              archive=previous.get("archive"))
    new = validate_candidates(candidate, candidate.get("tag"), candidate.get("commit"), public_base,
                              archive=candidate.get("archive"))
    # A target upgrades only between two releases that both built it.
    return [_transition_row(target, old[target], new[target]) for target in DESKTOP_TARGETS
            if target in new and target in old]


def baseline_covers(previous: dict, receipt: str, public_base: str) -> bool:
    """Whether the published baseline built every target of this receipt.

    A release that left a target out has no OLD package for it, so the next
    release that builds it has nothing to upgrade from on that arch.
    """
    old = validate_candidates(previous, previous.get("tag"), previous.get("commit"), public_base,
                              archive=previous.get("archive"))
    return all(target in old for target in RECEIPT_TARGETS[receipt])


def plan_receipt_transitions(previous: dict, receipt_manifest: dict, receipt: str,
                             public_base: str) -> list[dict]:
    """The same transitions, but only for one receipt's rows."""
    targets = RECEIPT_TARGETS.get(receipt)
    if targets is None:
        raise ValueError(f"Unknown receipt: {receipt}")
    old = validate_candidates(previous, previous.get("tag"), previous.get("commit"), public_base,
                              archive=previous.get("archive"))
    new = validate_receipt(receipt_manifest, receipt, receipt_manifest.get("tag"),
                           receipt_manifest.get("commit"), public_base,
                           archive=receipt_manifest.get("archive"))
    return [_transition_row(target, old[target], new[target]) for target in targets]


def _receipt_manifest(root: Path, receipt: str, tag: str, commit: str, archive: str,
                      public_base: str, release_epoch: int) -> dict:
    """Rebuild one group's manifest rows from its staged, digest-verified handoffs."""
    from scripts.releases.handoff import fetch, receipt_name
    from scripts.releases.r2 import staging_key_for

    names = RECEIPT_HANDOFFS.get(receipt)
    if names is None:
        raise ValueError(f"Unknown receipt: {receipt}")
    fetch(tag=archive, commit=commit, names=list(names), root=root,
          includes=list(RECEIPT_INCLUDES))
    digests = {}
    for name in names:
        for row in json.loads((root / receipt_name(name)).read_text(encoding="utf-8-sig"))["files"]:
            digests[row["path"]] = row["sha256"]
    rows = [json.loads(file.read_text(encoding="utf-8-sig"))
            for file in sorted(root.glob("metadata-*.json"))]
    universal = None
    if receipt == "win32-bundle":
        from scripts.bundles.release_artifacts import select_windows_bundles

        universal, _ = select_windows_bundles(digests)
    packages = []
    for row in rows:
        filename = universal if row["platform"] == "windows" else row.get("filename")
        if not filename or filename not in digests:
            raise ValueError(f"Receipt {receipt} is missing staged bytes for "
                             f"{row['platform']}/{row['arch']}")
        packages.append({
            key: value for key, value in {
                **row,
                "artifact": {"url": f"{public_base.rstrip('/')}/{staging_key_for(archive, filename)}",
                             "sha256": digests[filename]},
            }.items() if key != "filename"
        })
        if row["platform"] != "windows" and not filename.endswith(".zip"):
            raise ValueError(f"Receipt {receipt} needs a signed app ZIP for {row['platform']}/{row['arch']}")
    return {"schema": 2, "tag": tag, "commit": commit, "releaseEpoch": release_epoch,
            "archive": archive, "packages": packages}


def stage_receipt(env: dict, receipt: str) -> None:
    """Publish one group's signed receipt into its immutable attempt archive.

    The receipt names exactly that group's rows (decision 11): it is staged
    before the group's smokes run, so it carries no smoke results, while
    acceptance still blocks publication.
    """
    from scripts.releases.r2 import put

    tag, commit, claim = stable_context(env)
    base = env["CLOUDFLARE_R2_PUBLIC_URL"].rstrip("/")
    archive = claim["claim_tag"]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        manifest = _receipt_manifest(root, receipt, tag, commit, archive, base, claim["claim_epoch"])
        validate_receipt(manifest, receipt, tag, commit, base, claim["claim_epoch"], archive=archive)
        file = root / f"{receipt}-receipt.json"
        file.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        put(tag=archive, key=file.name, file=str(file), immutable=True)
        digest = hashlib.sha256(file.read_bytes()).hexdigest()
    url = f"{base}/releases/tag/{archive}/{receipt}-receipt.json"
    print(url)
    print(digest)
    emit({"receipt-url": url, "receipt-sha256": digest}, env)


def read_manifest(url: str, expected_hash: str | None = None, *, expected_origin: str | None = None,
                  opener=None) -> dict:
    # Resolved per call: a default bound at import would pin the opener that
    # existed then and ignore the process's trust setup.
    opener = opener or urllib.request.urlopen
    location = urlsplit(url)
    origin = urlsplit(expected_origin or url)

    def check_origin(target):
        if target.scheme != "https" or not target.hostname or target.username or target.password:
            raise ValueError("Manifest origin must use HTTPS without credentials")
        if (target.scheme, target.hostname, target.port or 443) != (origin.scheme, origin.hostname, origin.port or 443):
            raise ValueError("Manifest is outside the expected release origin")

    check_origin(location)
    with opener(url, timeout=60) as response:
        check_origin(urlsplit(response.geturl()))
        data = response.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("Release manifest exceeds size limit")
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("Candidate manifest digest mismatch")
    return json.loads(data)


def output(argv: list[str]) -> str:
    return subprocess.check_output(argv, text=True, encoding="utf-8").strip()


def validate_claim(metadata: object, *, version: str, attempt: int, commit: str) -> dict:
    """The claim message's exact shape. It is the one record of the attempt's policy.
    A claim cut before lanes existed (lanes.claim_lanes); the copy returned has its lanes."""
    expected = {"schema": 1, "version": version, "attempt": attempt, "commit": commit}
    if (not isinstance(metadata, dict)
            or any(metadata.get(key) != value for key, value in expected.items())
            or not isinstance(metadata.get("autopublish"), bool)
            or not isinstance(metadata.get("claimEpoch"), int)
            or metadata["claimEpoch"] <= 0):
        raise ValueError("Stable claim metadata is invalid")
    base = {*expected, "autopublish", "claimEpoch"}
    legacy = {"skipBundles", "skipTests"}
    shapes = ({*base, "lanes"}, {*base, "lanes", "lanesRevision"}, {*base, *legacy}, {*base, *legacy, "includeMacosIntel"},
              {*base, *legacy, "includeTermux"}, {*base, *legacy, "includeMacosIntel", "includeTermux"})
    if set(metadata) not in shapes:
        raise ValueError("Stable claim metadata is invalid")
    lanes = lane_set.claim_lanes(metadata)
    lane_set.require_allowed(lanes, "stable")
    return {**metadata, "lanes": lanes}


def stamped_claim(raw: str, *, tag: str, commit: str) -> dict:
    """A canary or commit claim message's exact shape: its lanes and its green policy, plus a
    commit build's baked bundle defaults (``bundleEnv``).

    ``scripts/release.py --canary`` / ``--build-commit`` write it. The kind is the tag's prefix. The
    lanes are read exactly as a stable claim's (lanes.claim_lanes), then held to what that kind can
    run (lanes.POLICY_REFUSED).
    """
    from hermes_cli.update_channel import tag_core, tag_kind

    kind = tag_kind(tag)
    if kind not in ("canary", "commit"):
        raise ValueError("Claim tag is neither a canary nor a commit build")
    label = kind.capitalize()
    try:
        metadata = tag_record(raw)
    except (TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} claim metadata is invalid") from error
    expected = {"schema": 1, "kind": kind, "version": tag_core(tag), "commit": commit,
                "lanesRevision": lane_set.LANES_REVISION}
    keys = {*expected, "lanes", "requireGreen", *(("bundleEnv",) if kind == "commit" else ())}
    if (not isinstance(metadata, dict) or set(metadata) != keys
            or any(metadata[key] != value for key, value in expected.items())
            or not isinstance(metadata["requireGreen"], bool)):
        raise ValueError(f"{label} claim metadata is invalid")
    if kind == "commit":
        from scripts.releases.bundle_env import validate

        try:
            validate(metadata["bundleEnv"])
        except ValueError as error:
            raise ValueError(f"Commit claim metadata is invalid: {error}") from error
    try:
        lanes = lane_set.claim_lanes(metadata)
        lane_set.require_allowed(lanes, kind)
    except ValueError as error:
        raise ValueError(f"{label} claim metadata is invalid: {error}") from error
    return {**metadata, "lanes": lanes}


def canary_claim(raw: str, *, tag: str, commit: str) -> dict:
    """A canary claim message's exact shape (stamped_claim) for a canary tag only."""
    if not is_canary_claim(tag):
        raise ValueError("Canary claim metadata is invalid")
    return stamped_claim(raw, tag=tag, commit=commit)


def commit_actor_permissions(env: dict, run=output) -> None:
    """A commit build of any pushed commit needs the dispatching and triggering actors to hold
    write, maintain or admin on the repository (scripts/releases/commit_build.py's tagless rule)."""
    repository = env.get("GITHUB_REPOSITORY", "")
    actors = {env.get("GITHUB_ACTOR", ""), env.get("GITHUB_TRIGGERING_ACTOR") or env.get("GITHUB_ACTOR", "")}
    for actor in sorted(actors):
        if not actor or not repository:
            raise ValueError("Commit builds require a repository maintainer")
        permission = run(["gh", "api", f"repos/{repository}/collaborators/{actor}/permission",
                          "--jq", ".permission"])
        if permission not in {"write", "maintain", "admin"}:
            raise ValueError("Commit builds require repository write, maintain or admin permission")


def _claim_metadata(raw: str, *, version: str, attempt: int, commit: str) -> dict:
    try:
        metadata = tag_record(raw)
    except (TypeError, AttributeError, json.JSONDecodeError) as error:
        raise ValueError("Stable claim metadata is invalid") from error
    return validate_claim(metadata, version=version, attempt=attempt, commit=commit)


def validate_final(final: object, *, version: str, commit: str, claim_tag: str,
                   claim_object: str, claim: dict) -> dict:
    """The final receipt tag's exact shape, bound to its validated claim.

    A claim that builds no bundle has no candidate manifest, so its receipt
    records ``candidateManifestSha256: null``; one that builds no Docker image
    records ``dockerManifestDigest: null``. Every other receipt pins them.
    """
    if not isinstance(final, dict):
        raise ValueError("Final tag metadata differs from its claim")
    expected = {
        "schema": 1, "version": version, "commit": commit,
        "claimTag": claim_tag, "claimTagObject": claim_object,
        "autopublish": claim["autopublish"],
        "claimEpoch": claim["claimEpoch"],
        "releaseId": final.get("releaseId"),
        "candidateManifestSha256": final.get("candidateManifestSha256"),
        "dockerManifestDigest": final.get("dockerManifestDigest"),
        "archive": f"releases/tag/{claim_tag}/",
    }
    manifest = final.get("candidateManifestSha256")
    lanes = claim["lanes"]
    manifest_ok = bool(DIGEST.fullmatch(manifest or "")) if lane_set.has_bundles(lanes) else manifest is None
    docker = final["dockerManifestDigest"]
    docker_ok = bool(re.fullmatch(r"sha256:[a-f0-9]{64}", docker or "")) if "docker" in lanes else docker is None
    if (final != expected
            or not isinstance(final["releaseId"], int) or final["releaseId"] <= 0
            or not manifest_ok or not docker_ok):
        raise ValueError("Final tag metadata differs from its claim")
    return final


def tagger_epoch(tag_object: str, run=output) -> int:
    body = run(["git", "cat-file", "-p", tag_object])
    tagger = next((line for line in body.splitlines() if line.startswith("tagger ")), None)
    if tagger is None:
        raise ValueError("Stable claim has no tagger timestamp")
    try:
        epoch = int(tagger.rsplit(" ", 2)[1])
    except (IndexError, ValueError) as error:
        raise ValueError("Stable claim tagger timestamp is invalid") from error
    if epoch <= 0:
        raise ValueError("Stable claim tagger timestamp is invalid")
    return epoch


CONTROLLER_BRANCH = "main"
CONTROLLER_REF = f"refs/heads/{CONTROLLER_BRANCH}"
CONTROLLER_WORKFLOW = "stable-release.yml"


def claim_run_title(claim_tag: str) -> str:
    """The run-name stable-release.yml sets. Every run is on the default branch, so this names the claim."""
    prefix = "Canary" if is_canary_claim(claim_tag) else "Commit" if is_commit_claim(claim_tag) else "Stable"
    return f"{prefix} release {claim_tag}"


CONTROLLER_PATH = f".github/workflows/{CONTROLLER_WORKFLOW}"
# Stable Release moved to the default-branch controller on 2026-10-14 (667e6639af). Runs
# created before then sat on the claim tag at the claim commit.
CONTROLLER_MOVED = "2026-10-15T00:00:00Z"


def is_controller_dispatch(*, event: str | None, path: str | None, head_branch: str | None) -> bool:
    """A ``workflow_dispatch`` run of the controller workflow on the default branch: reviewed code."""
    return event == "workflow_dispatch" and path == CONTROLLER_PATH and head_branch == CONTROLLER_BRANCH


def is_claim_run(*, title: str | None, head_branch: str | None, head_sha: str | None,
                 event: str | None, path: str | None, created_at: str | None,
                 claim_tag: str, commit: str) -> bool:
    """A Stable Release run for this claim that only reviewed code can have produced.

    Only a ``workflow_dispatch`` of the controller workflow counts, and only from the default
    branch (by its run-name): a run dispatched from any other branch runs that branch's
    workflow, which can claim the run-name and pass any job, so it never decides a claim or
    feeds a retry. Runs created before the controller moved sat on the claim tag at the claim
    commit. ``path`` is the run's workflow file, ``created_at`` its ISO-8601 UTC creation time.
    """
    if event != "workflow_dispatch" or path != CONTROLLER_PATH:
        return False
    if is_controller_dispatch(event=event, path=path, head_branch=head_branch):
        return title == claim_run_title(claim_tag)
    return (head_branch == claim_tag and head_sha == commit
            and isinstance(created_at, str) and created_at < CONTROLLER_MOVED)


def check_controller(env: dict) -> None:
    """Require the default-branch dispatch of Stable Release.

    Reusable workflows keep the top-level caller's identity, so the same check holds
    inside every called workflow. The commit under test comes from the claim tag, not
    from GITHUB_SHA, which is the default branch tip here.
    """
    repository = env.get("GITHUB_REPOSITORY", "")
    expected = f"{repository}/.github/workflows/{CONTROLLER_WORKFLOW}@{CONTROLLER_REF}"
    if (not repository or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or env.get("GITHUB_REF") != CONTROLLER_REF or env.get("GITHUB_WORKFLOW_REF") != expected):
        raise ValueError("Stable release must run from the default-branch controller workflow")


def check_claim(env: dict, run=output) -> dict:
    """Bind the run to one remote annotated claim object and its commit."""
    claim_tag = env.get("RELEASE_CLAIM_TAG")
    if not isinstance(claim_tag, str) or not claim_tag:
        raise ValueError("Stable release needs a claim tag")
    check_controller(env)
    claim_ref = f"refs/tags/{claim_tag}"
    local_object = run(["git", "rev-parse", claim_ref])
    local_commit = run(["git", "rev-parse", f"{claim_ref}^{{commit}}"])
    if run(["git", "cat-file", "-t", local_object]) != "tag":
        raise ValueError("Stable claim must be an annotated tag")
    remote = dict(line.split()[::-1] for line in run(
        ["git", "ls-remote", "origin", claim_ref, f"{claim_ref}^{{}}"]
    ).splitlines())
    remote_object = remote.get(claim_ref)
    remote_commit = remote.get(f"{claim_ref}^{{}}")
    expected_object = env.get("RELEASE_CLAIM_OBJECT")
    commit = local_commit
    if not SHA.fullmatch(commit):
        raise ValueError("Stable claim needs an exact commit")
    if (remote_commit != commit or remote_object != local_object
            or (expected_object and remote_object != expected_object)):
        raise ValueError("Stable claim tag moved")
    run(["git", "fetch", "origin", *release_line_refspecs("origin")])

    if is_stamped_claim(claim_tag):
        # A canary's or commit build's tag prefix is its policy and its stamp is its build time;
        # its claim message records the lanes it runs and whether a red suite holds its
        # publication (and a commit build's bundle defaults). Only main may cut a canary. A commit
        # build may build any commit: its claim tag on origin is what pushed it, and the actors
        # who dispatched it must be able to write the repository.
        policy = "canary" if is_canary_claim(claim_tag) else "commit"
        if policy == "canary" and not run(["git", "for-each-ref", "--contains", commit,
                                           "--format=%(refname)", "refs/remotes/origin/main"]):
            raise ValueError(f"{commit} is not on main")
        if policy == "commit":
            commit_actor_permissions(env, run=run)
        metadata = stamped_claim(run(["git", "tag", "-l", claim_tag, "--format=%(contents)"]),
                                 tag=claim_tag, commit=commit)
        return {"claim_tag": claim_tag, "tag": claim_tag, "version": payload_version(claim_tag),
                "attempt": None, "commit": commit, "claim_object": local_object, "autopublish": True,
                "lanes": metadata["lanes"], "require_green": metadata["requireGreen"],
                "bundle_env": metadata.get("bundleEnv", {}),
                "claim_epoch": stamped_epoch(claim_tag), "policy": policy}

    def on_main(sha: str) -> bool:
        return bool(run(release_line_contains(sha, "origin")))

    admitted = admit_claim(claim_tag, commit, on_main=on_main)
    raw_metadata = run(["git", "tag", "-l", claim_tag, "--format=%(contents)"])
    metadata = _claim_metadata(raw_metadata, version=admitted["version"],
                               attempt=admitted["attempt"], commit=commit)
    claim_epoch = tagger_epoch(local_object, run)
    if metadata["claimEpoch"] != claim_epoch:
        raise ValueError("Stable claim epoch differs from its annotated tagger timestamp")
    return {**admitted, "claim_object": local_object,
            "autopublish": metadata["autopublish"], "lanes": metadata["lanes"],
            "require_green": True, "claim_epoch": claim_epoch, "policy": "stable"}


def stable_context(env: dict, run=output) -> tuple[str, str, dict]:
    claim = check_claim(env, run=run)
    tag = env.get("RELEASE_TAG")
    if not isinstance(tag, str) or tag != claim["tag"]:
        raise ValueError("Stable payload tag differs from the admitted claim")
    return tag, claim["commit"], claim


def final_context(env: dict, run=output) -> tuple[str, str, dict]:
    """Verify the final annotated receipt, its claim, and published release."""
    repository = env.get("GITHUB_REPOSITORY", "")
    tag = env.get("RELEASE_TAG", "")
    commit = env.get("RELEASE_COMMIT", "")
    claim_tag = env.get("RELEASE_CLAIM_TAG", "")
    claim_object = env.get("RELEASE_CLAIM_OBJECT", "")
    require_stable_identity(tag, commit)
    admitted = admit_claim(claim_tag, commit, on_main=lambda _commit: True)
    if admitted["tag"] != tag or not SHA.fullmatch(claim_object):
        raise ValueError("Final release differs from its claim")

    refs = {}
    for line in run(["git", "ls-remote", "origin",
                     f"refs/tags/{claim_tag}", f"refs/tags/{claim_tag}^{{}}",
                     f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"]).splitlines():
        sha, ref = line.split()
        refs[ref] = sha
    if (refs.get(f"refs/tags/{claim_tag}") != claim_object
            or refs.get(f"refs/tags/{claim_tag}^{{}}") != commit
            or refs.get(f"refs/tags/{tag}^{{}}") != commit
            or not refs.get(f"refs/tags/{tag}")):
        raise ValueError("Final release tag custody changed")

    run(["git", "fetch", "origin", *release_line_refspecs("origin"),
         f"+refs/tags/{claim_tag}:refs/tags/{claim_tag}",
         f"+refs/tags/{tag}:refs/tags/{tag}"])
    for receipt, expected_object in ((claim_tag, claim_object),
                                     (tag, refs[f"refs/tags/{tag}"])):
        local_object = run(["git", "rev-parse", f"refs/tags/{receipt}"])
        if local_object != expected_object or run(["git", "cat-file", "-t", local_object]) != "tag":
            raise ValueError("Final release local tag differs from the remote")
    if not run(release_line_contains(commit, "origin")):
        raise ValueError(f"{commit} is not on main or a release/* branch")
    claim = _claim_metadata(
        run(["git", "tag", "-l", claim_tag, "--format=%(contents)"]),
        version=admitted["version"], attempt=admitted["attempt"], commit=commit,
    )
    final = validate_final(
        tag_record(run(["git", "tag", "-l", tag, "--format=%(contents)"])),
        version=admitted["version"], commit=commit, claim_tag=claim_tag,
        claim_object=claim_object, claim=claim,
    )
    release = json.loads(run([
        "gh", "api", f"repos/{repository}/releases/tags/{tag}",
    ]))
    if (release.get("id") != final["releaseId"] or release.get("tag_name") != tag
            or release.get("draft") is not False
            or release.get("prerelease") is not False or not release.get("published_at")):
        raise ValueError("Stable channel requires the published final release")
    return tag, commit, {**admitted, "claim_object": claim_object,
                         "autopublish": claim["autopublish"],
                         "lanes": claim["lanes"],
                         "claim_epoch": claim["claimEpoch"],
                         "release_id": final["releaseId"],
                         "candidate_manifest_sha256": final["candidateManifestSha256"],
                         "docker_manifest_digest": final["dockerManifestDigest"]}


def emit(values: dict, env: dict) -> None:
    with Path(env["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as file:
        file.writelines(f"{key}={value if isinstance(value, str) else json.dumps(value, separators=(',', ':'))}\n" for key, value in values.items())


def read_candidate(env: dict) -> dict:
    digest = env.get("CANDIDATE_MANIFEST_SHA256", "")
    if not DIGEST.fullmatch(digest):
        raise ValueError("Pinned candidate manifest digest is required")
    return read_manifest(env["CANDIDATE_MANIFEST_URL"], digest)


def read_admitted_candidate(tag: str, commit: str, public_base: str, digest: str, *,
                            archive: str) -> dict:
    """The page and package promoter consume the same pinned admission."""
    if not DIGEST.fullmatch(digest or ""):
        raise ValueError("Pinned candidate manifest digest is required")
    require_release_identity(tag, commit)
    manifest = read_manifest(f"{public_base.rstrip('/')}/releases/tag/{archive}/release-candidates.json",
                             digest, expected_origin=public_base)
    validate_candidates(manifest, tag, commit, public_base, archive=archive)
    return manifest


def summary(text: str, env: dict) -> None:
    with Path(env["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as file:
        file.write(text + "\n")


def admit(env: dict) -> None:
    """Admit the claim. The checkout carries 0.0.0, so the tag is the version.

    A canary tag admits the same pipeline with its claim's lanes; its GitHub release is a prerelease
    (still a draft, or already published by an earlier attempt that advanced no head)."""
    admitted = check_claim(env)
    repository = env["GITHUB_REPOSITORY"]
    policy = admitted["policy"]
    # A commit build owns no GitHub release and publishes to no channel: its packages and builds
    # page live only in its claim archive (releases/tag/<claim>/index.html).
    release = {"databaseId": ""} if policy == "commit" else json.loads(output([
        "gh", "release", "view", admitted["claim_tag"], "--repo", repository,
        "--json", "databaseId,tagName,isDraft,isPrerelease",
    ]))
    if policy == "commit":
        pass
    elif policy == "canary":
        if (release.get("tagName") != admitted["claim_tag"] or not isinstance(release.get("isDraft"), bool)
                or release.get("isPrerelease") is not True or not isinstance(release.get("databaseId"), int)):
            raise ValueError("Canary must already own one prerelease")
    elif (release.get("tagName") != admitted["claim_tag"] or release.get("isDraft") is not True
            or release.get("isPrerelease") is not False or not isinstance(release.get("databaseId"), int)):
        raise ValueError("Stable claim must already own one non-prerelease draft")
    # A retry (release.py retry) takes earlier runs' verified results for the jobs before its
    # stage: their run flags turn off here and `reused` tells the gates to read them as passed.
    retry = resume.admit_resume(env, admitted, lane_set.jobs_to_run(admitted["lanes"], policy), output)
    emit({
        "claim-tag": admitted["claim_tag"], "claim-object": admitted["claim_object"],
        "tag": admitted["tag"], "commit": admitted["commit"], "version": admitted["version"],
        "release-id": release["databaseId"], "release-epoch": admitted["claim_epoch"],
        # Which publication jobs run (lanes.POLICY_JOBS); every build and smoke job is shared.
        "policy": policy,
        # `lanes` is every lane's flag; `jobs` is every lane-controlled job's run flag. Each
        # job's `if` reads `jobs`, so the lane table is the only place that says what runs.
        "lanes": lane_set.flags(admitted["lanes"]),
        "jobs": retry.pop("jobs"),
        **retry,
        # Whether the policy's publication job waits for acceptance (every suite green) or only
        # for the accepted candidate. Always true for a stable release; a canary or commit claim
        # chooses.
        "require-green": "true" if admitted["require_green"] else "false",
        # A commit build's baked bundle defaults (claim bundleEnv); empty for every release.
        "bundle-env": json.dumps(admitted.get("bundle_env") or {}, sort_keys=True),
    }, env)
    if retry["reused-from-run"]:
        summary(f"## Retry from {env['RESUME_FROM']} reusing run {retry['reused-from-run']}\n"
                f"Reused: {', '.join(json.loads(retry['reused'])) or 'nothing'}\n"
                f"Test overlay: {retry['test-commit'] or 'none'}\n", env)
    summary(
        f"## {policy.capitalize()} candidate {admitted['claim_tag']}\nCommit: {admitted['commit']}\n"
        f"Version: {admitted['version']}\nPayload tag: {admitted['tag']}\n"
        f"Lanes {lane_set.describe(admitted['lanes'])}\n"
        f"Publication {'waits for every suite' if admitted['require_green'] else 'waits only for the built, smoked candidate'}\n",
        env,
    )


# Where a claimed tree declares the commit-claim build contract its packaging honours, and the
# contracts this controller can build. A tree without the file builds through the tagless path.
CLAIM_BUILD_FILE = "scripts/releases/commit_claim_build.txt"
CLAIM_BUILD_VERSIONS = frozenset({"1"})


def commit_supports_claim_tag(commit: str, run=output) -> bool:
    """Whether ``commit`` declares a commit-claim build this controller can run (CLAIM_BUILD_FILE).

    A commit without the declaration (every commit forked before commit claims could build)
    still builds cleanly through the tagless ``--commit`` path while the trusted controller
    records, stages, smokes and renders its candidate under the claim archive. Matching the
    claim readers' source text let a tree that had the readers but not the packaging through. A
    failed read, or a contract this controller doesn't know, raises rather than passing for an
    old commit.
    """
    if not run(["git", "ls-tree", "--name-only", commit, "--", CLAIM_BUILD_FILE]):
        return False
    declared = [line.strip() for line in run(["git", "show", f"{commit}:{CLAIM_BUILD_FILE}"]).splitlines()
                if line.strip() and not line.lstrip().startswith("#")]
    if len(declared) != 1 or declared[0] not in CLAIM_BUILD_VERSIONS:
        raise ValueError(f"{commit} declares commit-claim build {declared!r}; this controller builds "
                         f"{', '.join(sorted(CLAIM_BUILD_VERSIONS))}")
    return True


def verify(env: dict, run=output) -> None:
    """Revalidate claim custody in a reusable privileged workflow."""
    from hermes_cli.update_channel import tag_core

    tag, commit, claim = stable_context(env)
    # Bundle defaults reach the builds only from the claim: a commit build's bundleEnv, nothing for
    # a release. A caller passing anything else is refused here, before any build.
    from scripts.releases.bundle_env import decode

    if decode(env.get("BUNDLE_ENV_JSON", "")) != (claim.get("bundle_env") or {}):
        raise ValueError("Bundle environment differs from the admitted claim")
    policy = claim.get("policy", "stable")
    outputs = {
        "tag": tag, "sha": commit, "channel": policy, "payload-version": payload_version(tag),
        "release-epoch": claim["claim_epoch"],
    }
    if policy == "commit":
        outputs["core-version"] = tag_core(tag) or ""
        outputs["legacy-commit-build"] = "false" if commit_supports_claim_tag(commit, run=run) else "true"
    emit(outputs, env)


def transition_manifest_url(base: str, archive: str, target: str) -> str:
    """Where transitions stages one target's OLD->NEW manifest (immutable per attempt archive).

    windows-baseline names this URL before the build exists, so the early-started Windows leg
    knows where its NEW half will appear.
    """
    return f"{base}/releases/tag/{archive}/acceptance-{target.replace('/', '-')}.json"


def _stage_transition(env: dict, archive: str, base: str, row: dict) -> dict:
    from scripts.releases.r2 import put

    transition = row["transition"]
    name = f"acceptance-{row['target']}.json"
    file = Path(env["RUNNER_TEMP"]) / name
    file.write_text(json.dumps(transition), encoding="utf-8")
    put(tag=archive, key=name, file=str(file), immutable=True)
    url = transition_manifest_url(base, archive, row["target"])
    if read_manifest(url) != transition:
        raise ValueError("Transition manifest read-back mismatch")
    return {"arch": transition["arch"], "manifest": url, "old": transition["old"]["tag"],
            "id": row["target"],
            "manifest_sha256": hashlib.sha256(file.read_bytes()).hexdigest()}


def _published_baseline(env: dict, base: str) -> dict | None:
    """The previous stable package manifest, or None when no stable release shipped one.

    A release that skipped bundles never writes the pointer, so its absence
    only means there is no OLD package to upgrade from.
    """
    try:
        previous = read_manifest(env.get("BASELINE_MANIFEST_URL") or f"{base}/releases/stable/release-candidates.json",
                                 expected_origin=base)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        if env.get("BASELINE_MANIFEST_URL"):
            raise ValueError("The supplied baseline-manifest does not exist") from error
        return None
    published = json.loads(output(["gh", "release", "view", previous["tag"], "--repo", env["GITHUB_REPOSITORY"], "--json", "tagName,isDraft,isPrerelease"]))
    if published["tagName"] != previous["tag"] or published["isDraft"] or published["isPrerelease"]:
        raise ValueError("Upgrade baseline must be a published stable release")
    return previous


def _receipt_from_env(env: dict, receipt: str, prefix: str, base: str) -> dict:
    digest = env.get(f"{prefix}_SHA256", "")
    if not DIGEST.fullmatch(digest):
        raise ValueError(f"Pinned {receipt} receipt digest is required")
    return read_manifest(env[f"{prefix}_URL"], digest, expected_origin=base)


def transitions(env: dict) -> None:
    """Plan one install arm from its own receipt.

    Each transitions job reads exactly one group's receipt (decision 11) and
    emits only that group's rows, so a Mac arch and the Windows bundle start
    their install arms independently of the other groups.
    """
    receipt = env.get("RECEIPT", "")
    if receipt not in RECEIPT_TARGETS:
        raise ValueError(f"Unknown receipt: {receipt}")
    _tag, _commit, claim = stable_context(env)
    base = env["CLOUDFLARE_R2_PUBLIC_URL"].rstrip("/")
    archive = claim["claim_tag"]
    previous = _published_baseline(env, base)
    receipt_manifest = _receipt_from_env(env, receipt, "RECEIPT", base)
    matrices = {"windows": {"include": []}, "macos": {"include": []}}
    if previous is None or not baseline_covers(previous, receipt, base):
        # Native smokes still gate this release. Its packages become the
        # baseline that the next bundle release must upgrade from. A baseline
        # that left this receipt's target out has no OLD package either.
        validate_receipt(receipt_manifest, receipt, receipt_manifest.get("tag"),
                         receipt_manifest.get("commit"), base, archive=receipt_manifest.get("archive"))
        emit({**matrices, "baseline": "none"}, env)
        return
    for row in plan_receipt_transitions(previous, receipt_manifest, receipt, base):
        matrices[row["transition"]["platform"]]["include"].append(
            _stage_transition(env, archive, base, row))
    emit({**matrices, "baseline": "published"}, env)


def windows_baseline(env: dict) -> None:
    """Plan the Windows upgrade legs from the published baseline alone, right after admit.

    OLD is an already-published release, so each leg can install it and seed its state while the
    builds run; only NEW waits for transitions-win32, which stages each leg's manifest at the URL
    emitted here. The same baseline rule as `transitions` decides whether there is an OLD at all,
    and the leg refuses a staged manifest whose OLD differs from the row pinned here. An OLD
    without the package-update drain plans no legs (`not-applicable`, old_has_update_drain).
    """
    _tag, _commit, claim = stable_context(env)
    base = env["CLOUDFLARE_R2_PUBLIC_URL"].rstrip("/")
    archive = claim["claim_tag"]
    previous = _published_baseline(env, base)
    if previous is None or not baseline_covers(previous, "win32-bundle", base):
        emit({"windows": {"include": []}, "baseline": "none"}, env)
        return
    old = validate_candidates(previous, previous["tag"], previous["commit"], base,
                              archive=previous["archive"])
    if not old_has_update_drain(previous["commit"]):
        _skip_not_applicable(env, f"skipped: OLD {previous['tag']} lacks the update drain (#168133); "
                                  "v1.0.0-v1.0.2 cannot update in-app while its gateway runs")
        return
    rows = [{"arch": old[target]["arch"], "id": target.replace("/", "-"), "old": old[target]["tag"],
             "old_row": old[target], "manifest": transition_manifest_url(base, archive, target)}
            for target in RECEIPT_TARGETS["win32-bundle"]]
    emit({"windows": {"include": rows}, "baseline": "published"}, env)


# Before #168133 a packaged Windows app quits for an in-app update while the gateway `gateway
# ensure` started keeps running from inside the package, so Windows refuses the swap (0x80073D02).
# The swap runs OLD's code, so no NEW can fix it, and stopping that gateway by hand is user
# advice, not a test of the update path. An OLD without the drain is therefore not an upgrade
# arm to run: decided from OLD's own release tree, before any runner installs it.
UPDATE_DRAIN_MODULE = "hermes_cli/windows_package_update_gateways.py"


def old_has_update_drain(commit: str) -> bool:
    """Whether the release commit's tree ships the package-update gateway drain.

    The planner's checkout has the full history (fetch-depth 0), so a published release commit
    is present; one that is not fails the planner, which blocks rather than skipping unread.
    """
    return bool(output(["git", "ls-tree", "--name-only", commit, "--", UPDATE_DRAIN_MODULE]))


def _skip_not_applicable(env: dict, reason: str) -> None:
    print(f"::notice title=Windows signed-package acceptance not applicable::{reason}")
    summary = env.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(f"Windows signed-package acceptance {reason}\n")
    emit({"windows": {"include": []}, "baseline": "not-applicable"}, env)


# The candidate manifest is written after the smokes (decision 23): each native
# smoke runs as its own top-level desktop-bundle-smoke.yml call in parallel with
# bundle assembly and upgrade acceptance, so a failed smoke leaves no accepted
# manifest behind without blocking downstream transitions on smoke latency.
SMOKE_CALLS = {
    "smoke-darwin-arm64": "smoke-darwin-arm64",
    "smoke-win32-arm64": "smoke-win32-arm64",
    "smoke-win32-x64": "smoke-win32-x64",
}
CANDIDATE_HANDOFFS = ("win32-x64", "win32-arm64", "darwin-arm64",
                      "termux", "windows-universal")
CANDIDATE_INCLUDES = ("metadata-*.json",)


def candidate_manifest(env: dict) -> None:
    """Merge the staged handoffs into the accepted candidate manifest."""
    from scripts.bundles.msix_autoupdate import VERDICT_NAME
    from scripts.bundles.release_artifacts import assemble
    from scripts.releases.handoff import fetch

    needs = json.loads(env.get("RELEASE_NEEDS", "{}"))
    if not isinstance(needs, dict):
        raise ValueError("Candidate call results must be a needs object")
    needs = resume.apply_reuse(needs)
    tag, commit, claim = stable_context(env)
    lanes = claim["lanes"]
    if not lane_set.has_bundles(lanes):
        raise ValueError("A claim that builds no bundle has no candidate manifest")
    handoffs = lane_set.handoffs(lanes, CANDIDATE_HANDOFFS)
    # A call the claim did not build never ran, so it has no smoke to record.
    runs = lane_set.jobs_to_run(lanes, claim.get("policy", "stable"))
    # A call whose package is not a target (the Store variant is not install-smoked) has no smoke.
    built = lane_set.targets(lanes)
    calls = {job: call for job, call in SMOKE_CALLS.items() if runs[call] and SMOKE_TARGETS[job] in built}
    smoke = {job: {"result": "skipped"} for job in SMOKE_CALLS}
    if lane_set.runs_smokes(lanes):
        ran = {job: {"result": (needs.get(call) or {}).get("result")} for job, call in calls.items()}
        require_success(ran, list(ran))
        smoke.update(ran)
    # Every call the claim built, smoked or not (Termux has no smoke): a green call never stands in
    # for a smoke, but a failed or missing one leaves no manifest. A claim that builds a bundle
    # runs at least one call, so this list is never empty.
    require_success(needs, [call for call in lane_set.CANDIDATE_CALLS if runs[call]])
    base = env["CLOUDFLARE_R2_PUBLIC_URL"].rstrip("/")
    archive = claim["claim_tag"]
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        # A Store-only claim stages no metadata: its receipts alone bind the bytes.
        fetch(tag=archive, commit=commit, names=list(handoffs), root=root,
              # The bundle job's uap13:AutoUpdate verdict stands in for the per-arch bundles it inspected.
              includes=[*CANDIDATE_INCLUDES, VERDICT_NAME], require_files=False)
        out = root / "release-candidates.json"
        assemble(root, tag, commit, base, out, smoke_results=smoke,
                 release_epoch=claim["claim_epoch"], archive=archive, lanes=lanes)
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
    emit({"manifest-url": f"{base}/releases/tag/{archive}/release-candidates.json",
          "manifest-sha256": digest}, env)


def _final_metadata(tag: str, commit: str, claim: dict, candidate_manifest_sha256: str | None,
                    docker_manifest_digest: str | None, release_id: int) -> dict:
    if not lane_set.has_bundles(claim["lanes"]):
        if candidate_manifest_sha256 is not None:
            raise ValueError("A claim that builds no bundle cannot bind a candidate manifest")
    elif not DIGEST.fullmatch(candidate_manifest_sha256 or ""):
        raise ValueError("Final tag candidate manifest digest is invalid")
    if "docker" not in claim["lanes"]:
        if docker_manifest_digest is not None:
            raise ValueError("A claim that builds no Docker image cannot bind a Docker digest")
    elif not re.fullmatch(r"sha256:[a-f0-9]{64}", docker_manifest_digest or ""):
        raise ValueError("Final tag Docker manifest digest is invalid")
    if not isinstance(release_id, int) or release_id <= 0:
        raise ValueError("Final tag release database ID is invalid")
    return {
        "schema": 1, "version": tag[1:], "commit": commit,
        "claimTag": claim["claim_tag"], "claimTagObject": claim["claim_object"],
        "autopublish": claim["autopublish"],
        "claimEpoch": claim["claim_epoch"],
        "releaseId": release_id,
        "candidateManifestSha256": candidate_manifest_sha256,
        "dockerManifestDigest": docker_manifest_digest,
        "archive": f"releases/tag/{claim['claim_tag']}/",
    }


def authenticated_push(ref: str, env: dict | None = None) -> list[str]:
    """``git push origin <ref>`` that authenticates with GH_TOKEN when it is set.

    The publication checkout runs with persist-credentials: false, so git has
    no token of its own; gh hands GH_TOKEN to this one push as a credential
    helper, keeping the token out of argv and out of .git/config.
    """
    env = os.environ if env is None else env
    auth = (["-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential"]
            if env.get("GH_TOKEN") else [])
    return ["git", *auth, "push", "origin", ref]


def ensure_final_tag(tag: str, commit: str, claim: dict, *, candidate_manifest_sha256: str | None,
                     docker_manifest_digest: str | None, release_id: int, run=output) -> str:
    """Create or verify the immutable annotated final tag."""
    require_stable_identity(tag, commit)
    expected = _final_metadata(
        tag, commit, claim, candidate_manifest_sha256, docker_manifest_digest, release_id,
    )
    ref = f"refs/tags/{tag}"
    remote_raw = run(["git", "ls-remote", "origin", ref, f"{ref}^{{}}"])
    if not remote_raw:
        try:
            local_object = run(["git", "rev-parse", "--verify", ref])
        except subprocess.CalledProcessError:
            message = json.dumps(expected, sort_keys=True, separators=(",", ":"))
            run([
                "git", "-c", "user.name=Hermes Release Automation",
                "-c", "user.email=release-bot@users.noreply.github.com",
                "tag", "-a", tag, commit, "-m", message,
            ])
        else:
            if (run(["git", "cat-file", "-t", local_object]) != "tag"
                    or run(["git", "rev-parse", f"{ref}^{{commit}}"]) != commit
                    or tag_record(run(["git", "tag", "-l", tag, "--format=%(contents)"])) != expected):
                raise ValueError("Local final tag collision")
        run(authenticated_push(ref))
        remote_raw = run(["git", "ls-remote", "origin", ref, f"{ref}^{{}}"])
    remote = dict(line.split()[::-1] for line in remote_raw.splitlines())
    tag_object, peeled = remote.get(ref), remote.get(f"{ref}^{{}}")
    if not tag_object or peeled != commit:
        raise ValueError("Final stable tag points at the wrong commit or is lightweight")
    try:
        local_object = run(["git", "rev-parse", ref])
    except subprocess.CalledProcessError:
        run(["git", "fetch", "origin", f"{ref}:{ref}"])
        local_object = run(["git", "rev-parse", ref])
    if local_object != tag_object or run(["git", "cat-file", "-t", local_object]) != "tag":
        raise ValueError("Final stable tag object differs from the verified remote")
    metadata = tag_record(run(["git", "tag", "-l", tag, "--format=%(contents)"]))
    if metadata != expected:
        raise ValueError("Final stable tag metadata differs from the accepted artifacts")
    return tag_object


def edit_draft_release(repository: str, release_id: int, tag: str, commit: str, *,
                       waivers: Iterable[dict] = (), auto_waived: Iterable[str] = (), run_url: str = "",
                       pending: Iterable[str] = (), run=output) -> None:
    """Retarget the draft onto the receipt tag and strip the warning blocks.

    Immutable releases take no edits after publication, so every edit happens
    here while the release is still a draft, and the tag name, draft flag, and
    body are read back before anything else touches the release. A release that
    is already public is left alone: nothing can repair it. An attempt published
    past a waived or accepted auto-waived test ENDS its notes with one line per such job
    (owner rule: the waiver note never goes at the top).
    """
    endpoint = f"repos/{repository}/releases/{release_id}"
    current = json.loads(run(["gh", "api", endpoint]))
    if current.get("id") != release_id:
        raise ValueError("Stable draft release id changed")
    if (current.get("tag_name") == tag and current.get("draft") is False
            and current.get("prerelease") is False):
        return
    if current.get("draft") is not True:
        raise ValueError("Stable release is no longer a draft and cannot be repaired")
    body = strip_draft_warning(current.get("body") or "")
    note = waiver.release_note(list(waivers), list(auto_waived), run_url, list(pending))
    if note and note not in body:
        body = f"{body.rstrip()}\n\n{note}" if body.strip() else note
    run([
        "gh", "api", "--method", "PATCH", endpoint,
        "--raw-field", f"tag_name={tag}", "--raw-field", f"target_commitish={commit}",
        "--raw-field", "make_latest=true",
        "--field", "prerelease=false", "--field", "draft=true",
        "--raw-field", f"body={body}",
    ])
    release = json.loads(run(["gh", "api", endpoint]))
    if (release.get("id") != release_id or release.get("tag_name") != tag
            or release.get("prerelease") is not False or release.get("draft") is not True):
        raise ValueError("Stable draft retarget did not persist")
    # A fence that survives the edit — balanced or not — means the body was
    # changed underneath this call, and the release must not go public.
    if strip_draft_warning(release.get("body") or "") != body:
        raise ValueError("Stable draft body edit did not persist")


def publish_release_draft(repository: str, release_id: int, tag: str, *, run=output) -> None:
    """Make the release public as its own final call.

    Under immutable releases this is the last edit the release ever takes, so
    it runs only after the retarget and the strip have both been read back.
    """
    endpoint = f"repos/{repository}/releases/{release_id}"
    run(["gh", "api", "--method", "PATCH", endpoint, "--field", "draft=false"])
    release = json.loads(run(["gh", "api", endpoint]))
    if (release.get("id") != release_id or release.get("tag_name") != tag
            or release.get("prerelease") is not False or release.get("draft") is not False
            or not release.get("published_at")):
        raise ValueError("Stable release publication did not persist")


def publish_attempt(record: dict, *, repository: str, run=output, read_archive) -> dict:
    """The one ordered publication pass, steps 1-4, each read back before the next.

    Explicit publish and autopublish converge here. The manifest digest is
    hashed from the attempt archive (nothing records it earlier), the receipt
    tag is written, the draft is retargeted and stripped while still a draft,
    and only then does the final call make it public. Returns the two digests
    the receipt binds (candidate manifest and Docker manifest), so the head
    advance that follows in the same pass checks the receipt it just wrote.
    """
    from scripts.releases import docker

    claim = {"claim_tag": record["claim_tag"], "claim_object": record["claim_object"],
             "autopublish": record["autopublish"], "lanes": record["lanes"],
             "claim_epoch": record["claim_epoch"]}
    # A claim that built no bundle staged no archive, so its receipt binds no manifest. One that
    # built no image pushed none, so it binds no digest.
    manifest_sha256 = hashlib.sha256(
        read_archive(f"releases/tag/{record['claim_tag']}/release-candidates.json")
    ).hexdigest() if lane_set.has_bundles(record["lanes"]) else None
    docker_digest = docker.published_digest(record["claim_tag"], run) if "docker" in record["lanes"] else None
    ensure_final_tag(record["tag"], record["commit"], claim,
                     candidate_manifest_sha256=manifest_sha256,
                     docker_manifest_digest=docker_digest,
                     release_id=record["release_id"], run=run)
    edit_draft_release(repository, record["release_id"], record["tag"], record["commit"],
                       waivers=record.get("waivers", ()), auto_waived=record.get("auto_waived", ()),
                       run_url=record.get("run_url") or "", pending=record.get("pending", ()), run=run)
    publish_release_draft(repository, record["release_id"], record["tag"], run=run)
    return {"candidate_manifest_sha256": manifest_sha256, "docker_manifest_digest": docker_digest}


def complete(env: dict) -> None:
    """Validate the accepted candidate archive. The final tag moves to publish."""
    tag, commit, claim = stable_context(env)
    if not lane_set.has_bundles(claim["lanes"]):
        raise ValueError("A claim that builds no bundle has no candidate archive to validate")
    base = env["CLOUDFLARE_R2_PUBLIC_URL"].rstrip("/")
    candidate = read_candidate(env)
    validate_candidates(candidate, tag, commit, base, claim["claim_epoch"], archive=claim["claim_tag"])
    require_smokes_match_claim(candidate, claim["lanes"])
    require_targets_match_claim(candidate, claim["lanes"])


def gate(required: list[str], env: dict, run=output, *, read_log=None) -> None:
    """The gate job: every required job's result as the claim's lanes expect.

    When a waivable test job is red, a stable release's gate reads the run's job listing and
    the manual waivers recorded on its claim (scripts/releases/waiver.py) if the workflow names
    the claim. A red test caller reads as passed when a manual waiver clears it, or when every
    red under it is an executed test leg or an aggregator of them: the leg is AUTO-WAIVED, the
    run goes on to publication, and ``release.py publish`` must accept it explicitly. A red
    planner or setup job, a job the graph cannot place, or an empty listing excuses nothing;
    a failed listing fails the gate. A run with no such red reads nothing.

    With ``FAILURE_REPORT_DIR`` set (the acceptance gate), any red required job also writes
    the failure report (scripts/releases/failure_report.py) there and to the job summary.
    """
    # A retry's reused jobs skipped here; admission verified their earlier results.
    observed = resume.apply_reuse(json.loads(env["RELEASE_NEEDS"]))
    policy = env.get("POLICY") or "stable"
    needs, notes = observed, []
    stable_claim = policy == "stable" and bool(env.get("RELEASE_CLAIM_TAG"))
    red = [name for name in required if observed.get(name, {}).get("result") in waiver.FAILED]
    if stable_claim and (any(name in waiver.WAIVABLE for name in red)
                         or (red and env.get("FAILURE_REPORT_DIR"))):
        recorded = waiver.read(env["GITHUB_REPOSITORY"], env["RELEASE_CLAIM_TAG"], env["RELEASE_COMMIT"], run)
        rows = waiver.latest_rows(env["GITHUB_REPOSITORY"], env["GITHUB_RUN_ID"], run)
        jobs = {row["name"]: row.get("conclusion") for row in rows}
        needs, notes = waiver.apply(observed, recorded, int(env["GITHUB_RUN_ID"]), jobs)
        if env.get("FAILURE_REPORT_DIR"):
            _failure_report(env, rows, jobs, recorded, read_log=read_log)
    summary("\n".join([*(f"- {name}: {observed.get(name, {}).get('result', 'missing')}" for name in required),
                       *(f"- WAIVED {note}" for note in notes)]), env)
    for note in notes:
        print(f"::warning title=Waived test::{note}", flush=True)
    require_gate(needs, required, lanes=lane_set.from_flags(json.loads(env.get("LANES") or "null")), policy=policy)


def _failure_report(env: dict, rows: list[dict], jobs: dict, recorded: list[dict], *, read_log=None) -> None:
    repository, run_id = env["GITHUB_REPOSITORY"], int(env["GITHUB_RUN_ID"])
    read_log = read_log or (lambda job_id: failure_report.fetch_log(repository, job_id))
    verdict = waiver.verdicts(jobs, recorded, run_id)
    failures = failure_report.collect(rows, verdict, read_log=read_log)
    auto = waiver.auto_waived(jobs, recorded, run_id)
    _excused, blocking = waiver.auto_waive(jobs)
    lost = failure_report.lost_coverage(jobs)
    claim_tag = env["RELEASE_CLAIM_TAG"]
    version = (parse_attempt_ref(claim_tag) or ("X.Y.Z", 0))[0]
    # A retry's reused jobs skipped in this run and are not red; name them so the reader knows
    # their verdict is the earlier run's.
    reused = resume.reused_jobs(json.loads(env["RELEASE_NEEDS"]))
    text = failure_report.markdown(
        failures, title=f"Stable release failure report: {claim_tag} (run {run_id})", auto=auto, lost=lost,
        publish_hint=f"Read it, then `python scripts/release.py publish --version {version} --accept-waived`.",
        reused=reused)
    failure_report.write(env["FAILURE_REPORT_DIR"], text, failure_report.document(
        failures, run_id=run_id, run_attempt=int(env.get("GITHUB_RUN_ATTEMPT") or 1), claim_tag=claim_tag,
        auto=auto, blocking=blocking, lost=lost))
    summary(text, env)


def main(argv: list[str] | None = None, env: dict | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    env = os.environ if env is None else env
    if argv and argv[0] == "gate":
        gate(argv[1:], env)
        return
    if argv and argv[0] == "stage-receipt":
        if len(argv) != 3 or argv[1] != "--receipt" or argv[2] not in RECEIPT_TARGETS:
            raise ValueError("Expected stage-receipt --receipt darwin-arm64|win32-bundle")
        stage_receipt(env, argv[2])
        return
    commands = {"admit": admit, "verify": verify, "transitions": transitions,
                "windows-baseline": windows_baseline,
                "candidate-manifest": candidate_manifest, "complete": complete}
    if len(argv) != 1 or argv[0] not in commands:
        raise ValueError("Expected admit, verify, gate, transitions, windows-baseline, candidate-manifest, "
                         "stage-receipt or complete")
    commands[argv[0]](env)


if __name__ == "__main__":
    main()
