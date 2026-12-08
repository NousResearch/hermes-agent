"""Trusted publish of a tested preview image: decide, verify the archive, push, manifest, comment.

Runs from main's checkout in a ``workflow_run`` workflow. Every value that names or checks an
image (PR number, head commit, tag, base release, stamp version) comes from the GitHub API and
main's git history, never from the build run's artifacts, which are PR code's output.
"""
from __future__ import annotations

import hashlib
import json
import re
import stat
import subprocess
import tarfile
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from scripts.ci.docker_preview.base import base_release
from scripts.ci.docker_preview.github import Fetch, get, pages
from scripts.ci.docker_preview.tags import PreviewTag, PreviewTagError, parse, render, require_preview

# The GitHub environment holding DOCKERHUB_USERNAME and DOCKERHUB_TOKEN. The workflow writes it
# literally in each job that reads them; a test keeps the two equal.
PUBLISH_ENVIRONMENT = "container-publish"

# The build workflow whose finished runs are published. Its name alone is not enough: a PR can
# add a workflow with the same name, and workflow_run then fires for that one too.
BUILD_WORKFLOW = ".github/workflows/docker-preview.yml"
LABEL = "preview-image"
VARIANTS = ("slim", "desktop")
ARCHES = ("amd64", "arm64")
IMAGE = "nousresearch/hermes-agent"
# Job and step names of docker.yml's release test phase inside the caller run ("image / …").
TEST_STEP = "Run docker integration tests"
PHASE_GATE = "image / Docker phase requirements met"
# docker.yml's release test phase names each tested archive docker-test-image-<variant>-<arch>-<tag>.
_ARCHIVE_RE = re.compile(r"docker-test-image-(?:slim|desktop)-(?:amd64|arm64)-(.+)")
_SHA40 = re.compile(r"[0-9a-f]{40}")
# An image Id or a registry digest.
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
# docker.yml saves the image it tested under this name, and nothing else.
_TESTED_NAME = "nousresearch/hermes-agent:test"
_STAMP_PATH = "/opt/hermes/install-stamp.json"
# The preview comment: written by the workflow's token, found again by author and marker.
MARKER = "<!-- hermes-preview-image -->"
_BOT = "github-actions[bot]"
_HISTORY = re.compile(r"<!-- hermes-preview-image-history (.*?) -->", re.DOTALL)
# A local rev-list answers in well under a second; a hung git must not hold the job.
_GIT_TIMEOUT_SECONDS = 60

# Runs ``docker <args>`` and returns its stdout; raises when docker exits non-zero.
Docker = Callable[[list[str]], str]


class PublishRefused(RuntimeError):
    """The publish must not go on: the PR, the run or the archive is not what it must be."""


@dataclass(frozen=True)
class Decision:
    publish: bool
    comment: bool
    reason: str
    pr: int | None = None
    head_sha: str | None = None
    tag: str | None = None
    base: str | None = None
    version: str | None = None
    notice: str | None = None


@dataclass(frozen=True)
class Trusted:
    """What decide derived from the API and main's git: the only names the later jobs use."""
    pr: int
    head_sha: str
    tag: str
    base: str
    version: str


def require_open_labelled_head(github: Fetch, repository: str, pr: int, head_sha: str) -> dict:
    """The PR as the API shows it now, or PublishRefused unless it is open, its head is still
    ``head_sha`` in this repository, and it carries the preview-image label.

    decide, each push leg (before it logs in) and the manifest job (before it writes the tags)
    call this, so a label removed, a PR closed or a commit pushed after decide stops the publish.
    """
    data = get(github, f"/repos/{repository}/pulls/{pr}")
    if data.get("state") != "open":
        raise PublishRefused(f"PR #{pr} is {data.get('state')}, not open")
    head = data.get("head") or {}
    head_repository = (head.get("repo") or {}).get("full_name")
    if head_repository != repository:
        raise PublishRefused(f"PR #{pr} comes from {head_repository}, not {repository}")
    if head.get("sha") != head_sha:
        raise PublishRefused(f"PR #{pr} moved on to {head.get('sha')}; this build is of {head_sha}")
    if LABEL not in [label.get("name") for label in data.get("labels") or []]:
        raise PublishRefused(f"PR #{pr} no longer carries the {LABEL} label")
    return data


def label_actor_allowed(events: list[dict], pr_author: str | None) -> bool:
    """Whether whoever applied preview-image may start a publish, from the PR's issue events.

    Answer A (in force): yes. Applying a label needs triage access, and a same-repository
    author with write access may label their own PR. Answer B would require the newest
    ``labeled`` event for preview-image to come from someone other than ``pr_author`` with
    write access or higher, and from no bot actor such as ``github-actions[bot]``: the PR's own
    workflow can apply the label with its token, so B would otherwise let the PR label itself.
    """
    return True


def trusted_version(repo: Path, head: str, base: str) -> str:
    """The version the image must have stamped: ``<base>+<distance>.g<short sha>``, counted from
    the base release (exactly ``<base>`` when ``head`` is that release's commit).

    The build stamps what ``scripts/releases/distance.py`` computes from the highest release
    reachable from the head, so a release tag pushed onto a PR-only commit would make a preview
    carry a release version; counting from the base, which comes from main, never does.
    """
    distance = _git(repo, "rev-list", "--count", f"v{base}..{head}")
    if distance == "0":
        return base
    return f"{base}+{distance}.g{_git(repo, 'rev-parse', '--short=7', head)}"


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8",
                                   timeout=_GIT_TIMEOUT_SECONDS).strip()


def decide(run: dict, *, repository: str, github: Fetch, hub: Fetch, repo: Path,
           main_ref: str = "origin/main") -> Decision:
    """Whether the finished build ``run`` (the ``workflow_run`` payload) is published, and
    under which trusted names. A skip is a decision; a malformed payload raises."""
    if run.get("event") != "pull_request":
        return _skip(f"the build ran for {run.get('event')!r}, not for pull_request")
    if run.get("conclusion") != "success":
        return _skip(f"the build concluded {run.get('conclusion')!r}, not success")
    head_repository = (run.get("head_repository") or {}).get("full_name")
    if head_repository != repository:
        return _skip(f"the build ran for {head_repository!r}, not {repository}")
    if run.get("path") != BUILD_WORKFLOW:
        return _skip(f"the run is {run.get('path')!r}, not {BUILD_WORKFLOW}")
    pulls = run.get("pull_requests") or []
    if len(pulls) != 1:
        return _skip(f"the run names {len(pulls)} pull requests; a preview needs exactly one pull request")
    pr = _json_int(pulls[0].get("number"), "PR number")
    head_sha = _head_sha(run.get("head_sha"))
    run_id = _json_int(run.get("id"), "run id")
    try:
        pull = require_open_labelled_head(github, repository, pr, head_sha)
    except PublishRefused as refused:
        return _skip(str(refused))
    events = pages(github, f"/repos/{repository}/issues/{pr}/events")
    if not label_actor_allowed(events, (pull.get("user") or {}).get("login")):
        return _skip(f"the {LABEL} label on PR #{pr} was applied by someone who may not start a publish")
    base = base_release(repo, head_sha, main_ref)
    tag = render(base, pr, head_sha)
    version = trusted_version(repo, head_sha, base)
    publishing = Decision(publish=True, comment=True, reason="", pr=pr, head_sha=head_sha, tag=tag, base=base,
                          version=version)
    artifacts = pages(github, f"/repos/{repository}/actions/runs/{run_id}/artifacts", "artifacts")
    missing = _missing_archives(artifacts, tag)
    if missing:
        built = _bases_built_instead(artifacts, tag)
        if built:
            notice = (f"the build named its archives for base {', '.join(sorted(built))}, but main's git "
                      f"now gives base {base}; nothing is published for {tag}")
            return replace(publishing, publish=False, comment=False, reason=notice, notice=notice)
        return replace(publishing, publish=False, comment=False, reason=f"the run has no tested archive {missing[0]}")
    _require_tested(pages(github, f"/repos/{repository}/actions/runs/{run_id}/jobs", "jobs"))
    if all(hub_tag_exists(hub, f"{tag}{suffix}") for suffix in ("", "-desktop")):
        return replace(publishing, publish=False, reason=f"{tag} and {tag}-desktop are already on Docker Hub")
    return publishing


def build_job_name(variant: str, arch: str) -> str:
    return f"image / Build and test image ({variant}/{arch})"


def _require_tested(jobs: list[dict]) -> None:
    """PublishRefused unless the phase gate and all four build jobs passed and each ran the
    docker integration tests (a skipped step means a caller passed skip-tests)."""
    by_name = {job.get("name"): job for job in jobs}
    if (by_name.get(PHASE_GATE) or {}).get("conclusion") != "success":
        raise PublishRefused(f"the run's {PHASE_GATE!r} did not pass, so the image was not tested")
    for variant in VARIANTS:
        for arch in ARCHES:
            job = by_name.get(build_job_name(variant, arch)) or {}
            if job.get("conclusion") != "success":
                raise PublishRefused(f"{build_job_name(variant, arch)!r} did not pass, so it was not tested")
            steps = {step.get("name"): step.get("conclusion") for step in job.get("steps") or []}
            if steps.get(TEST_STEP) != "success":
                raise PublishRefused(f"{build_job_name(variant, arch)!r} did not run {TEST_STEP!r}: untested")


def hub_tag_exists(hub: Fetch, tag: str) -> bool:
    """Whether Docker Hub lists ``tag`` (anonymous read); anything but 200 or 404 raises."""
    path = f"/v2/repositories/{IMAGE}/tags/{tag}"
    status, _ = hub("GET", path, None)
    if status not in (200, 404):
        raise RuntimeError(f"GET {path}: HTTP {status}")
    return status == 200


def archive_name(variant: str, arch: str, tag: str) -> str:
    return f"docker-test-image-{variant}-{arch}-{tag}"


def _missing_archives(artifacts: list[dict], tag: str) -> list[str]:
    present = {artifact.get("name") for artifact in artifacts if not artifact.get("expired")}
    return [name for name in (archive_name(v, a, tag) for v in VARIANTS for a in ARCHES) if name not in present]


def _bases_built_instead(artifacts: list[dict], tag: str) -> set[str]:
    """Other bases this same PR and commit were built on: the build and main's git disagree."""
    wanted = require_preview(tag)
    bases = set()
    for artifact in artifacts:
        name = artifact.get("name")
        # Artifact names are the PR run's output: anything, not always a string.
        match = _ARCHIVE_RE.fullmatch(name) if isinstance(name, str) else None
        built = parse(match.group(1)) if match else None
        if built and (built.pr, built.commit) == (wanted.pr, wanted.commit) and built.base != wanted.base:
            bases.add(built.base)
    return bases


def _skip(reason: str) -> Decision:
    return Decision(publish=False, comment=False, reason=reason)


def _json_int(value: Any, what: str) -> int:
    # bool is an int to Python, never a number to GitHub.
    if isinstance(value, bool) or not isinstance(value, int):
        raise PublishRefused(f"malformed run object: {what} {value!r}")
    return value


def _head_sha(value: Any) -> str:
    if not isinstance(value, str) or _SHA40.fullmatch(value) is None:
        raise PublishRefused(f"malformed run object: head SHA {value!r}")
    return value


def verify_archive(directory: Path, trusted: Trusted, variant: str, arch: str, *, docker: Docker,
                   github: Fetch, repository: str) -> str:
    """Load the downloaded archive and return its image Id, or PublishRefused unless it is the
    tested image of the trusted build: the tested bytes (sha256), ``identity.json`` naming the
    trusted tag, commit, arch and variant, one image saved as ``:test``, the loaded image's Id,
    architecture and OS, and its install stamp (commit, base, version from main's git). The PR
    is read again last, right before the workflow logs in to Docker Hub.
    """
    archive = directory / f"image-{arch}.tar"
    recorded = (directory / f"image-{arch}.tar.sha256").read_text(encoding="utf-8-sig").split()[0]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != recorded:
        raise PublishRefused(f"{archive.name} differs from the tested archive (sha256)")
    identity = json.loads((directory / "identity.json").read_text(encoding="utf-8-sig"))
    expected = (trusted.tag, trusted.head_sha, arch, variant)
    if (identity.get("tag"), identity.get("commit"), identity.get("arch"), identity.get("variant")) != expected:
        raise PublishRefused(f"identity.json names {identity!r}, not tag, commit, arch, variant {expected!r}")
    image_id = identity.get("imageId")
    if _DIGEST.fullmatch(str(image_id)) is None:
        raise PublishRefused(f"identity.json image Id {image_id!r} is not an image Id")
    _require_one_tested_image(archive, image_id)
    docker(["load", "--input", str(archive)])
    loaded = json.loads(docker(["image", "inspect", image_id]))[0]
    if (loaded.get("Id"), loaded.get("Architecture"), loaded.get("Os")) != (image_id, arch, "linux"):
        raise PublishRefused(f"the loaded image is {loaded.get('Id')} {loaded.get('Os')}/{loaded.get('Architecture')}, "
                             f"not the tested {image_id} linux/{arch}")
    _require_stamp(docker, image_id, arch, trusted)
    require_open_labelled_head(github, repository, trusted.pr, trusted.head_sha)
    return image_id


def _require_one_tested_image(archive: Path, image_id: str) -> None:
    """``docker load`` tags whatever the archive names: it must hold exactly the one image the
    build tested, saved as ``:test``, whose config is ``image_id`` (the push then tags that
    image by its Id, never by name, and the loaded Id is checked against the same value)."""
    with tarfile.open(archive) as tar:
        try:
            member = tar.extractfile("manifest.json")
        except KeyError:
            member = None
        images = json.load(member) if member is not None else None
    if not isinstance(images, list) or len(images) != 1 or images[0].get("RepoTags") != [_TESTED_NAME]:
        raise PublishRefused(f"{archive.name}'s manifest.json must hold one image tagged {_TESTED_NAME}: {images!r}")
    config = images[0].get("Config")
    if config != f"blobs/sha256/{image_id.removeprefix('sha256:')}":
        raise PublishRefused(f"{archive.name}'s image has Config {config!r}, not the image {image_id}")


def _require_stamp(docker: Docker, image_id: str, arch: str, trusted: Trusted) -> None:
    """The install stamp, copied out of a created container that never runs (created for the
    image's own platform, which need not be the runner's)."""
    container = docker(["create", "--platform", f"linux/{arch}", image_id]).strip()
    try:
        with tempfile.TemporaryDirectory() as scratch:
            copy = Path(scratch) / "install-stamp.json"
            # -L resolves a link in the image inside the container's root, never on the runner.
            docker(["cp", "-L", f"{container}:{_STAMP_PATH}", str(copy)])
            # The copy is PR-built bytes on the runner: a link would open a runner file, and a
            # FIFO would block, so it is checked without following it before it is opened.
            if not stat.S_ISREG(copy.lstat().st_mode):
                raise PublishRefused(f"the image's {_STAMP_PATH} is not a regular file")
            stamp = json.loads(copy.read_text(encoding="utf-8-sig"))
    finally:
        docker(["rm", container])
    actual = (stamp.get("commit"), stamp.get("baseVersion"), stamp.get("displayVersion"))
    if actual != (trusted.head_sha, trusted.base, trusted.version):
        raise PublishRefused(f"the install stamp says commit, base, version {actual!r}, not "
                             f"{(trusted.head_sha, trusted.base, trusted.version)!r}")


def push(tag: str, variant: str, arch: str, image: str, *, pr: int, head_sha: str, docker: Docker,
         github: Fetch, repository: str) -> str:
    """Push the verified ``image`` (an Id) as ``<tag>-<arch>[-desktop]`` and return its digest.

    The name is parsed before any docker call and refused unless it is a contract preview, so no
    input can make this push a release, alias or another PR's name; the PR is read once more.
    """
    name = f"{tag}-{arch}{_suffix(variant)}"
    _require_this_build(require_preview(name), pr, head_sha)
    if _DIGEST.fullmatch(image) is None:
        raise PublishRefused(f"{image!r} is not an image Id")
    require_open_labelled_head(github, repository, pr, head_sha)
    ref = f"{IMAGE}:{name}"
    docker(["tag", image, ref])
    docker(["push", ref])
    digest = docker(["buildx", "imagetools", "inspect", ref, "--format", "{{json .Manifest.Digest}}"]).strip()
    digest = digest.strip('"')
    if _DIGEST.fullmatch(digest) is None:
        raise PublishRefused(f"pushed {ref}, but its digest reads {digest!r}")
    return digest


def _suffix(variant: str) -> str:
    return "-desktop" if variant == "desktop" else ""


def _require_this_build(preview: PreviewTag, pr: int, head_sha: str) -> None:
    """PublishRefused unless ``preview`` names PR ``pr`` at ``head_sha``: the PR that is read
    again is the one whose tag is written."""
    if (preview.pr, preview.commit) != (pr, head_sha[:7]):
        raise PublishRefused(f"{preview.tag!r} is PR #{preview.pr} at {preview.commit}, "
                             f"not PR #{pr} at {head_sha[:7]!r}")


def manifest(tag: str, digests: Path, *, pr: int, head_sha: str, docker: Docker, github: Fetch,
             repository: str) -> list[str]:
    """Write the slim and desktop manifest lists from the pushed per-arch digests and verify
    each holds exactly those two; the PR is read again right before the first tag is written."""
    _require_this_build(_require_slim(tag), pr, head_sha)
    names = [f"{tag}{_suffix(variant)}" for variant in VARIANTS]
    pushed = {variant: [_digest_of(digests, variant, arch, tag) for arch in ARCHES] for variant in VARIANTS}
    require_open_labelled_head(github, repository, pr, head_sha)
    refs = []
    for variant, name in zip(VARIANTS, names):
        ref = f"{IMAGE}:{name}"
        docker(["buildx", "imagetools", "create", "-t", ref, *(f"{IMAGE}@{digest}" for digest in pushed[variant])])
        listed = json.loads(docker(["buildx", "imagetools", "inspect", ref, "--raw"])).get("manifests") or []
        actual = [entry.get("digest") for entry in listed]
        if len(actual) != 2 or set(actual) != set(pushed[variant]):
            raise PublishRefused(f"the manifest list {ref} holds {actual}, not exactly {pushed[variant]}")
        refs.append(ref)
    return refs


def _require_slim(tag: str) -> PreviewTag:
    # A single-arch or desktop name would parse too, once suffixed; only the slim list's may.
    slim = require_preview(tag)
    if slim.arch is not None or slim.desktop:
        raise PreviewTagError(f"not a preview tag of a slim manifest list: {tag!r}")
    return slim


def _digest_of(digests: Path, variant: str, arch: str, tag: str) -> str:
    digest = (digests / f"docker-preview-digest-{variant}-{arch}-{tag}" / f"{arch}.digest").read_text(
        encoding="utf-8").strip()
    if _DIGEST.fullmatch(digest) is None:
        raise PublishRefused(f"the pushed {variant}/{arch} digest {digest!r} is not a digest")
    return digest


def comment(tag: str, *, pr: int, head_sha: str, github: Fetch, repository: str, approved_by: str = "") -> str:
    """Add the published ``tag`` (built from ``head_sha``) to the PR's one preview comment and
    return ``created`` or ``updated``.

    Only a comment by github-actions[bot] that starts with the marker is ours; a human comment
    carrying the marker is left alone. "Latest" names this tag only while the PR head is still
    ``head_sha``, so an older commit's late publish never replaces a newer one: it is listed under
    "Earlier builds". The history kept in the comment is display only; names that are not this
    PR's slim previews are dropped when it is read back, and a history that cannot be read
    starts again empty with a warning.
    """
    _require_this_build(_require_slim(tag), pr, head_sha)
    head = (get(github, f"/repos/{repository}/pulls/{pr}").get("head") or {}).get("sha")
    ours = next((entry for entry in pages(github, f"/repos/{repository}/issues/{pr}/comments")
                 if (entry.get("user") or {}).get("login") == _BOT
                 and str(entry.get("body") or "").startswith(MARKER)), None)
    latest, earlier = _history(ours, pr)
    if head == head_sha:
        earlier.insert(0, latest)
        latest = tag
    else:
        earlier.insert(0, tag)
    earlier = [name for name in dict.fromkeys(earlier) if name is not None and name != latest]
    approval = f"`{tag}` was published after approval by {approved_by}." if approved_by else None
    body = _comment_body(latest, earlier, tag, approval)
    if ours is not None:
        _write(github, "PATCH", f"/repos/{repository}/issues/comments/{ours['id']}", body)
        return "updated"
    _write(github, "POST", f"/repos/{repository}/issues/{pr}/comments", body)
    return "created"


def _write(github: Fetch, method: str, path: str, body: str) -> None:
    status, _ = github(method, path, {"body": body})
    if status not in (200, 201):
        raise RuntimeError(f"{method} {path}: HTTP {status}")


def _history(ours: dict | None, pr: int) -> tuple[str | None, list[str | None]]:
    found = _HISTORY.search(str(ours.get("body") or "")) if ours is not None else None
    try:
        data = json.loads(found.group(1)) if found else {}
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("earlier") or [], list):
        # Anyone with write access can edit the comment; the history is display only, so the
        # job goes on from an empty one. Fixed text: nothing from the comment reaches the log.
        print("::warning title=Preview comment::the image history in the preview comment could not be "
              "read; it starts again from this build")
        data = {}
    latest = data.get("latest")
    return (latest if _is_slim_of(latest, pr) else None,
            [name for name in data.get("earlier") or [] if _is_slim_of(name, pr)])


def _is_slim_of(name: Any, pr: int) -> bool:
    preview = parse(name) if isinstance(name, str) else None
    return preview is not None and preview.pr == pr and preview.arch is None and not preview.desktop


def _comment_body(latest: str | None, earlier: list[str], tag: str, approval: str | None) -> str:
    """The comment; ``approval`` (who approved publishing ``tag`` in this run, if anyone did)
    sits with ``tag``: in the latest block when it is the latest, after the earlier builds
    otherwise."""
    lines = [MARKER, "### Preview image", ""]
    if latest is not None:
        preview = require_preview(latest)
        lines += [
            "| | Image |", "|---|---|",
            f"| Slim | `{IMAGE}:{latest}` |", f"| Desktop | `{IMAGE}:{latest}-desktop` |", "",
            f"Built and tested like a release from {preview.commit} on {preview.base}. On staging Portal pick it "
            "under Previews in an agent's Version cell, or set it as My preview build. A preview counts as its base "
            f"release, {preview.base}, so a change gated on a later release needs staging's minimum lowered or "
            "`AGENT_WEBAPP_PREVIEW_IMAGE`.",
        ]
    else:
        lines.append("No image of this PR's current head yet.")
    if approval is not None and tag == latest:
        lines += ["", approval]
    lines += ["", "These tags are listed for deletion 14 days after this PR closes; agents still on one stop working "
              "once it is deleted. A commit pushed before its build finishes gets no image."]
    if earlier:
        lines += ["", "<details><summary>Earlier builds</summary>", ""]
        for name in earlier:
            preview = require_preview(name)
            lines.append(f"- `{IMAGE}:{name}`, `{IMAGE}:{name}-desktop` ({preview.commit} on {preview.base})")
        lines += ["", "</details>"]
    if approval is not None and tag != latest:
        lines += ["", approval]
    history = json.dumps({"latest": latest, "earlier": earlier})
    lines += ["", f"<!-- hermes-preview-image-history {history} -->", ""]
    return "\n".join(lines)
