"""The ``publish/publish`` step: write-once copy of validated archives to Docker Hub.

Order, per variant (slim, then desktop), each ending in one outcome written to
``$GITHUB_OUTPUT`` before the next variant starts:

0. Before any network call: attempt 1 of a run of the upstream repository, valid plan outputs
   and a ``validated.json`` naming only the validate step's own paths; no credentials makes
   every variant ``error``.
1. The tag and destination are rendered from the trusted ``PR``/``HEAD_SHA``/``BASE``; nothing
   is read from an artifact but the validated local path and manifest digest.
2. The PR is rechecked: closed (``closed``) or a new head (``stale-head``) stops this and every
   later write; an unreadable answer is ``error``.
3. The registry is read anonymously: an existing tag is never overwritten. For a variant this
   run built, it is ``existing`` only when it serves the validated manifest digest (the same
   bytes). For a variant this run did not build there are no bytes to compare: it is ``existing``
   when its platform and all six labels are this head's (a metadata match, said so in the
   detail). Anything else is ``conflict``; a read error is ``error``. An absent tag this run did
   not build is ``missing``.
4. An absent built variant is first staged: skopeo copies the archive with ``--preserve-digests``
   to ``…@<validated digest>``, which pushes the blobs and the manifest with no tag (minutes for
   desktop); the digest it wrote must be the validated one. Then, immediately before the tag:
   the tag is read once more (Docker Hub has no conditional push), then the PR is rechecked
   (closed, a new head or an unreadable answer: no tag is written, and the outcome stops every
   later write). Only then does a second copy, ``…@<digest>`` to ``…:<tag>``, write the tag on the staged
   manifest (no layer is uploaded again). The digest it wrote and the digest the registry then
   serves under the tag must both equal the validated one (``published``), else ``error``. The
   token reaches skopeo only on stdin; skopeo's auth file is removed and skopeo logged out
   whatever happens.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from scripts.ci.docker_preview import actions, gate, github, oci, pr, registry, stamp, tags

API = "https://api.github.com"
DESTINATION = f"docker://{registry.IMAGE}"
VARIANTS = ("slim", "desktop")
MAX_CONFIG_BYTES = 1024 * 1024
DISK_MARGIN_BYTES = 1024**3
_SECRETS = ("DOCKERHUB_USERNAME", "DOCKERHUB_TOKEN", "GH_TOKEN")

# (argv, stdin bytes, child environment) -> (exit code, output)
Commands = Callable[[list[str], bytes | None, Mapping[str, str]], tuple[int, str]]


def run_command(argv: list[str], stdin: bytes | None, env: Mapping[str, str]) -> tuple[int, str]:
    done = subprocess.run(argv, input=stdin, env=dict(env), capture_output=True, timeout=3600, check=False)
    return done.returncode, (done.stdout + done.stderr).decode("utf-8", "replace")


@dataclass(frozen=True)
class Outcome:
    outcome: str
    digest: str = ""
    detail: str = ""
    stops: bool = False  # the PR moved or cannot be read: no later variant may be written


class Refused(Exception):
    """The step's inputs are not the trusted ones; nothing may be written."""


SAME_BUILD = "the same manifest digest as this run's build"
METADATA_MATCH = "metadata match: linux/amd64 and this head's six labels; the bytes were not compared"


@dataclass(frozen=True)
class Inputs:
    pr: int
    head_sha: str
    base: str
    version: str
    tags: dict[str, str]
    validated: dict[str, dict]
    temp: Path


def _inputs(env: Mapping[str, str]) -> Inputs:
    if env.get("GITHUB_RUN_ATTEMPT") != "1":
        raise Refused("re-runs are refused; comment /preview with the full head SHA again")
    if env.get("GITHUB_REPOSITORY") != gate.REPOSITORY:
        raise Refused(f"publishing runs only in {gate.REPOSITORY}")
    number, head_sha, temp = env.get("PR", ""), env.get("HEAD_SHA", ""), env.get("RUNNER_TEMP", "")
    if pr.PR_PATTERN.fullmatch(number) is None or pr.SHA_PATTERN.fullmatch(head_sha) is None or not temp:
        raise Refused("the PR, head or RUNNER_TEMP is not valid")
    if stamp.VERSION_PATTERN.fullmatch(env.get("VERSION", "")) is None:
        raise Refused("the version is not valid")
    try:
        slim = tags.render(env.get("BASE", ""), int(number), head_sha)
    except tags.PreviewTagError as error:
        raise Refused(str(error)) from None
    variants = oci.parse_variants(env.get("VARIANTS", ""))
    if variants is None:
        raise Refused("VARIANTS is not a list of known variants")
    try:
        validated = json.loads((Path(temp) / "validated.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        raise Refused("validated.json is missing or unreadable") from None
    if not isinstance(validated, dict) or sorted(validated) != sorted(variants):
        raise Refused("validated.json does not hold exactly the planned variants")
    for variant, value in validated.items():
        expected_path = str(Path(temp) / "in" / f"preview-image-{variant}" / f"{variant}.oci.tar")
        if (not isinstance(value, dict) or value.get("path") != expected_path
                or not isinstance(value.get("manifestDigest"), str)
                or registry.DIGEST_PATTERN.fullmatch(value["manifestDigest"]) is None
                or not gate.positive_int(value.get("size"), 2**63)):
            raise Refused(f"validated.json's {variant} entry is not the validate step's")
    names = {"slim": slim, "desktop": tags.require_preview(f"{slim}-desktop").tag}
    return Inputs(pr=int(number), head_sha=head_sha, base=env["BASE"], version=env["VERSION"], tags=names,
                  validated=validated, temp=Path(temp))


def identity(transport: registry.Transport, tag: str, variant: str, inputs: Inputs) -> Outcome:
    """``existing`` when ``tag`` holds this run's validated build of ``variant`` (same manifest
    digest) or, when this run built none, an image whose platform and six labels are this head's
    (a metadata match); else ``conflict``."""
    body, digest, _ = registry.get_manifest(transport, tag)
    if f"sha256:{hashlib.sha256(body).hexdigest()}" != digest:
        return Outcome("conflict", "", "the registry's manifest does not match its digest")
    built = inputs.validated.get(variant)
    if built is not None:
        if digest != built["manifestDigest"]:
            return Outcome("conflict", digest, f"the tag holds {digest}, not this run's build {built['manifestDigest']}")
        return Outcome("existing", digest, SAME_BUILD)
    try:
        manifest = json.loads(body)
        config_digest = manifest["config"]["digest"]
    except (ValueError, TypeError, KeyError):
        return Outcome("conflict", digest, "the existing manifest is not an OCI image manifest")
    if manifest.get("mediaType") != oci.OCI_MANIFEST or not isinstance(config_digest, str):
        return Outcome("conflict", digest, "the existing manifest is not an OCI image manifest")
    try:
        config = json.loads(registry.get_blob(transport, config_digest, MAX_CONFIG_BYTES))
        labels = config["config"]["Labels"]
    except (ValueError, TypeError, KeyError):
        return Outcome("conflict", digest, "the existing image has no readable labels")
    if not isinstance(config, dict) or not isinstance(labels, dict):
        return Outcome("conflict", digest, "the existing image has no readable labels")
    if config.get("os") != "linux" or config.get("architecture") != "amd64" or "variant" in config:
        return Outcome("conflict", digest, "the existing image is not linux/amd64")
    wanted = oci.expected_labels(oci.Expected(inputs.pr, inputs.head_sha, inputs.base, inputs.version, variant))
    for key, value in wanted.items():
        if labels.get(key) != value:
            return Outcome("conflict", digest, f"the existing image's {key} is not this run's")
    return Outcome("existing", digest, METADATA_MATCH)


@dataclass
class Context:
    env: Mapping[str, str]
    inputs: Inputs
    run: Commands
    transport: registry.Transport
    free_bytes: Callable[[str], int]
    fetch: github.Fetch

    def child_env(self, **extra: str) -> dict[str, str]:
        return {**{key: value for key, value in self.env.items() if key not in _SECRETS}, **extra}


def _write_refusal(inputs: Inputs, variant: str, tag: str, destination: str) -> str | None:
    """Why writing ``destination`` is not exactly this run's ``variant`` preview, else None: the
    preview tag ``tag``, or this run's validated build of ``variant`` by digest (no tag).

    The Docker Hub credential can also write release tags and other repositories, so nothing else
    may be written."""
    if tag != inputs.tags.get(variant):
        return "not this run's tag"
    parsed = tags.parse(tag)
    if parsed is None:
        return "not a preview tag"
    if parsed.pr != inputs.pr:
        return "not this run's PR"
    if parsed.commit != inputs.head_sha[:7]:
        return "not this run's commit"
    if parsed.arch is not None:
        return "a single-arch tag"
    if parsed.desktop != (variant == "desktop"):
        return f"not the {variant} tag"
    allowed = {"docker://docker.io/nousresearch/hermes-agent:" + tag}
    if variant in inputs.validated:
        allowed.add("docker://docker.io/nousresearch/hermes-agent@" + inputs.validated[variant]["manifestDigest"])
    if destination not in allowed:
        return "not the preview repository, or not this run's build"
    return None


def _digest_written(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig").strip() if path.exists() else ""


def _skopeo_copy(ctx: Context, auth: Path, digest_file: Path, source: str, destination: str,
                 **extra_env: str) -> bool:
    argv = ["skopeo", "copy", "--authfile", str(auth), "--preserve-digests", "--digestfile", str(digest_file),
            source, destination]
    code, output = ctx.run(argv, None, ctx.child_env(**extra_env))
    print(output)
    return code == 0


def _stage_then_tag(ctx: Context, variant: str, tag: str, auth: Path, staged: str,
                    destination: str) -> Outcome | None:
    """Logged in: push the blobs and the manifest by digest (no tag), then, right before the tag,
    recheck the PR and that the tag is absent, and write the tag on the staged manifest. None
    once the tag is written; else the outcome, with no tag written by this run."""
    inputs, entry = ctx.inputs, ctx.inputs.validated[variant]
    stage_file = inputs.temp / f"digest-{variant}"
    scratch = inputs.temp / "skopeo-tmp"
    scratch.mkdir(mode=0o700, exist_ok=True)
    if not _skopeo_copy(ctx, auth, stage_file, f"oci-archive:{entry['path']}", staged, TMPDIR=str(scratch)):
        return Outcome("error", "", "skopeo copy by digest failed; no tag written")
    written = _digest_written(stage_file)
    if written != entry["manifestDigest"]:
        return Outcome("error", "", f"staged digest {written or 'nothing'}, not {entry['manifestDigest']}; "
                                    "no tag written")
    # Docker Hub has no conditional push. Check the tag and then recheck the PR as the last
    # decision before assigning it; the upload took minutes and may have outlasted the head.
    present = registry.head_manifest(ctx.transport, tag)
    state = pr.recheck_pr(ctx.fetch, inputs.pr, inputs.head_sha)
    if state != "ok":
        return Outcome(state, "", f"PR #{inputs.pr} recheck before tagging: {state}; staged by digest only, "
                                  "no tag written", stops=True)
    if present is not None:
        return identity(ctx.transport, tag, variant, inputs)
    if not _skopeo_copy(ctx, auth, inputs.temp / f"tag-digest-{variant}", staged, destination):
        return Outcome("error", "", "skopeo tag copy failed")
    return None


def copy(ctx: Context, variant: str, tag: str) -> Outcome:
    """The validated archive of ``variant`` staged by digest, then tagged ``tag`` (see the module
    docstring), verified twice; logs out in any case. Anything but this run's build of ``variant``
    by digest and its preview tag is refused before any command or request. A tag that appeared
    since ``decide`` read it is never copied over: ``existing`` or ``conflict``."""
    inputs, entry = ctx.inputs, ctx.inputs.validated[variant]
    staged, destination = f"{DESTINATION}@{entry['manifestDigest']}", f"{DESTINATION}:{tag}"
    for target in (staged, destination):
        refusal = _write_refusal(inputs, variant, tag, target)
        if refusal is not None:
            return Outcome("error", "", f"refused to write {target!r}: {refusal}")
    code, _ = ctx.run(["skopeo", "--version"], None, ctx.child_env())
    if code != 0:
        return Outcome("error", "", "skopeo is not available")
    if ctx.free_bytes(str(inputs.temp)) < 2 * entry["size"] + DISK_MARGIN_BYTES:
        return Outcome("error", "", "not enough disk space to copy the image")
    auth_dir = inputs.temp / "auth"
    auth = auth_dir / "auth.json"
    old_umask = os.umask(0o077)
    try:
        auth_dir.mkdir(mode=0o700, exist_ok=True)
        login = ["skopeo", "login", "--authfile", str(auth), "--username", ctx.env["DOCKERHUB_USERNAME"],
                 "--password-stdin", registry.REGISTRY]
        if ctx.run(login, ctx.env["DOCKERHUB_TOKEN"].encode("utf-8"), ctx.child_env())[0] != 0:
            return Outcome("error", "", "registry login failed")
        stopped = _stage_then_tag(ctx, variant, tag, auth, staged, destination)
    finally:
        try:
            ctx.run(["skopeo", "logout", "--authfile", str(auth), registry.REGISTRY], None, ctx.child_env())
        finally:
            auth.unlink(missing_ok=True)
            shutil.rmtree(auth_dir, ignore_errors=True)
            os.umask(old_umask)
    if stopped is not None:
        return stopped
    written = _digest_written(inputs.temp / f"tag-digest-{variant}")
    if written != entry["manifestDigest"]:
        return Outcome("error", "", f"skopeo tagged digest {written or 'nothing'}, not {entry['manifestDigest']}")
    served = registry.head_manifest(ctx.transport, tag)
    if served != entry["manifestDigest"]:
        return Outcome("error", "", f"tagged, but the registry serves {served or 'nothing'}")
    return Outcome("published", entry["manifestDigest"], "")


def decide(ctx: Context, variant: str) -> Outcome:
    """The outcome of ``variant`` once its PR recheck passed: existing, conflict, missing, or a copy."""
    tag = ctx.inputs.tags[variant]
    try:
        present = registry.head_manifest(ctx.transport, tag)
        if present is not None:
            return identity(ctx.transport, tag, variant, ctx.inputs)
        if variant not in ctx.inputs.validated:
            return Outcome("missing", "", "deleted since planning; comment /preview with the full head SHA again")
        return copy(ctx, variant, tag)
    except registry.RegistryError as error:
        return Outcome("error", "", str(error))


def _write(env: Mapping[str, str], variant: str, outcome: Outcome) -> None:
    actions.write_outputs(env, {f"{variant}-outcome": outcome.outcome, f"{variant}-digest": outcome.digest,
                                f"{variant}-detail": outcome.detail})
    print(f"{variant}: {outcome.outcome} {outcome.digest} {outcome.detail}".rstrip())


def main(env: Mapping[str, str], *, run: Commands = run_command, transport: registry.Transport | None = None,
         fetch: github.Fetch | None = None, free_bytes: Callable[[str], int] | None = None) -> int:
    try:
        inputs = _inputs(env)
    except Refused as refused:
        actions.annotate("error", "Preview publish refused", str(refused))
        return 1
    if not env.get("DOCKERHUB_USERNAME") or not env.get("DOCKERHUB_TOKEN"):
        actions.annotate("error", "Registry credentials missing",
                         "the container-publish environment has no Docker Hub credentials")
        for variant in VARIANTS:
            _write(env, variant, Outcome("error", "", "registry credentials missing"))
        return 0
    fetch = fetch or github.http_fetch(API, env.get("GH_TOKEN"))
    ctx = Context(env, inputs, run, transport or registry.https_transport(),
                  free_bytes or (lambda path: shutil.disk_usage(path).free), fetch)
    stopped: Outcome | None = None
    try:
        for variant in VARIANTS:
            if stopped is None:
                state = pr.recheck_pr(fetch, inputs.pr, inputs.head_sha)
                if state != "ok":
                    # A closed PR, a new head or an unreadable answer stops this and every later write.
                    stopped = Outcome(state, "", f"PR #{inputs.pr} recheck: {state}")
            outcome = stopped or decide(ctx, variant)
            _write(env, variant, outcome)
            if stopped is None and outcome.stops:
                stopped = Outcome(outcome.outcome, "", f"PR #{inputs.pr} recheck: {outcome.outcome}")
    except Exception as error:
        # Outcomes already written stay; the report shows the rest as unknown.
        actions.annotate("error", "Preview publish crashed", f"{type(error).__name__}: {error}")
        raise
    return 0
