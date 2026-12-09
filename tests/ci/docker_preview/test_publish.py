"""The publish step: refuse, recheck, read the registry, then copy write-once and verify.

skopeo, the registry and the GitHub API are fakes that fail the test on any request they do not
expect; nothing reaches a registry or GitHub, and no container tool runs.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from scripts.ci.docker_preview import github, publish, registry
from tests.ci.docker_preview.fakes import read_outputs

HEAD = "1a2b3c4" + "d" * 33
HOST = "docker.io"
ORIGIN = "https://registry-1.docker.io"
TOKEN_URL = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:nousresearch/hermes-agent:pull"
DESTINATION = "docker://docker.io/nousresearch/hermes-agent"
SLIM = "v0.23.3-pr1234-1a2b3c4"
TAGS = {"slim": SLIM, "desktop": f"{SLIM}-desktop"}
PASSWORD = "dockerhub-secret-token"
PULL = "/repos/NousResearch/hermes-agent/pulls/1234"
OCI_MANIFEST = "application/vnd.oci.image.manifest.v1+json"


def sha(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


LOCAL = {variant: sha(f"local manifest {variant}".encode()) for variant in TAGS}


def remote_image(which, **changes):
    """Manifest bytes, config bytes of an image already in the registry under ``which``'s tag."""
    labels = {"org.opencontainers.image.revision": HEAD,
              "org.opencontainers.image.source": "https://github.com/NousResearch/hermes-agent",
              "org.opencontainers.image.version": "0.23.3+12.g1a2b3c4",
              "com.nousresearch.hermes-agent.preview.pr": "1234",
              "com.nousresearch.hermes-agent.preview.variant": which,
              "com.nousresearch.hermes-agent.preview.base": "0.23.3"}
    config = {"os": "linux", "architecture": "amd64", "config": {"Labels": labels}}
    for key, value in changes.items():
        if key.startswith("label:"):
            labels[key[6:]] = value
        elif value is None:
            config.pop(key, None)
        else:
            config[key] = value
    config_bytes = json.dumps(config).encode()
    manifest = {"schemaVersion": 2, "mediaType": changes.get("media_type", OCI_MANIFEST),
                "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": sha(config_bytes),
                           "size": len(config_bytes)}, "layers": []}
    config.pop("media_type", None)
    return json.dumps(manifest).encode(), config_bytes


class Queue(list):
    """The states of one tag, one per manifest request; the last one stays."""


class Registry:
    """Docker Hub: ``tags[tag]`` is None (absent), ``(manifest, config)`` (present), a digest, an
    exception or a ``Queue`` of those; ``header_digest[tag]`` overrides the digest it reports.
    Each request is also logged to the shared ``events`` as ``("registry", method, kind)``."""

    def __init__(self, events=None):
        self.tags: dict = {tag: None for tag in TAGS.values()}
        self.staged: set = set()  # manifest digests pushed with no tag
        self.header_digest: dict = {}
        self.calls: list = []
        self.events: list = [] if events is None else events

    def __call__(self, method, url, headers, max_bytes):
        self.calls.append((method, url))
        assert url == TOKEN_URL or url.startswith(ORIGIN + "/"), url
        if url == TOKEN_URL:
            self.events.append(("registry", method, "token"))
            assert "Authorization" not in headers
            return registry.Response(200, {}, b'{"access_token": "anon"}')
        assert headers.get("Authorization") == "Bearer anon"
        kind, _, ref = url.removeprefix(f"{ORIGIN}/v2/nousresearch/hermes-agent/").partition("/")
        self.events.append(("registry", method, kind))
        if kind == "manifests":
            state = self.tags[ref]
            if isinstance(state, Queue):
                state = state.pop(0) if len(state) > 1 else state[0]
            if isinstance(state, BaseException):
                raise state
            if state is None:
                return registry.Response(404, {}, b"")
            if isinstance(state, str):
                return registry.Response(200, {"docker-content-digest": state}, b"")
            manifest = state[0]
            digest = self.header_digest.get(ref, sha(manifest))
            return registry.Response(200, {"docker-content-digest": digest, "content-type": OCI_MANIFEST},
                                     manifest if method == "GET" else b"")
        if kind == "blobs":
            states = [s for v in self.tags.values() for s in (v if isinstance(v, Queue) else [v])]
            for state in states:
                if isinstance(state, tuple) and sha(state[1]) == ref:
                    return registry.Response(200, {}, state[1])
        raise AssertionError(f"unexpected registry request {method} {url}")


class Skopeo:
    """Records ``(argv, stdin, env)``; a copy to ``…@digest`` is a ``stage`` (blobs and manifest,
    no tag), a copy to ``…:tag`` is a ``tag``. ``fail`` names subcommands or kinds that exit 1. A
    stage writes ``digestfile`` (default the destination digest); a tag writes ``tag_digestfile``
    (default the staged source digest) and makes the registry serve ``serves`` under the tag."""

    def __init__(self, world):
        self.world = world
        self.calls: list = []
        self.fail: set = set()
        self.raises: dict = {}
        self.digestfile: dict = {}
        self.tag_digestfile: dict = {}
        self.serves: dict = {}

    def __call__(self, argv, stdin, env):
        self.calls.append((list(argv), stdin, dict(env)))
        command = argv[1]
        kind = ("stage" if "@" in argv[-1] else "tag") if command == "copy" else command
        self.world["events"].append(("skopeo", kind))
        if command in self.raises:
            raise self.raises[command]
        if command in self.fail or kind in self.fail:
            return 1, f"skopeo {kind} failed"
        registry_ = self.world["registry"]
        if kind == "stage":
            variant = "desktop" if argv[-2].endswith("desktop.oci.tar") else "slim"
            digest = argv[-1].rsplit("@", 1)[1]
            Path(argv[argv.index("--digestfile") + 1]).write_text(self.digestfile.get(variant, digest))
            registry_.staged.add(digest)
        if kind == "tag":
            tag = argv[-1].rsplit(":", 1)[1]
            variant = "desktop" if tag.endswith("-desktop") else "slim"
            digest = argv[-2].rsplit("@", 1)[1]
            assert digest in registry_.staged, "a tag may only name a manifest this run staged"
            Path(argv[argv.index("--digestfile") + 1]).write_text(self.tag_digestfile.get(variant, digest))
            registry_.tags[tag] = self.serves.get(variant, digest)
        if command == "login":
            Path(argv[argv.index("--authfile") + 1]).write_text("{}")
        return 0, "ok"


class Pulls:
    """GET of the PR: answers in order (the last one repeats)."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls: list = []
        self.events: list = []

    def __call__(self, method, path, body):
        self.calls.append((method, path))
        self.events.append(("github", method, "pull"))
        assert (method, path) == ("GET", PULL)
        answer = self.answers[0] if len(self.answers) == 1 else self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


def pull(state="open", sha=HEAD):
    return 200, {"number": 1234, "state": state, "head": {"sha": sha}}


@pytest.fixture
def world(tmp_path):
    temp = tmp_path / "runner-temp"
    validated = {}
    for variant in TAGS:
        path = temp / "in" / f"preview-image-{variant}" / f"{variant}.oci.tar"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"archive " + variant.encode())
        validated[variant] = {"path": str(path), "manifestDigest": LOCAL[variant], "size": 100}
    (temp / "validated.json").write_text(json.dumps(validated))
    env = {"DOCKERHUB_USERNAME": "dockerhub-user", "DOCKERHUB_TOKEN": PASSWORD, "GH_TOKEN": "gh-token", "PR": "1234",
           "HEAD_SHA": HEAD, "BASE": "0.23.3", "VERSION": "0.23.3+12.g1a2b3c4", "VARIANTS": '["slim","desktop"]',
           "RUNNER_TEMP": str(temp), "GITHUB_RUN_ATTEMPT": "1", "GITHUB_REPOSITORY": "NousResearch/hermes-agent",
           "GITHUB_OUTPUT": str(tmp_path / "out"), "PATH": "/usr/bin:/bin"}
    events: list = []
    state = {"temp": temp, "env": env, "registry": Registry(events), "pulls": Pulls(pull()), "free": 10 * 1024**3,
             "out": tmp_path / "out", "events": events}
    state["skopeo"] = Skopeo(state)
    return state


def run(world, **env):
    world["pulls"].events = world["events"]
    return publish.main({**world["env"], **env}, run=world["skopeo"], transport=world["registry"],
                        fetch=world["pulls"], free_bytes=lambda path: world["free"])


def outcomes(world):
    outputs = read_outputs(world["out"])
    return {variant: outputs.get(f"{variant}-outcome") for variant in TAGS}


def commands(world):
    """Each skopeo call: its subcommand, a copy as ``stage`` (by digest) or ``tag``."""
    return [event[1] for event in world["events"] if event[0] == "skopeo"]


def already_published(world, which, **changes):
    """``which``'s tag already held an image when the run planned: not built, no local archive."""
    world["registry"].tags[TAGS[which]] = remote_image(which, **changes)
    path = world["temp"] / "validated.json"
    data = json.loads(path.read_text())
    data.pop(which, None)
    path.write_text(json.dumps(data))
    world["env"]["VARIANTS"] = json.dumps([name for name in TAGS if name in data])


def built_as(world, variant, manifest: bytes):
    """This run validated a local archive of ``variant`` whose manifest is ``manifest``."""
    path = world["temp"] / "validated.json"
    data = json.loads(path.read_text())
    data[variant]["manifestDigest"] = sha(manifest)
    path.write_text(json.dumps(data))


def nothing_happened(world):
    return world["skopeo"].calls == [] and world["registry"].calls == [] and world["pulls"].calls == []


@pytest.mark.parametrize("env", [{"GITHUB_RUN_ATTEMPT": "2"}, {"GITHUB_RUN_ATTEMPT": ""},
                                 {"GITHUB_REPOSITORY": "someone/hermes-agent"}],
                         ids=["attempt-2", "attempt-empty", "repository"])
def test_a_rerun_or_another_repository_refuses_before_any_call(world, env):
    assert run(world, **env) == 1
    assert nothing_happened(world)
    assert read_outputs(world["out"]) == {}


@pytest.mark.parametrize("env", [{"PR": "0"}, {"HEAD_SHA": HEAD[:39]}, {"BASE": "0.23"}, {"VARIANTS": '["arm64"]'},
                                 {"VARIANTS": '["slim"]'}, {"RUNNER_TEMP": ""}],
                         ids=["pr", "sha", "base", "variants-unknown", "variants-not-validated", "runner-temp"])
def test_invalid_inputs_refuse_before_any_call(world, env):
    assert run(world, **env) == 1
    assert nothing_happened(world)


@pytest.mark.parametrize("change", ["missing", "outside", "digest"])
def test_a_validated_json_that_is_not_the_validate_step_s_refuses(world, change):
    path = world["temp"] / "validated.json"
    data = json.loads(path.read_text())
    if change == "missing":
        path.unlink()
    elif change == "outside":
        data["slim"]["path"] = "/etc/passwd"
        path.write_text(json.dumps(data))
    else:
        data["slim"]["manifestDigest"] = "sha256:abc"
        path.write_text(json.dumps(data))

    assert run(world) == 1
    assert nothing_happened(world)


@pytest.mark.parametrize("missing", ["DOCKERHUB_USERNAME", "DOCKERHUB_TOKEN"])
def test_missing_credentials_make_every_variant_an_error(world, missing, capsys):
    assert run(world, **{missing: ""}) == 0
    assert outcomes(world) == {"slim": "error", "desktop": "error"}
    assert world["skopeo"].calls == []
    assert ("::error title=Registry credentials missing::the container-publish environment has no Docker Hub"
            " credentials") in capsys.readouterr().out


def test_absent_built_variants_are_staged_by_digest_then_tagged_and_published(world, capsys):
    assert run(world) == 0

    temp = world["temp"]
    auth = str(temp / "auth" / "auth.json")
    outputs = read_outputs(world["out"])
    assert outputs == {"slim-outcome": "published", "slim-digest": LOCAL["slim"], "slim-detail": "",
                       "desktop-outcome": "published", "desktop-digest": LOCAL["desktop"], "desktop-detail": ""}
    staged = f"{DESTINATION}@{LOCAL['slim']}"
    argvs = [call[0] for call in world["skopeo"].calls]
    assert argvs[:5] == [
        ["skopeo", "--version"],
        ["skopeo", "login", "--authfile", auth, "--username", "dockerhub-user", "--password-stdin", HOST],
        # The blobs and the manifest, by digest: no tag is visible yet.
        ["skopeo", "copy", "--authfile", auth, "--preserve-digests", "--digestfile", str(temp / "digest-slim"),
         f"oci-archive:{temp / 'in' / 'preview-image-slim' / 'slim.oci.tar'}", staged],
        # The tag: the staged manifest, nothing else uploaded.
        ["skopeo", "copy", "--authfile", auth, "--preserve-digests", "--digestfile", str(temp / "tag-digest-slim"),
         staged, f"{DESTINATION}:{SLIM}"],
        ["skopeo", "logout", "--authfile", auth, HOST],
    ]
    assert argvs[8][-2:] == [f"{DESTINATION}@{LOCAL['desktop']}", f"{DESTINATION}:{SLIM}-desktop"]
    assert [call[1] for call in world["skopeo"].calls if call[0][1] == "login"] == [PASSWORD.encode()] * 2
    stage_env = next(call[2] for call in world["skopeo"].calls if call[0][1] == "copy")
    assert stage_env["TMPDIR"] == str(temp / "skopeo-tmp")
    for argv, _, env in world["skopeo"].calls:
        assert PASSWORD not in " ".join(argv)
        assert PASSWORD not in json.dumps(env) and "DOCKERHUB_TOKEN" not in env and "GH_TOKEN" not in env
    assert PASSWORD not in capsys.readouterr().out
    assert not (temp / "auth" / "auth.json").exists()
    assert world["pulls"].calls == [("GET", PULL)] * 4


def test_the_pr_and_the_tag_are_checked_right_before_the_tag_is_written(world):
    assert run(world) == 0

    events = [event for event in world["events"] if event[2:] != ("token",)]
    login, logout = events.index(("skopeo", "login")), events.index(("skopeo", "logout"))
    # Staged first, then the absence check and the last PR check, then the tag.
    assert events[login:logout + 1] == [("skopeo", "login"), ("skopeo", "stage"), ("registry", "HEAD", "manifests"),
                                        ("github", "GET", "pull"), ("skopeo", "tag"), ("skopeo", "logout")]


@pytest.mark.parametrize(("answer", "expected"), [(pull(sha="f" * 40), "stale-head"), (pull(state="closed"), "closed"),
                                                  ((500, None), "error")],
                         ids=["pushed", "closed", "unreadable"])
def test_a_pr_that_moved_while_staging_gets_no_tag_and_stops_every_later_write(world, answer, expected):
    # Even if the next API read would see the original head again, this run must stop.
    world["pulls"] = Pulls(pull(), answer, pull())

    assert run(world) == 0

    outputs = read_outputs(world["out"])
    assert outcomes(world) == {"slim": expected, "desktop": expected}
    assert world["pulls"].calls == [("GET", PULL)] * 2
    assert "no tag" in outputs["slim-detail"]
    assert commands(world) == ["--version", "login", "stage", "logout"]
    assert world["registry"].tags[SLIM] is None and world["registry"].tags[f"{SLIM}-desktop"] is None
    assert not (world["temp"] / "auth" / "auth.json").exists()


def fail_after(world, command):
    world["skopeo"].fail.add(command)


@pytest.mark.parametrize(("case", "setup", "detail"), [
    ("digestfile-mismatch", lambda w: w["skopeo"].digestfile.update(slim="sha256:" + "0" * 64), "digest"),
    ("tag-digestfile-mismatch", lambda w: w["skopeo"].tag_digestfile.update(slim="sha256:" + "0" * 64),
     "digest"),
    ("registry-serves-other", lambda w: w["skopeo"].serves.update(slim="sha256:" + "9" * 64),
     "tagged, but the registry serves sha256:" + "9" * 64),
    ("stage-fails", lambda w: fail_after(w, "stage"), "by digest"),
    ("tag-fails", lambda w: fail_after(w, "tag"), "tag"),
    ("login-fails", lambda w: fail_after(w, "login"), "login"),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_copy_that_cannot_be_confirmed_is_an_error_and_logs_out(world, case, setup, detail):
    setup(world)
    already_published(world, "desktop")

    assert run(world) == 0

    outputs = read_outputs(world["out"])
    assert outputs.get("slim-outcome") == "error"
    assert detail in outputs.get("slim-detail", "")
    assert commands(world).count("logout") == commands(world).count("login") == 1
    assert not (world["temp"] / "auth" / "auth.json").exists()
    if case in ("login-fails", "stage-fails", "digestfile-mismatch"):
        assert "tag" not in commands(world)
    if case == "login-fails":
        assert "stage" not in commands(world)


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired(["skopeo", "logout"], 3600), OSError("gone")],
                         ids=["timeout", "oserror"])
def test_the_credential_file_is_removed_even_when_logout_raises(world, error):
    world["skopeo"].raises["logout"] = error

    with pytest.raises(type(error)):
        run(world)
    assert "login" in commands(world)
    assert not (world["temp"] / "auth" / "auth.json").exists()
    assert not (world["temp"] / "auth").exists()


@pytest.mark.parametrize("failing", ["--version", "disk"])
def test_no_skopeo_or_no_disk_space_is_an_error_before_login(world, failing):
    if failing == "disk":
        world["free"] = 2 * 100 + 1024**3 - 1
    else:
        world["skopeo"].fail.add("--version")
    already_published(world, "desktop")

    assert run(world) == 0
    assert outcomes(world)["slim"] == "error"
    assert "login" not in commands(world)


def test_exactly_enough_disk_space_is_enough(world):
    world["free"] = 2 * 100 + 1024**3

    assert run(world) == 0
    assert outcomes(world) == {"slim": "published", "desktop": "published"}


def test_a_display_version_with_a_longer_unique_abbreviation_publishes(world):
    # git abbreviates to at least seven digits, more when seven are ambiguous.
    assert run(world, VERSION="0.23.3+12.g1a2b3c4dd") == 0
    assert outcomes(world) == {"slim": "published", "desktop": "published"}


METADATA_MATCH = "metadata match"


def test_an_existing_image_with_this_head_s_platform_and_six_labels_is_a_metadata_match(world):
    # Both tags held an image when the run planned, so nothing was built: there are no local bytes
    # to compare, and "existing" says only that the platform and all six labels are this head's.
    for variant in TAGS:
        already_published(world, variant)

    assert run(world) == 0

    outputs = read_outputs(world["out"])
    assert outcomes(world) == {"slim": "existing", "desktop": "existing"}
    assert outputs["slim-digest"] == sha(remote_image("slim")[0])
    assert outputs["slim-detail"].startswith(METADATA_MATCH)
    assert "not compared" in outputs["slim-detail"]
    assert world["skopeo"].calls == []


CONFLICTS = {
    "revision": {"label:org.opencontainers.image.revision": "1a2b3c4" + "e" * 33},
    "pr": {"label:com.nousresearch.hermes-agent.preview.pr": "1235"},
    "variant-label": {"label:com.nousresearch.hermes-agent.preview.variant": "desktop"},
    "source": {"label:org.opencontainers.image.source": "https://github.com/someone/hermes-agent"},
    "version": {"label:org.opencontainers.image.version": "0.23.3+13.g1a2b3c4"},
    "base": {"label:com.nousresearch.hermes-agent.preview.base": "0.23.2"},
    "os": {"os": "windows"},
    "architecture": {"architecture": "arm64"},
    "arch-variant": {"variant": "v8"},
    "media-type": {"media_type": "application/vnd.docker.distribution.manifest.v2+json"},
}


@pytest.mark.parametrize("case", sorted(CONFLICTS) + ["body-hash"])
def test_an_existing_different_image_is_a_conflict_never_overwritten(world, case):
    already_published(world, "slim", **CONFLICTS.get(case, {}))
    already_published(world, "desktop")
    if case == "body-hash":
        world["registry"].header_digest[TAGS["slim"]] = "sha256:" + "7" * 64

    assert run(world) == 0
    assert outcomes(world) == {"slim": "conflict", "desktop": "existing"}
    assert world["skopeo"].calls == []


@pytest.mark.parametrize("labels", ["this-head", "other-pr"])
def test_a_tag_that_appeared_since_planning_with_another_digest_than_this_build_is_a_conflict(world, labels):
    # This run built and validated the slim image; the tag appeared after planning with other
    # bytes. Matching labels do not make it this run's image.
    image = remote_image("slim", **({} if labels == "this-head" else CONFLICTS["pr"]))
    world["registry"].tags[SLIM] = image

    assert run(world) == 0

    outputs = read_outputs(world["out"])
    assert (outputs["slim-outcome"], outputs["slim-digest"]) == ("conflict", sha(image[0]))
    assert LOCAL["slim"] in outputs["slim-detail"]
    assert slim_copies(world) == []


def test_a_tag_that_appeared_since_planning_with_this_build_s_digest_is_existing(world):
    manifest, _ = remote_image("slim")
    built_as(world, "slim", manifest)
    world["registry"].tags[SLIM] = remote_image("slim")

    assert run(world) == 0

    outputs = read_outputs(world["out"])
    assert (outputs["slim-outcome"], outputs["slim-digest"]) == ("existing", sha(manifest))
    assert "same manifest digest as this run's build" in outputs["slim-detail"]
    assert slim_copies(world) == []


@pytest.mark.parametrize("error", [registry.RegistryError("HTTP 500"), registry.RegistryError("HTTP 401")])
def test_a_registry_error_is_an_error_and_nothing_is_copied(world, error):
    world["registry"].tags[TAGS["slim"]] = error
    already_published(world, "desktop")

    assert run(world) == 0
    assert outcomes(world) == {"slim": "error", "desktop": "existing"}
    assert "copy" not in commands(world)


def test_an_absent_variant_this_run_did_not_build_is_missing(world):
    validated = world["temp"] / "validated.json"
    data = json.loads(validated.read_text())
    del data["desktop"]
    validated.write_text(json.dumps(data))

    assert run(world, VARIANTS='["slim"]') == 0
    assert outcomes(world)["slim"] == "published"
    outputs = read_outputs(world["out"])
    assert outputs.get("desktop-outcome") == "missing"
    assert "comment /preview with the full head SHA again" in outputs.get("desktop-detail", "")


@pytest.mark.parametrize(("answer", "expected"), [(pull(sha="f" * 40), "stale-head"), (pull(state="closed"), "closed"),
                                                  ((500, None), "error"), (github.FetchError("timeout"), "error")])
def test_a_changed_pr_stops_every_write(world, answer, expected):
    world["pulls"] = Pulls(answer)

    assert run(world) == 0
    assert outcomes(world) == {"slim": expected, "desktop": expected}
    assert world["skopeo"].calls == []
    assert world["registry"].calls == []


def test_a_head_pushed_between_variants_stops_the_second(world):
    # Slim's check before staging and before its tag see the head; desktop's first check does not.
    world["pulls"] = Pulls(pull(), pull(), pull(sha="f" * 40))

    assert run(world) == 0
    assert outcomes(world) == {"slim": "published", "desktop": "stale-head"}
    assert (commands(world).count("stage"), commands(world).count("tag")) == (1, 1)


def test_slim_outputs_survive_a_crash_on_desktop(world, capsys):
    world["registry"].tags[TAGS["desktop"]] = RuntimeError("unexpected")

    with pytest.raises(RuntimeError):
        run(world)
    outputs = read_outputs(world["out"])
    assert outputs.get("slim-outcome") == "published"
    assert "desktop-outcome" not in outputs
    assert "::error " in capsys.readouterr().out
    assert not (world["temp"] / "auth" / "auth.json").exists()


# --- a tag that appears after the first check -----------------------------------------------

def slim_copies(world):
    return [argv for argv, _, _ in world["skopeo"].calls if argv[1] == "copy" and argv[-1].endswith(f":{SLIM}")]


@pytest.mark.parametrize(("second", "expected"), [
    (remote_image("slim"), "existing"),
    (remote_image("slim", **CONFLICTS["pr"]), "conflict"),
    (remote_image("slim", created="2026-12-10T00:00:00Z"), "conflict"),
    (registry.RegistryError("HTTP 429"), "error"),
], ids=["w1-this-build", "w2-different", "w4-same-labels-other-bytes", "w3-registry-error"])
def test_a_tag_written_after_the_first_check_is_never_copied_over(world, second, expected):
    # w1: the bytes this run built; w4: this head's labels but other bytes than this run's build.
    built_as(world, "slim", remote_image("slim")[0])
    world["registry"].tags[SLIM] = Queue([None, second])

    assert run(world) == 0

    assert outcomes(world)["slim"] == expected
    assert slim_copies(world) == []
    assert commands(world).count("logout") == commands(world).count("login")
    assert not (world["temp"] / "auth" / "auth.json").exists()
    if expected == "error":
        # The error is the second check's own: slim staged, read the tag once more, logged out.
        assert "HTTP 429" in read_outputs(world["out"])["slim-detail"]
        events = [event for event in world["events"] if event[2:] != ("token",)]
        login, logout = events.index(("skopeo", "login")), events.index(("skopeo", "logout"))
        assert events[login:logout + 1] == [("skopeo", "login"), ("skopeo", "stage"),
                                            ("registry", "HEAD", "manifests"), ("skopeo", "logout")]


# --- a write that is not this run's preview -------------------------------------------------

def copy_ctx(world, **tags):
    inputs = publish._inputs(world["env"])
    inputs = dataclasses.replace(inputs, tags={**inputs.tags, **tags})
    return publish.Context(world["env"], inputs, world["skopeo"], world["registry"], lambda path: world["free"],
                           world["pulls"])


def refused_before_anything(world, out):
    assert out.detail.startswith("refused to write "), out.detail
    assert out.outcome == "error"
    assert world["skopeo"].calls == []
    assert world["registry"].calls == []


def test_g1_another_tag_than_this_run_s_is_refused(world):
    world["skopeo"].fail.add("--version")
    refused_before_anything(world, publish.copy(copy_ctx(world), "slim", "v0.23.4-pr1234-1a2b3c4"))


@pytest.mark.parametrize("tag", ["v0.23.3", "latest", "rc.1-v0.23.3", "canary.20261209T065445Z-v0.23.3"])
def test_g2_a_name_that_is_not_a_preview_tag_is_refused(world, tag):
    world["skopeo"].fail.add("--version")
    refused_before_anything(world, publish.copy(copy_ctx(world, slim=tag), "slim", tag))


@pytest.mark.parametrize(("variant", "tag"), [
    ("slim", "v0.23.3-pr999-1a2b3c4"),
    ("slim", "v0.23.3-pr1234-abcdef1"),
    ("slim", "v0.23.3-pr1234-1a2b3c4-amd64"),
    ("slim", "v0.23.3-pr1234-1a2b3c4-desktop"),
    ("desktop", SLIM),
], ids=["g3-other-pr", "g4-other-commit", "g5-arch", "g6a-desktop-as-slim", "g6b-slim-as-desktop"])
def test_g3_to_g6_another_pr_commit_arch_or_variant_is_refused(world, variant, tag):
    world["skopeo"].fail.add("--version")
    refused_before_anything(world, publish.copy(copy_ctx(world, **{variant: tag}), variant, tag))


@pytest.mark.parametrize("destination", ["docker://docker.io/nousresearch/hermes-sandbox",
                                         "docker://index.docker.io/nousresearch/hermes-agent"])
def test_g7_another_destination_is_refused(world, monkeypatch, destination):
    monkeypatch.setattr(publish, "DESTINATION", destination)
    world["skopeo"].fail.add("--version")
    refused_before_anything(world, publish.copy(copy_ctx(world), "slim", SLIM))


def test_this_run_s_preview_is_copied_to_exactly_the_checked_destination(world):
    out = publish.copy(copy_ctx(world), "slim", SLIM)

    assert out.outcome == "published"
    stage, tag = [argv for argv, _, _ in world["skopeo"].calls if argv[1] == "copy"]
    assert stage[-1] == "docker://docker.io/nousresearch/hermes-agent@" + LOCAL["slim"]
    assert tag[-2:] == [stage[-1], "docker://docker.io/nousresearch/hermes-agent:" + SLIM]


# The by-digest write has no visible tag, but it still writes blobs and a manifest into a
# repository the credential can push: only this run's validated build, only into the preview one.
@pytest.mark.parametrize("destination", [
    f"docker://docker.io/nousresearch/hermes-sandbox@{LOCAL['slim']}",
    f"docker://index.docker.io/nousresearch/hermes-agent@{LOCAL['slim']}",
    f"docker://docker.io/nousresearch/hermes-agent-preview@{LOCAL['slim']}",
    f"docker://docker.io/nousresearch/hermes-agent@{LOCAL['desktop']}",
    "docker://docker.io/nousresearch/hermes-agent@sha256:" + "0" * 64,
    "docker://docker.io/nousresearch/hermes-agent",
    f"docker://docker.io/nousresearch/hermes-agent:{SLIM}@{LOCAL['slim']}",
], ids=["g8a-sandbox", "g8b-index-host", "g8c-other-repo", "g8d-other-variant-build", "g8e-other-digest",
        "g8f-no-reference", "g8g-tag-and-digest"])
def test_g8_a_by_digest_write_other_than_this_run_s_build_in_the_preview_repository_is_refused(world, destination):
    assert publish._write_refusal(publish._inputs(world["env"]), "slim", SLIM, destination) is not None


def test_g8_this_run_s_build_by_digest_and_its_tag_are_the_writes_allowed(world):
    inputs = publish._inputs(world["env"])
    assert publish._write_refusal(inputs, "slim", SLIM, f"{DESTINATION}@{LOCAL['slim']}") is None
    assert publish._write_refusal(inputs, "slim", SLIM, f"{DESTINATION}:{SLIM}") is None


def test_g8_the_staged_write_is_refused_before_any_command_when_the_destination_is_another(world, monkeypatch):
    # The tag check alone would pass: only the by-digest destination names another repository.
    real = publish._write_refusal

    def refuse_digests(inputs, variant, tag, destination):
        if "@" in destination:
            destination = destination.replace("hermes-agent@", "hermes-sandbox@")
        return real(inputs, variant, tag, destination)

    monkeypatch.setattr(publish, "_write_refusal", refuse_digests)
    world["skopeo"].fail.add("--version")
    refused_before_anything(world, publish.copy(copy_ctx(world), "slim", SLIM))
