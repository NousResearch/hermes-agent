"""A push leg publishes only the tested archive of the trusted build, under a preview name.

The docker CLI is a recorder and GitHub a canned API (``publish_fakes``); no Docker, no network.
"""
import json
import os
import sys
from pathlib import Path

import pytest

from scripts.ci.docker_preview import publish
from tests.ci.docker_preview.publish_fakes import (
    DIGEST,
    IMAGE_ID,
    PR,
    REPOSITORY,
    Canned,
    DockerRecorder,
    cli,
    docker_log,
    docker_on_path,
    make_archive,
    make_repo,
    pull,
    serve,
)


@pytest.fixture
def repo(tmp_path):
    return make_repo(tmp_path / "repo")


def trusted(repo):
    return publish.Trusted(pr=PR, head_sha=repo["head"], tag=repo["tag"], base="0.23.3", version=repo["version"])


def logged_github(pr, log):
    canned = Canned({("GET", f"/repos/{REPOSITORY}/pulls/{PR}"): (200, pr)})

    def fetch(method, path, body):
        log.append(("github", method, path))
        return canned(method, path, body)
    return fetch


def verify(repo, tmp_path, *, archive=None, docker=None, pr=None, log=None):
    log = [] if log is None else log
    directory = archive if archive is not None else make_archive(tmp_path / "preview", tag=repo["tag"],
                                                                  head=repo["head"])
    docker = docker if docker is not None else DockerRecorder(head=repo["head"], version=repo["version"], log=log)
    github = logged_github(pr if pr is not None else pull(repo["head"]), log)
    return publish.verify_archive(directory, trusted(repo), "slim", "amd64", docker=docker, github=github,
                                  repository=REPOSITORY)


def test_a_tested_archive_of_the_trusted_build_is_loaded_and_checked(repo, tmp_path):
    log = []

    image = verify(repo, tmp_path, log=log)

    assert image == IMAGE_ID
    assert [entry[1] if entry[0] == "docker" else entry[0] for entry in log] == [
        "load", "image", "create", "cp", "rm", "github"]
    assert log[0][1:] == ("load", "--input", str(tmp_path / "preview" / "image-amd64.tar"))
    assert log[1][1:] == ("image", "inspect", IMAGE_ID)
    # The archive may be another architecture than the runner: create it for its own platform.
    assert log[2][1:] == ("create", "--platform", "linux/amd64", IMAGE_ID)


ARCHIVE_TAMPERING = [
    pytest.param(lambda repo: {"sha256": "0" * 64}, "sha256", id="archive bytes differ from the tested ones"),
    pytest.param(lambda repo: {"identity": identity(repo, tag=f"v0.23.3-pr99-{repo['sha7']}")}, "identity",
                 id="identity names another tag"),
    pytest.param(lambda repo: {"identity": identity(repo, commit="f" * 40)}, "identity",
                 id="identity names another commit"),
    pytest.param(lambda repo: {"identity": identity(repo, arch="arm64")}, "identity", id="identity names another arch"),
    pytest.param(lambda repo: {"identity": identity(repo, variant="desktop")}, "identity",
                 id="identity names another variant"),
    pytest.param(lambda repo: {"identity": identity(repo, imageId="nousresearch/hermes-agent:stable")}, "image Id",
                 id="identity image Id is a name, not an Id"),
    pytest.param(lambda repo: {"manifest": [manifest_entry(), manifest_entry()]}, "manifest.json",
                 id="archive holds two images"),
    pytest.param(lambda repo: {"manifest": [manifest_entry(["nousresearch/hermes-agent:stable"])]}, "manifest.json",
                 id="archive image tagged stable"),
    pytest.param(lambda repo: {"manifest": [manifest_entry(["nousresearch/hermes-agent:test", "x:y"])]},
                 "manifest.json", id="archive image with a second tag"),
    pytest.param(lambda repo: {"manifest": False}, "manifest.json", id="archive without manifest.json"),
]


def identity(repo, **changes):
    return {"tag": repo["tag"], "commit": repo["head"], "arch": "amd64", "variant": "slim", "imageId": IMAGE_ID,
            **changes}


def manifest_entry(repo_tags=("nousresearch/hermes-agent:test",)):
    return {"Config": "blobs/sha256/" + "ab" * 32, "RepoTags": list(repo_tags), "Layers": []}


@pytest.mark.parametrize("tampering,reason", ARCHIVE_TAMPERING)
def test_a_tampered_archive_is_refused_before_docker_loads_it(repo, tmp_path, tampering, reason):
    archive = make_archive(tmp_path / "preview", tag=repo["tag"], head=repo["head"], **tampering(repo))
    docker = DockerRecorder(head=repo["head"], version=repo["version"])

    with pytest.raises(publish.PublishRefused, match=reason):
        verify(repo, tmp_path, archive=archive, docker=docker)
    assert docker.calls == []


def test_an_identity_naming_another_image_of_the_daemon_is_refused_before_load(repo, tmp_path):
    # The daemon already holds another image whose Id, platform and stamp would all pass.
    other = "sha256:" + "ee" * 32
    archive = make_archive(tmp_path / "preview", tag=repo["tag"], head=repo["head"],
                           identity=identity(repo, imageId=other))
    docker = DockerRecorder(head=repo["head"], version=repo["version"], image_id=other)

    with pytest.raises(publish.PublishRefused, match="Config"):
        verify(repo, tmp_path, archive=archive, docker=docker)
    assert docker.calls == []


LOADED_TAMPERING = [
    pytest.param({"image_id": "sha256:" + "ee" * 32}, "image", id="loaded image Id differs"),
    pytest.param({"arch": "arm64"}, "image", id="loaded image is another architecture"),
    pytest.param({"os_name": "windows"}, "image", id="loaded image is another OS"),
]


@pytest.mark.parametrize("loaded,reason", LOADED_TAMPERING)
def test_archive_identity_and_stamp_must_match_the_loaded_image(repo, tmp_path, loaded, reason):
    docker = DockerRecorder(head=repo["head"], version=repo["version"], **loaded)

    with pytest.raises(publish.PublishRefused, match=reason):
        verify(repo, tmp_path, docker=docker)
    assert docker.commands() == ["load", "image"]


STAMP_TAMPERING = [
    pytest.param(lambda repo: {"commit": "f" * 40}, id="stamp commit differs"),
    pytest.param(lambda repo: {"baseVersion": "0.23.2"}, id="stamp base differs"),
    pytest.param(lambda repo: {"displayVersion": "9.9.9"}, id="stamp carries a release version"),
]


@pytest.mark.parametrize("change", STAMP_TAMPERING)
def test_archive_identity_and_stamp_must_match(repo, tmp_path, change):
    stamp = {"commit": repo["head"], "baseVersion": "0.23.3", "displayVersion": repo["version"], **change(repo)}
    docker = DockerRecorder(head=repo["head"], version=repo["version"], stamp=stamp)

    with pytest.raises(publish.PublishRefused, match="install stamp"):
        verify(repo, tmp_path, docker=docker)
    # The stamp is read from a created (never started) container, which is removed again.
    assert docker.commands() == ["load", "image", "create", "cp", "rm"]


class StampCopiedAs(DockerRecorder):
    """``docker cp`` that leaves the stamp's copy on the host as ``make(destination)`` makes it:
    a link to a host path is what docker writes for a link in the image it does not resolve."""

    def __init__(self, make, **kwargs):
        super().__init__(**kwargs)
        self.make = make

    def __call__(self, args):
        if args[0] == "cp":
            self.calls.append(list(args))
            self.make(Path(args[-1]))
            return ""
        return super().__call__(args)


# Real paths of every file this process opens while a test watches (an audit hook cannot be
# removed again, so it is added once and records only while ``_WATCHED`` names a path).
_WATCHED: set[str] = set()
_OPENED: list[str] = []


def _record_opens(event, args):
    if event == "open" and _WATCHED and isinstance(args[0], (str, Path)):
        if os.path.realpath(args[0]) in _WATCHED:
            _OPENED.append(os.path.realpath(args[0]))


sys.addaudithook(_record_opens)


@pytest.fixture
def watch_opens():
    def watch(path):
        _WATCHED.add(os.path.realpath(path))
        return _OPENED
    yield watch
    _WATCHED.clear()
    _OPENED.clear()


def test_a_stamp_copied_out_as_a_link_is_refused_before_any_host_read(repo, tmp_path, watch_opens):
    archive = make_archive(tmp_path / "preview", tag=repo["tag"], head=repo["head"])
    # A file of the build's own artifact on the runner, holding the stamp the checks want.
    planted = archive / "planted-stamp.json"
    planted.write_text(json.dumps({"commit": repo["head"], "baseVersion": "0.23.3",
                                   "displayVersion": repo["version"]}), encoding="utf-8")
    docker = StampCopiedAs(lambda copy: copy.symlink_to(planted), head=repo["head"], version=repo["version"])
    opened = watch_opens(planted)

    with pytest.raises(publish.PublishRefused, match="regular file"):
        verify(repo, tmp_path, archive=archive, docker=docker)
    assert opened == []
    assert docker.commands() == ["load", "image", "create", "cp", "rm"]


def test_a_stamp_copied_out_as_a_directory_is_refused(repo, tmp_path):
    docker = StampCopiedAs(lambda copy: copy.mkdir(), head=repo["head"], version=repo["version"])

    with pytest.raises(publish.PublishRefused, match="regular file"):
        verify(repo, tmp_path, docker=docker)
    assert docker.commands() == ["load", "image", "create", "cp", "rm"]


class ImageWithLinkedStamp(DockerRecorder):
    """An image whose stamp is a link to another file of the image, copied out as docker does
    it: with ``-L`` docker resolves the link inside the container and copies its target as a
    file; without it the link itself lands on the host, naming a host path."""

    TARGET = "/opt/hermes/stamps/current.json"

    def __call__(self, args):
        if args[0] == "cp":
            self.calls.append(list(args))
            copy = Path(args[-1])
            if "-L" in args[1:-2]:
                copy.write_text(json.dumps(self.stamp), encoding="utf-8")
            else:
                copy.symlink_to(self.TARGET)
            return ""
        return super().__call__(args)


def test_a_stamp_the_image_links_to_inside_itself_is_read_from_the_image(repo, tmp_path):
    docker = ImageWithLinkedStamp(head=repo["head"], version=repo["version"])

    try:
        image = verify(repo, tmp_path, docker=docker)
    except publish.PublishRefused as refused:
        image = refused
    assert image == IMAGE_ID


@pytest.mark.parametrize("change,reason", [
    pytest.param(lambda head: {"labels": []}, "preview-image", id="label removed after decide"),
    pytest.param(lambda head: {"state": "closed"}, "closed", id="PR closed after decide"),
    pytest.param(lambda head: {"head": {"sha": "f" * 40, "repo": {"full_name": REPOSITORY}}}, "f" * 40,
                 id="head moved after decide"),
])
def test_the_pr_is_read_again_after_the_archive_checks(repo, tmp_path, change, reason):
    log = []

    with pytest.raises(publish.PublishRefused, match=reason):
        verify(repo, tmp_path, pr=pull(repo["head"], **change(repo["head"])), log=log)
    assert log[-1] == ("github", "GET", f"/repos/{REPOSITORY}/pulls/{PR}")


def push_cli(repo, tmp_path, *, tag=None, variant="slim", arch="amd64", image=IMAGE_ID, pr=None, digest=DIGEST):
    stub = docker_on_path(tmp_path, digest=digest)
    api = Canned({("GET", f"/repos/{REPOSITORY}/pulls/{PR}"): (200, pr if pr is not None else pull(repo["head"]))})
    with serve(api) as url:
        ran = cli("push", "--tag", tag if tag is not None else repo["tag"], "--variant", variant, "--arch", arch,
                  "--image", image, "--pr", str(PR), "--head-sha", repo["head"],
                  "--digest-file", str(tmp_path / "digest" / f"{arch}.digest"),
                  env={**stub["env"], "GITHUB_API_URL": url})
    return ran, docker_log(stub), api


@pytest.mark.parametrize("tag", [
    "v0.23.3", "stable", "latest", "rc.1-v0.23.3-amd64", "v2026.5.16",
    pytest.param("v0.23.3-pr1234-1a2b3c4-amd64", id="a single-arch preview as the tag"),
    pytest.param("v0.23.3-pr1234-1a2b3c4-desktop", id="the desktop preview as the tag"),
    pytest.param("v0.23.3-pr1234-1a2b3c4\n", id="trailing newline"),
])
def test_push_refuses_any_name_that_is_not_a_preview(repo, tmp_path, tag):
    ran, calls, api = push_cli(repo, tmp_path, tag=tag)

    assert ran.returncode != 0
    assert "not a preview tag" in ran.stdout + ran.stderr
    assert calls == []
    assert api.calls == []


def test_push_refuses_an_image_that_is_not_an_id(repo, tmp_path):
    ran, calls, _ = push_cli(repo, tmp_path, image="nousresearch/hermes-agent:test")

    assert ran.returncode != 0
    assert "image Id" in ran.stdout + ran.stderr
    assert calls == []


OTHER_BUILDS = [
    pytest.param(lambda repo: f"v0.23.3-pr9-{repo['sha7']}", id="another PR's tag"),
    pytest.param(lambda repo: f"v0.23.3-pr{PR}-{'1a2b3c4' if repo['sha7'] != '1a2b3c4' else '4c3b2a1'}",
                 id="another commit's tag"),
]


@pytest.mark.parametrize("tag", OTHER_BUILDS)
def test_push_refuses_a_tag_of_another_pr_or_commit_before_docker_and_the_api(repo, tag):
    log = []
    docker = DockerRecorder(head=repo["head"], version=repo["version"], log=log)

    with pytest.raises(publish.PublishRefused, match="not PR"):
        publish.push(tag(repo), "slim", "amd64", IMAGE_ID, pr=PR, head_sha=repo["head"], docker=docker,
                     github=logged_github(pull(repo["head"]), log), repository=REPOSITORY)
    assert log == []


@pytest.mark.parametrize("change,reason", [
    pytest.param(lambda head: {"labels": [{"name": "bug"}]}, "preview-image", id="label removed after decide"),
    pytest.param(lambda head: {"state": "closed"}, "closed", id="PR closed after decide"),
    pytest.param(lambda head: {"head": {"sha": "f" * 40, "repo": {"full_name": REPOSITORY}}}, "f" * 40,
                 id="head moved after decide"),
])
def test_label_removed_after_decide_stops_the_push(repo, tmp_path, change, reason):
    ran, calls, api = push_cli(repo, tmp_path, pr=pull(repo["head"], **change(repo["head"])))

    assert ran.returncode != 0
    assert reason in ran.stdout + ran.stderr
    assert calls == []
    assert [path for _, path, _ in api.calls] == [f"/repos/{REPOSITORY}/pulls/{PR}"]


@pytest.mark.parametrize("variant,arch,suffix", [
    ("slim", "amd64", "-amd64"), ("desktop", "arm64", "-arm64-desktop"),
])
def test_push_tags_the_verified_image_by_id_and_records_its_digest(repo, tmp_path, variant, arch, suffix):
    ran, calls, _ = push_cli(repo, tmp_path, variant=variant, arch=arch)

    name = f"nousresearch/hermes-agent:{repo['tag']}{suffix}"
    assert ran.returncode == 0, ran.stderr
    assert calls == [f"tag {IMAGE_ID} {name}", f"push {name}",
                     f"buildx imagetools inspect {name} --format {{{{json .Manifest.Digest}}}}"]
    assert (tmp_path / "digest" / f"{arch}.digest").read_text(encoding="utf-8") == DIGEST


def test_a_pushed_digest_that_is_not_a_digest_fails(repo, tmp_path):
    ran, _, _ = push_cli(repo, tmp_path, digest="not-a-digest")

    assert ran.returncode != 0
    assert "digest" in ran.stdout + ran.stderr
    assert not (tmp_path / "digest" / "amd64.digest").exists()


AMD64_DIGEST = "sha256:" + "a1" * 32
ARM64_DIGEST = "sha256:" + "b2" * 32


def write_digests(root, tag, *, amd64=AMD64_DIGEST, arm64=ARM64_DIGEST):
    """What download-artifact (pattern, no merge) leaves: one folder per digest artifact."""
    for variant in ("slim", "desktop"):
        for arch, digest in (("amd64", amd64), ("arm64", arm64)):
            folder = root / f"docker-preview-digest-{variant}-{arch}-{tag}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{arch}.digest").write_text(digest, encoding="utf-8")
    return root


def run_manifest(repo, tmp_path, *, tag=None, digests=None, pr=None, readback=(AMD64_DIGEST, ARM64_DIGEST), log=None):
    log = [] if log is None else log
    tag = tag if tag is not None else repo["tag"]
    docker = DockerRecorder(head=repo["head"], version=repo["version"], manifest_digests=list(readback), log=log)
    root = digests if digests is not None else write_digests(tmp_path / "digests", tag)
    refs = publish.manifest(tag, root, pr=PR, head_sha=repo["head"], docker=docker,
                            github=logged_github(pr if pr is not None else pull(repo["head"]), log),
                            repository=REPOSITORY)
    return refs, log


def test_manifest_lists_are_written_from_the_pushed_digests_and_verified(repo, tmp_path):
    refs, log = run_manifest(repo, tmp_path)

    slim, desktop = (f"nousresearch/hermes-agent:{repo['tag']}{suffix}" for suffix in ("", "-desktop"))
    assert refs == [slim, desktop]
    assert log == [
        ("github", "GET", f"/repos/{REPOSITORY}/pulls/{PR}"),
        ("docker", "buildx", "imagetools", "create", "-t", slim, f"nousresearch/hermes-agent@{AMD64_DIGEST}",
         f"nousresearch/hermes-agent@{ARM64_DIGEST}"),
        ("docker", "buildx", "imagetools", "inspect", slim, "--raw"),
        ("docker", "buildx", "imagetools", "create", "-t", desktop, f"nousresearch/hermes-agent@{AMD64_DIGEST}",
         f"nousresearch/hermes-agent@{ARM64_DIGEST}"),
        ("docker", "buildx", "imagetools", "inspect", desktop, "--raw"),
    ]


@pytest.mark.parametrize("tag", ["stable", "v0.23.3", "v0.23.3-pr1234-1a2b3c4-amd64",
                                 "v0.23.3-pr1234-1a2b3c4-desktop"])
def test_manifest_refuses_a_name_that_is_not_a_preview_before_anything(repo, tmp_path, tag):
    log = []

    with pytest.raises(ValueError, match="not a preview tag"):
        run_manifest(repo, tmp_path, tag=tag, log=log)
    assert log == []


def test_manifest_refuses_a_digest_file_that_is_not_a_digest(repo, tmp_path):
    log = []
    digests = write_digests(tmp_path / "digests", repo["tag"], arm64="sha256:../../stable")

    with pytest.raises(publish.PublishRefused, match="digest"):
        run_manifest(repo, tmp_path, digests=digests, log=log)
    assert log == []


@pytest.mark.parametrize("tag", OTHER_BUILDS)
def test_manifest_refuses_a_tag_of_another_pr_or_commit_before_docker_and_the_api(repo, tmp_path, tag):
    log = []

    with pytest.raises(publish.PublishRefused, match="not PR"):
        run_manifest(repo, tmp_path, tag=tag(repo), log=log)
    assert log == []


@pytest.mark.parametrize("change,reason", [
    pytest.param(lambda head: {"labels": []}, "preview-image", id="label removed"),
    pytest.param(lambda head: {"state": "closed"}, "closed", id="PR closed"),
    pytest.param(lambda head: {"head": {"sha": "f" * 40, "repo": {"full_name": REPOSITORY}}}, "f" * 40,
                 id="head moved"),
])
def test_manifest_reads_the_pr_again_before_writing_tags(repo, tmp_path, change, reason):
    log = []

    with pytest.raises(publish.PublishRefused, match=reason):
        run_manifest(repo, tmp_path, pr=pull(repo["head"], **change(repo["head"])), log=log)
    assert [entry[0] for entry in log] == ["github"]


@pytest.mark.parametrize("readback", [
    pytest.param((AMD64_DIGEST, "sha256:" + "ee" * 32), id="another digest"),
    pytest.param((AMD64_DIGEST, ARM64_DIGEST, "sha256:" + "ee" * 32), id="a third digest"),
    pytest.param((AMD64_DIGEST,), id="one digest"),
    pytest.param((AMD64_DIGEST, ARM64_DIGEST, ARM64_DIGEST), id="a digest listed twice"),
])
def test_a_manifest_list_that_is_not_exactly_the_two_digests_fails(repo, tmp_path, readback):
    with pytest.raises(publish.PublishRefused, match="manifest list"):
        run_manifest(repo, tmp_path, readback=readback)


def test_manifest_cli_writes_both_lists(repo, tmp_path):
    stub = docker_on_path(tmp_path)
    digests = write_digests(tmp_path / "digests", repo["tag"])
    raw = json.dumps({"manifests": [{"digest": AMD64_DIGEST}, {"digest": ARM64_DIGEST}]})
    api = Canned({("GET", f"/repos/{REPOSITORY}/pulls/{PR}"): (200, pull(repo["head"]))})
    with serve(api) as url:
        ran = cli("manifest", "--tag", repo["tag"], "--pr", str(PR), "--head-sha", repo["head"],
                  "--digests", str(digests), env={**stub["env"], "GITHUB_API_URL": url, "DOCKER_RAW": raw})

    assert ran.returncode == 0, ran.stderr
    assert [line.split()[2] for line in docker_log(stub)] == ["create", "inspect", "create", "inspect"]


def test_verify_archive_cli_outputs_the_verified_image_id(repo, tmp_path):
    stub = docker_on_path(tmp_path)
    archive = make_archive(tmp_path / "preview", tag=repo["tag"], head=repo["head"], arch="arm64", variant="desktop")
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps({"commit": repo["head"], "baseVersion": "0.23.3", "displayVersion": repo["version"]}))
    output = tmp_path / "github-output"
    output.touch()
    api = Canned({("GET", f"/repos/{REPOSITORY}/pulls/{PR}"): (200, pull(repo["head"]))})
    with serve(api) as url:
        ran = cli("verify-archive", "--dir", str(archive), "--pr", str(PR), "--head-sha", repo["head"],
                  "--tag", repo["tag"], "--base", "0.23.3", "--version", repo["version"], "--variant", "desktop",
                  "--arch", "arm64", "--github-output", str(output),
                  env={**stub["env"], "GITHUB_API_URL": url, "DOCKER_STAMP": str(stamp),
                       "DOCKER_INSPECT": json.dumps([{"Id": IMAGE_ID, "Architecture": "arm64", "Os": "linux"}])})

    assert ran.returncode == 0, ran.stderr
    assert output.read_text(encoding="utf-8") == f"image={IMAGE_ID}\n"
    assert [line.split()[0] for line in docker_log(stub)] == ["load", "image", "create", "cp", "rm"]
    assert [path for _, path, _ in api.calls] == [f"/repos/{REPOSITORY}/pulls/{PR}"]
