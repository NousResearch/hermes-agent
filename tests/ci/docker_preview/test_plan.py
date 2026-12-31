"""The plan step: base, version and tags from git metadata only, then which variants to build.

Each case builds an "upstream" repository under tmp_path. The injected runner records the
exact git command lines and performs the same fetch from that local repository, so nothing
reaches GitHub; the registry answers from a canned transport.
"""
from __future__ import annotations

import json
import subprocess

import pytest

from scripts.ci.docker_preview import plan, registry
from tests.ci.docker_preview.fakes import CannedRegistry, read_outputs

HOST = "https://registry-1.docker.io"
TOKEN_URL = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:nousresearch/hermes-agent:pull"
TOKEN = registry.Response(200, {}, json.dumps({"access_token": "anon"}).encode())
UPSTREAM = "https://github.com/NousResearch/hermes-agent"


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True, encoding="utf-8").strip()


@pytest.fixture
def upstream(tmp_path):
    """main: v0.23.2, v0.23.3, v0.24.0; the PR branched off v0.23.3 with two commits and carries
    its own v9.9.9 tag on its first commit (a PR-only tag never moves the base)."""
    repo = tmp_path / "upstream"
    repo.mkdir()
    git(repo, "init", "--initial-branch=main", "--quiet")
    for key, value in (("user.name", "Test"), ("user.email", "test@example.test"), ("commit.gpgsign", "false"),
                       ("tag.gpgsign", "false"), ("uploadpack.allowFilter", "true"),
                       ("uploadpack.allowAnySHA1InWant", "true")):
        git(repo, "config", key, value)
    for version in ("0.23.2", "0.23.3"):
        git(repo, "commit", "--allow-empty", "--quiet", "-m", version)
        git(repo, "tag", f"v{version}")
    git(repo, "checkout", "--quiet", "-b", "pr")
    git(repo, "commit", "--allow-empty", "--quiet", "-m", "pr one")
    git(repo, "tag", "v9.9.9")
    git(repo, "commit", "--allow-empty", "--quiet", "-m", "pr two")
    head = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "--quiet", "main")
    git(repo, "commit", "--allow-empty", "--quiet", "-m", "0.24.0")
    git(repo, "tag", "v0.24.0")
    return {"path": repo, "head": head, "sha7": head[:7], "date": int(git(repo, "log", "-1", "--format=%ct", head))}


class Runner:
    """Records argv; runs ``git init`` as given and the upstream fetch against the local repository."""

    def __init__(self, upstream_path):
        self.upstream = str(upstream_path)
        self.argvs: list[list[str]] = []

    def __call__(self, argv):
        self.argvs.append(list(argv))
        if "fetch" in argv:
            # Same command, but from the local "upstream" (file transport allowed only here).
            argv = [self.upstream if arg == UPSTREAM else
                    "protocol.file.allow=always" if arg == "protocol.file.allow=never" else arg for arg in argv]
        subprocess.run(argv, check=True, capture_output=True)


def registry_for(slim, desktop, answers):
    """Manifest HEAD answers per variant: a digest (present), None (absent) or an exception."""
    routes = {("GET", TOKEN_URL): TOKEN}
    for tag, answer in ((slim, answers[0]), (desktop, answers[1])):
        url = f"{HOST}/v2/nousresearch/hermes-agent/manifests/{tag}"
        if isinstance(answer, BaseException):
            routes[("HEAD", url)] = answer
        elif answer is None:
            routes[("HEAD", url)] = registry.Response(404, {}, b"")
        else:
            routes[("HEAD", url)] = registry.Response(200, {"docker-content-digest": answer}, b"")
    return CannedRegistry(routes)


DIGEST = "sha256:" + "b" * 64


def run(tmp_path, upstream, answers=(None, None), **env):
    slim = f"v0.23.3-pr1234-{upstream['sha7']}"
    transport = registry_for(slim, f"{slim}-desktop", answers)
    runner = Runner(upstream["path"])
    temp = tmp_path / "runner-temp"
    temp.mkdir(exist_ok=True)
    values = {"PR": "1234", "HEAD_SHA": upstream["head"], "RUNNER_TEMP": str(temp), "GITHUB_OUTPUT": str(tmp_path / "out")}
    values.update(env)
    code = plan.main(values, run=runner, transport=transport)
    return code, read_outputs(tmp_path / "out"), runner, transport


def test_outputs_for_a_pr_with_nothing_published(tmp_path, upstream):
    code, outputs, _, transport = run(tmp_path, upstream)

    sha7 = upstream["sha7"]
    assert code == 0
    assert outputs == {
        "base": "0.23.3",
        "version": f"9.9.9+1.g{sha7}",
        "distance": "1",
        "commit-date": str(upstream["date"]),
        "slim-tag": f"v0.23.3-pr1234-{sha7}",
        "desktop-tag": f"v0.23.3-pr1234-{sha7}-desktop",
        "variants": '["slim","desktop"]',
    }
    assert [call[0] for call in transport.calls] == ["GET", "HEAD", "GET", "HEAD"]


@pytest.mark.parametrize(("answers", "variants"), [
    ((DIGEST, None), '["desktop"]'),
    ((None, DIGEST), '["slim"]'),
    ((DIGEST, DIGEST), "[]"),
    ((registry.RegistryError("HTTP 500"), DIGEST), '["slim"]'),
    ((DIGEST, registry.RegistryError("timeout")), '["desktop"]'),
], ids=["slim-present", "desktop-present", "both-present", "slim-error-builds", "desktop-error-builds"])
def test_only_missing_or_unknown_variants_are_built(tmp_path, upstream, answers, variants):
    code, outputs, _, _ = run(tmp_path, upstream, answers)

    assert code == 0
    assert outputs.get("variants") == variants


def test_the_metadata_fetch_is_treeless_unauthenticated_and_hookless(tmp_path, upstream):
    _, _, runner, _ = run(tmp_path, upstream)

    meta = str(tmp_path / "runner-temp" / "meta.git")
    assert runner.argvs == [
        ["git", "init", "--quiet", "--bare", meta],
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "protocol.file.allow=never", "-C", meta, "fetch", "--quiet",
         "--filter=tree:0", "--no-tags", UPSTREAM, "+refs/heads/main:refs/heads/main", "+refs/tags/v*:refs/tags/v*",
         upstream["head"]],
    ]
    assert not (tmp_path / "runner-temp" / "meta.git" / "config").read_text().count("extraheader")


def test_no_reachable_release_refuses(tmp_path, upstream, capsys):
    for tag in ("v0.23.2", "v0.23.3", "v0.24.0", "v9.9.9"):
        git(upstream["path"], "tag", "-d", tag)

    code, outputs, _, transport = run(tmp_path, upstream)

    assert code == 1
    assert outputs == {}
    assert transport.calls == []
    assert "no release tag reachable from PR #1234's merge-base with main" in capsys.readouterr().out


@pytest.mark.parametrize("env", [{"PR": "0"}, {"PR": "01"}, {"PR": "12345678"}, {"PR": ""},
                                 {"HEAD_SHA": "1a2b3c4"}, {"HEAD_SHA": "G" * 40}, {"HEAD_SHA": ""},
                                 {"RUNNER_TEMP": ""}],
                         ids=["pr-0", "pr-leading-zero", "pr-too-big", "pr-empty", "sha-short", "sha-not-hex",
                              "sha-empty", "no-runner-temp"])
def test_invalid_inputs_refuse_before_anything_runs(tmp_path, upstream, env):
    code, outputs, runner, transport = run(tmp_path, upstream, **env)

    assert code == 1
    assert outputs == {}
    assert runner.argvs == []
    assert transport.calls == []
