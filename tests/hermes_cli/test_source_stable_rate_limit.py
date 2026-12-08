"""The Stable REST quota fallback still requires a published, verified release."""
from email.message import Message
from io import BytesIO
import os
import subprocess
import urllib.error
import urllib.request

import pytest

from hermes_cli import source_check, source_releases

_REPO = source_releases.OFFICIAL_REPOSITORY
_WEB = f"https://github.com/{_REPO}"
_API = "https://api.github.com/repos/"
_TAG = "v1.2.3"
_REF = f"refs/tags/{_TAG}"
_SHA = "a" * 40
_ANNOTATION = "b" * 40


def _http_error(url, code, **headers):
    response_headers = Message()
    for name, value in headers.items():
        response_headers[name] = value
    return urllib.error.HTTPError(url, code, "test response", response_headers, BytesIO())


@pytest.fixture
def network(monkeypatch, tmp_path):
    class Network:
        api_status = 403
        remaining = "0"
        authenticated = False
        fail_at = "releases/latest"
        draft = False
        redirect_status = 302
        location = f"{_WEB}/releases/tag/{_TAG}"
        canonical = f"{_ANNOTATION}\t{_REF}\n{_SHA}\t{_REF}^{{}}\n"
        origin = canonical

        def __init__(self):
            self.calls = []

        def api(self, url):
            assert url.startswith(_API)
            path = url.removeprefix(_API).split("/", 2)[2]
            self.calls.append(path)
            if path == self.fail_at:
                error = _http_error(url, self.api_status, **{"X-RateLimit-Remaining": self.remaining})
                error.hermes_authenticated = self.authenticated
                raise error
            if path == "releases/latest":
                return {"draft": self.draft, "prerelease": False, "tag_name": _TAG}
            if path == f"commits/{_TAG}":
                return {"sha": _SHA}
            raise AssertionError(path)

        def web(self, handler):
            assert handler.redirect_request(None, None, 302, None, {}, self.location) is None
            return self

        def open(self, request, timeout):
            assert request.full_url == f"{_WEB}/releases/latest"
            assert request.get_method() == "HEAD"
            assert not request.has_header("Authorization")
            self.calls.append("web")
            raise _http_error(request.full_url, self.redirect_status, Location=self.location)

        def git(self, argv, *, cwd, timeout, env=None):
            assert argv[-2:] == [_REF, _REF + "^{}"]
            if argv[-3] == "origin":
                assert cwd == tmp_path and env is None
                self.calls.append("origin")
                stdout = self.origin
            else:
                assert argv[1:4] == ["-c", "http.followRedirects=false", "ls-remote"]
                assert argv[-3] == f"{_WEB}.git" and cwd != tmp_path
                assert env["GIT_CONFIG_NOSYSTEM"] == "1"
                assert env["GIT_CONFIG_GLOBAL"] == os.devnull
                assert env["GIT_TERMINAL_PROMPT"] == "0"
                assert "GIT_CONFIG_PARAMETERS" not in env and "GIT_SSL_NO_VERIFY" not in env
                self.calls.append("canonical")
                stdout = self.canonical
            return subprocess.CompletedProcess(argv, 0, stdout, "")

        def resolve(self, *, repo=_REPO, git_cmd=("git",)):
            return source_releases.resolve_source_target("stable", git_cmd, tmp_path, repository=repo)

    response = Network()
    monkeypatch.setattr(source_releases, "_json", response.api)
    monkeypatch.setattr(urllib.request, "build_opener", response.web)
    monkeypatch.setattr(source_check, "remote_git_run", response.git)
    return response


@pytest.mark.parametrize("status,endpoint", [(403, "releases/latest"), (429, f"commits/{_TAG}")])
def test_primary_limit_can_use_the_public_release(network, monkeypatch, status, endpoint):
    network.api_status, network.fail_at = status, endpoint
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'url.invalid.insteadOf=https://github.com/'")
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "true")
    target = network.resolve()
    assert (target.channel, target.version, target.commit) == ("stable", "1.2.3", _SHA)
    assert network.calls[-3:] == ["web", "canonical", "origin"]


def test_rest_and_origin_remain_the_normal_path(network):
    network.fail_at = None
    assert network.resolve().commit == _SHA
    assert network.calls == ["releases/latest", f"commits/{_TAG}", "origin"]


@pytest.mark.parametrize("status,remaining,authenticated", [(403, "1", False), (401, "0", False), (403, "0", True)])
def test_other_errors_do_not_try_the_public_route(network, status, remaining, authenticated):
    network.api_status, network.remaining, network.authenticated = status, remaining, authenticated
    with pytest.raises(ValueError):
        network.resolve()
    assert network.calls == ["releases/latest"]


def test_rest_draft_is_not_permission_to_retry(network):
    network.fail_at, network.draft = None, True
    with pytest.raises(ValueError, match="No published stable release"):
        network.resolve()
    assert network.calls == ["releases/latest"]


@pytest.mark.parametrize("location", [
    "https://example.invalid/releases/tag/v1.2.3",
    "http://github.com/NousResearch/hermes-agent/releases/tag/v1.2.3",
    "https://github.com/AnotherOrg/hermes-agent/releases/tag/v1.2.3",
    f"{_WEB}/releases/tag/v1.2.3-rc.1",
    f"{_WEB}/releases/tag/v1.2.3?arbitrary=yes",
    f"{_WEB}/releases/latest",
    "",
])
def test_refuses_unverified_public_redirects(network, location):
    network.location = location
    with pytest.raises(ValueError, match="rate limit.*Public stable lookup failed"):
        network.resolve()
    assert network.calls == ["releases/latest", "web"]


def test_refuses_non_redirect(network):
    network.redirect_status = 404
    with pytest.raises(ValueError, match="Public stable lookup failed"):
        network.resolve()


def test_origin_must_match_the_peeled_canonical_tag(network):
    network.origin = f"{_ANNOTATION}\t{_REF}\n"
    with pytest.raises(ValueError, match="Origin tag.*does not match"):
        network.resolve()


def test_missing_canonical_tag_cannot_be_replaced_by_origin(network):
    network.canonical = ""
    with pytest.raises(ValueError, match="No official Git commit"):
        network.resolve()
    assert network.calls[-1] == "canonical"


def test_archive_or_fork_cannot_use_the_official_fallback(network):
    with pytest.raises(ValueError, match="rate limit"):
        network.resolve(git_cmd=None)
    assert network.calls == ["releases/latest"]
    with pytest.raises(ValueError):
        network.resolve(repo="AnotherOrg/hermes-agent")
    assert "web" not in network.calls


def test_default_source_guard_still_holds_an_unqualified_target(network, monkeypatch, tmp_path):
    newer = "c" * 40
    monkeypatch.setattr(source_releases, "_head_containing", lambda *_: (newer, False))
    target = source_releases.resolve_source_target("stable", ["git"], tmp_path, repository=_REPO, forward_only=True)
    assert target.ahead and target.commit == newer
