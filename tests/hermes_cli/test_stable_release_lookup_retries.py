"""An explicit update rides out one slow or dropped stable-release lookup (#167855, #175694).

``hermes update`` resolves the stable channel before anything moves: two GitHub API reads and
``git ls-remote`` of the release tag on origin. Each ran exactly once, so one reset connection
(exit 128), one probe past its 60 s limit or one API timeout ended the run as
``channel_unresolved`` with "No update was applied". The origin here is a real local repository
whose upload-pack drops the first connection(s), the way GitHub's git backend does.
"""

import json
import subprocess
import sys
import time
import urllib.error
from types import SimpleNamespace

import pytest

from hermes_cli import update_cmd_check

# The real stable resolver runs; ``source_check._request`` below stands in for api.github.com.
pytestmark = [pytest.mark.real_release_channels,
              pytest.mark.skipif(sys.platform == "win32", reason="the flaky upload-pack is a shell script")]

TAG = "v0.22.3"


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def flaky_origin(tmp_path, monkeypatch):
    """A checkout whose origin carries the release tag but drops the first ``fails`` ls-remotes."""
    origin, checkout = tmp_path / "origin", tmp_path / "checkout"
    origin.mkdir()
    _git(origin, "init", "-q", "-b", "main")
    (origin / "f").write_text("1")
    _git(origin, "add", "f")
    _git(origin, "commit", "-qm", "one")
    _git(origin, "tag", "-a", TAG, "-m", TAG)
    release = _git(origin, "rev-parse", "HEAD")
    _git(tmp_path, "clone", "-q", str(origin), str(checkout))

    counter = tmp_path / "calls"
    counter.write_text("0")
    script = tmp_path / "flaky-upload-pack"
    script.write_text(
        "#!/bin/sh\n"
        f'n=$(cat "{counter}"); echo $((n+1)) > "{counter}"\n'
        f'if [ "$n" -lt "$(cat "{tmp_path / "fails"}")" ]; then\n'
        "  echo \"fatal: unable to access 'https://github.com/NousResearch/hermes-agent.git/':"
        " Recv failure: Connection reset by peer\" >&2; exit 128\nfi\n"
        'exec git-upload-pack "$@"\n')
    script.chmod(0o755)
    _git(checkout, "config", "remote.origin.uploadpack", str(script))

    # GitHub's answers for the release; the API transport itself is what a test may break.
    answers = {
        "https://api.github.com/repos/NousResearch/hermes-agent/releases/latest":
            {"tag_name": TAG, "draft": False, "prerelease": False},
        f"https://api.github.com/repos/NousResearch/hermes-agent/commits/{TAG}": {"sha": release},
    }
    api_failures = []

    def request(url, accept="application/vnd.github+json"):
        if api_failures:
            raise api_failures.pop(0)
        return json.dumps(answers[url])

    monkeypatch.setattr("hermes_cli.source_check._request", request)
    no_wait = SimpleNamespace(sleep=lambda _s: None, time=time.time)  # retry backoff only
    monkeypatch.setattr("pm.network.time", no_wait)
    monkeypatch.setattr("hermes_cli.source_releases.time", no_wait, raising=False)
    monkeypatch.setattr(update_cmd_check, "_uc", lambda: SimpleNamespace(
        _m=lambda: SimpleNamespace(PROJECT_ROOT=checkout), _update_run_channel=lambda _a: "stable"))
    monkeypatch.setattr("hermes_cli.config.require_readable_config_before_write", lambda _p: {})

    def arm(fails=0):
        (tmp_path / "fails").write_text(str(fails))
        counter.write_text("0")

    return SimpleNamespace(checkout=checkout, release=release, home=tmp_path, arm=arm,
                           calls=lambda: int(counter.read_text()), api_failures=api_failures)


def _apply_target(env):
    return update_cmd_check.select_apply_target(
        SimpleNamespace(branch=None, channel=None), "main", {"home": str(env.home)},
        git_cmd=["git"], stop=lambda: None)


def test_update_retries_a_dropped_release_tag_probe(flaky_origin):
    flaky_origin.arm(fails=1)

    target_ref, release_sha, _is_head, _repo = _apply_target(flaky_origin)

    assert (target_ref, release_sha) == (flaky_origin.release, flaky_origin.release)
    assert flaky_origin.calls() == 2


def test_update_retries_a_timed_out_release_tag_probe(flaky_origin, monkeypatch):
    from hermes_cli import source_check

    flaky_origin.arm()
    real, hung = source_check.remote_git_run, []

    def first_probe_hangs(argv, **kwargs):
        if not hung:
            hung.append(argv)
            return None  # remote_git_run's answer for a probe killed at its 60 s limit
        return real(argv, **kwargs)

    monkeypatch.setattr(source_check, "remote_git_run", first_probe_hangs)

    _target_ref, release_sha, _is_head, _repo = _apply_target(flaky_origin)

    assert release_sha == flaky_origin.release
    assert hung and flaky_origin.calls() == 1


def test_update_retries_a_timed_out_github_release_read(flaky_origin):
    flaky_origin.arm()
    flaky_origin.api_failures.append(urllib.error.URLError(TimeoutError("timed out")))

    _target_ref, release_sha, _is_head, _repo = _apply_target(flaky_origin)

    assert release_sha == flaky_origin.release


def test_an_origin_that_keeps_failing_still_stops_the_update(flaky_origin, capsys):
    flaky_origin.arm(fails=99)

    with pytest.raises(SystemExit) as exit_info:
        _apply_target(flaky_origin)

    assert exit_info.value.code == 1
    assert "Could not resolve the stable source channel" in capsys.readouterr().out
    assert flaky_origin.calls() == 3


def test_passive_lookup_stays_single_shot(flaky_origin):
    """Outside an explicit update (banner, --version, Desktop check) one failure is the answer."""
    from hermes_cli.source_releases import resolve_source_target

    flaky_origin.arm(fails=1)

    with pytest.raises(ValueError, match="exit status 128"):
        resolve_source_target("stable", ["git"], flaky_origin.checkout)
    assert flaky_origin.calls() == 1
