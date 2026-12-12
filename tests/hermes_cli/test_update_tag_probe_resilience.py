"""The update tag probe must survive an intermittent exact-refspec hang.

Observed in the field: ``git ls-remote --tags origin refs/tags/vX
refs/tags/vX^{}`` (exact-refspec queries) hung for minutes against
github.com on a flaky network while broader tag listings kept answering,
and a single 60-second probe timeout aborted the whole ``hermes update``
("No published stable release could be verified") even though the same
release was verifiable through the full listing. The exact-refspec probe
is retried once and, while it keeps hanging, falls back to the full tag
listing with the two refs picked out locally; only when every probe
hangs does the update fail closed.

Related but distinct from #146578, where the timeout comes from a lazy
promisor fetch behind ``merge-base`` rather than from the tag probe.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from hermes_cli import source_check, source_releases
from hermes_cli import update_cmd_check as ucc

TAG = "v1.0.1"
COMMIT = "1432f26bd6df5474ce36fb3c77acf4555de283c7"
REF = f"refs/tags/{TAG}"
PEELED = REF + "^{}"
FORK = "Fixture/hermes-agent"


def _ok(argv, stdout: str) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(argv, 0, stdout, "")


def _probe_output(peeled: str = COMMIT) -> str:
    # Annotated tag: the tag-object line first, the peeled commit line second.
    return f"{'a' * 40}\t{REF}\n{peeled}\t{PEELED}\n"


def _fake_json(tag: str = TAG, sha: str = COMMIT):
    def run(url: str):
        if url.endswith("/releases/latest") or url.endswith(f"/releases/tags/{tag}"):
            return {"tag_name": tag, "draft": False, "prerelease": False}
        if url.endswith(f"/commits/{tag}"):
            return {"sha": sha}
        raise AssertionError(f"unexpected GitHub API call: {url}")
    return run


def _resolve(responses: list, repository: str = FORK, tmp_path: Path | None = None):
    """Run ``_resolve_release`` against a scripted ``remote_git_run``.

    A non-official repository keeps the R2 pointer out of the path:
    the release comes from the published-release fallback, so only the
    GitHub JSON and the git probe need to be scripted.
    """
    calls: list[list[str]] = []

    def run(argv, *, cwd, timeout):
        calls.append(list(argv))
        return responses.pop(0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(source_check, "remote_git_run", run)
        mp.setattr(source_releases, "_json", _fake_json())
        result = source_releases._resolve_release(
            "stable", git_cmd=["git"], cwd=str(tmp_path or Path(".")), repository=repository)
    return result, calls


def test_hung_exact_probe_falls_back_to_the_full_tag_listing(tmp_path):
    listing = (f"{'a' * 40}\trefs/tags/v1.0.0\n"
               f"{'b' * 40}\t{REF}\n{COMMIT}\t{PEELED}\n"
               f"{'c' * 40}\trefs/tags/v1.0.2\n")
    (tag, sha), calls = _resolve([
        None,  # exact probe hangs
        None,  # the retry hangs
        _ok(["git", "ls-remote", "--tags", "origin"], listing),
    ], tmp_path=tmp_path)
    assert (tag, sha) == (TAG, COMMIT)
    assert len(calls) == 3
    # The fallback asks for the whole listing and matches the two refs locally.
    assert calls[2] == ["git", "ls-remote", "--tags", "origin"]
    assert calls[0] == ["git", "ls-remote", "--tags", "origin", REF, PEELED]


def test_a_single_hung_probe_recovers_on_retry(tmp_path):
    (tag, sha), calls = _resolve([
        None,
        _ok(["git"], _probe_output()),
    ], tmp_path=tmp_path)
    assert (tag, sha) == (TAG, COMMIT)
    assert len(calls) == 2  # no full-listing fallback needed


def test_all_probes_hanging_fail_closed(tmp_path):
    with pytest.raises(subprocess.TimeoutExpired):
        _resolve([None, None, None], tmp_path=tmp_path)


def test_a_listing_without_the_tag_still_refuses_the_update(tmp_path):
    listing = f"{'a' * 40}\trefs/tags/v9.9.9\n"
    with pytest.raises(ValueError, match="does not match the published release commit"):
        _resolve([None, None, _ok(["git"], listing)], tmp_path=tmp_path)


def test_a_prefix_lookalike_in_the_listing_cannot_substitute(tmp_path):
    # refs/tags/v1.0.10 must not stand in for refs/tags/v1.0.1.
    listing = (f"{'a' * 40}\trefs/tags/v1.0.10\n"
               f"{'b' * 40}\trefs/tags/v1.0.10^{{}}\n")
    with pytest.raises(ValueError, match="does not match the published release commit"):
        _resolve([None, None, _ok(["git"], listing)], tmp_path=tmp_path)


def test_the_happy_path_makes_exactly_one_probe(tmp_path):
    (tag, sha), calls = _resolve([_ok(["git"], _probe_output())], tmp_path=tmp_path)
    assert (tag, sha) == (TAG, COMMIT)
    assert len(calls) == 1


def test_a_mismatched_origin_tag_still_refuses(tmp_path):
    with pytest.raises(ValueError, match="does not match the published release commit"):
        _resolve([_ok(["git"], _probe_output(peeled="b" * 40))], tmp_path=tmp_path)


# ── fetch_release_tag: the same hang class, best-effort ─────────────────────


def _tag_fetch_git(fetch_results: list):
    calls: list[list[str]] = []

    def run(git_cmd, root, args, **kwargs):
        calls.append(list(args))
        if "rev-parse" in args:
            return subprocess.CompletedProcess(args, 1, "", "")  # tag not local yet
        result = fetch_results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    return run, calls


def test_tag_fetch_retries_once_after_a_hung_fetch(tmp_path, capsys):
    run, calls = _tag_fetch_git([
        subprocess.TimeoutExpired(["fetch"], 600),
        subprocess.CompletedProcess(["fetch"], 0, "", ""),
    ])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ucc, "_git", run)
        ucc.fetch_release_tag(["git"], tmp_path, {"release_tag": TAG})
    fetches = [c for c in calls if "fetch" in c]
    assert len(fetches) == 2
    assert "Could not fetch" not in capsys.readouterr().out


def test_tag_fetch_stays_non_fatal_when_both_attempts_hang(tmp_path, capsys):
    run, calls = _tag_fetch_git([
        subprocess.TimeoutExpired(["fetch"], 600),
        subprocess.TimeoutExpired(["fetch"], 600),
    ])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ucc, "_git", run)
        ucc.fetch_release_tag(["git"], tmp_path, {"release_tag": TAG})  # never raises
    assert len([c for c in calls if "fetch" in c]) == 2
    assert f"Could not fetch the {TAG} tag" in capsys.readouterr().out


def test_a_tag_already_local_is_never_refetched(tmp_path, capsys):
    def run(git_cmd, root, args, **kwargs):
        return subprocess.CompletedProcess(args, 0, "", "")  # rev-parse --verify succeeds

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ucc, "_git", run)
        ucc.fetch_release_tag(["git"], tmp_path, {"release_tag": TAG})
    assert "Could not fetch" not in capsys.readouterr().out