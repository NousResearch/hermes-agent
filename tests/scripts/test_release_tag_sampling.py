"""Release sampling: v1.0.0 on, only releases older than the candidate, local tags or not."""
import os
import subprocess

import pytest

from scripts.releases.pick_tags import pick_tags


def _git(cwd, *args, env=None):
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True)


def _seed_origin(root):
    # Origin carrying release tags created in CalVer, then 0.x, then 1.x order.
    # The CalVer name compares above v1.0.0 as a version, so the assertions
    # below pin the floor by chronology. Each 1.x release is cut as a claim tag
    # (rc.N-vX, lightweight) and published later under its release name
    # (annotated, so both tag object kinds get date-sorted).
    origin = root / "origin.git"
    _git(root, "init", "--bare", "-b", "main", str(origin))
    seed = root / "seed"
    _git(root, "init", "-b", "main", str(seed))
    _git(seed, "config", "user.name", "fixture")
    _git(seed, "config", "user.email", "fixture@example.invalid")
    for index, tag in enumerate(["v2026.7.20", "v0.27.0", "v1.0.0", "v1.0.1", "v1.0.2"]):
        day = f"2026-08-{index + 1:02d}"
        env = {**os.environ, "GIT_AUTHOR_DATE": f"{day}T00:00:00Z", "GIT_COMMITTER_DATE": f"{day}T00:00:00Z"}
        _git(seed, "commit", "--allow-empty", "-m", tag, env=env)
        if not tag.startswith("v1."):
            _git(seed, "tag", tag, env=env)
            continue
        _git(seed, "tag", f"rc.1-{tag}", env=env)
        published = {**env, "GIT_COMMITTER_DATE": f"{day}T12:00:00Z"}
        _git(seed, "tag", "-a", "-m", "published", tag, env=published)
    _git(seed, "push", str(origin), "main", "refs/tags/*:refs/tags/*")


def test_sampling_reads_origin_not_local_tags(tmp_path):
    _seed_origin(tmp_path)
    # --no-local forces the transport, so the tagless clone truly lacks the
    # tag objects, not just their refs.
    _git(tmp_path, "clone", "--no-local", str(tmp_path / "origin.git"), str(tmp_path / "with-tags"))
    _git(tmp_path, "clone", "--no-local", "--no-tags", str(tmp_path / "origin.git"), str(tmp_path / "tagless"))
    expected = ["v1.0.0", "v1.0.1"]
    assert pick_tags(tmp_path / "with-tags", 3, "v1.0.2") == expected
    assert pick_tags(tmp_path / "tagless", 3, "v1.0.2") == expected
    assert pick_tags(tmp_path / "tagless", 1, "v1.0.2") == ["v1.0.1"]
    assert pick_tags(tmp_path / "tagless", 2) == ["v1.0.0", "v1.0.2"]


def test_a_claim_samples_only_releases_cut_before_it(tmp_path):
    # Stable releases pass the claim tag, not the release name: its published
    # alias (same commit) and any later release are never an "older" baseline.
    _seed_origin(tmp_path)
    _git(tmp_path, "clone", "--no-local", "--no-tags", str(tmp_path / "origin.git"), str(tmp_path / "tagless"))
    assert pick_tags(tmp_path / "tagless", 3, "rc.1-v1.0.2") == ["v1.0.0", "v1.0.1"]
    assert pick_tags(tmp_path / "tagless", 3, "rc.1-v1.0.1") == ["v1.0.0"]
    with pytest.raises(ValueError, match="No release older than v0.27.0"):
        pick_tags(tmp_path / "tagless", 3, "v0.27.0")
