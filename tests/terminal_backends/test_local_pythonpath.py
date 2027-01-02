"""Regression tests for Hermes-owned child PYTHONPATH filtering."""

import os
from pathlib import Path

import pytest

from terminal_backends import local
from terminal_backends import local_pythonpath


def _isolated_strip(monkeypatch, installs: Path) -> None:
    """Judge ownership by the store alone: no interpreter site-packages, no repo
    root aliases, no selected runtime venv."""
    monkeypatch.setattr(local, "_hermes_site_packages", [])
    monkeypatch.setattr(local, "_hermes_repo_root_aliases", ())
    monkeypatch.setattr(local_pythonpath, "_validated_runtime_venv", lambda env: None)
    monkeypatch.setattr(local_pythonpath, "_dependency_installs_root", lambda: installs)


def test_strips_site_packages_of_a_superseded_generation(monkeypatch, tmp_path):
    installs = tmp_path / "installs"
    old_generation = installs / "id" / "environments" / "old" / "venv" / "lib" / "python3.14" / "site-packages"
    user_path = tmp_path / "user"
    lookalike = tmp_path / "installs-other" / "site-packages"
    old_generation.parent.mkdir(parents=True)
    user_path.mkdir()
    lookalike.mkdir(parents=True)
    _isolated_strip(monkeypatch, installs)

    env = {"PYTHONPATH": os.pathsep.join(map(str, (old_generation, user_path, lookalike)))}
    local_pythonpath._strip_hermes_owned_pythonpath(env)

    # The store-resident generation goes even though it is no longer the selection;
    # a user path and a same-named directory outside the store stay byte-for-byte.
    assert env["PYTHONPATH"] == os.pathsep.join(map(str, (user_path, lookalike)))


def test_store_resident_generations_join_the_owned_list(tmp_path):
    installs = tmp_path / "installs"
    generation = installs / "id" / "environments" / "gen" / "venv" / "lib" / "python3.14" / "site-packages"
    generation.mkdir(parents=True)
    found = local_pythonpath._store_resident_site_packages(
        os.pathsep.join(("", str(generation), str(tmp_path / "user"))), installs)
    assert found == (generation,)


@pytest.mark.skipif(os.name == "nt", reason="Symlinks require elevated privileges on Windows")
def test_store_residence_does_not_follow_an_escaping_alias(tmp_path):
    installs = tmp_path / "installs"
    installs.mkdir()
    user = tmp_path / "installs-other" / "site-packages"
    user.mkdir(parents=True)
    alias = installs / "site-packages"
    alias.symlink_to(user, target_is_directory=True)
    assert local_pythonpath._store_resident_site_packages(str(user), installs) == ()
    assert local_pythonpath._store_resident_site_packages(str(alias), installs) == ()
