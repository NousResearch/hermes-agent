"""`hermes profile update` shows what a new version changes before applying it, and a
source its author withdrew fails without touching the installed copy."""

from __future__ import annotations

import shutil
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.profile_distribution import DistributionManifest, install_distribution, write_manifest


@pytest.fixture()
def profile_env(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / ".hermes").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return tmp_path


def _author_copy(root: Path) -> Path:
    src = root / "starter"
    (src / "skills" / "digest").mkdir(parents=True)
    (src / "SOUL.md").write_text("I summarise.\n")
    (src / "skills" / "digest" / "SKILL.md").write_text("---\nname: digest\ndescription: d\n---\nv1\n")
    from cron.jobs import create_job, use_cron_store
    with use_cron_store(src):
        create_job("Summarise my feeds", "0 9 * * *", name="morning")
    write_manifest(src, DistributionManifest(name="starter", version="1.0.0"))
    return src


def _run_update(capsys, monkeypatch, answer: str, *, yes: bool = False) -> str:
    from hermes_cli.profile_cmd import _profile_update
    monkeypatch.setattr("builtins.input", lambda _prompt: answer)
    with pytest.raises(SystemExit) if answer == "exit" else nullcontext():
        _profile_update(SimpleNamespace(profile_name="starter", yes=yes, force_config=False))
    return capsys.readouterr().out


def test_update_previews_each_change_and_declining_keeps_the_copy(profile_env, capsys, monkeypatch):
    from cron.jobs import create_job, list_jobs, resume_job, update_job, use_cron_store

    src = _author_copy(profile_env)
    plan = install_distribution(str(src))
    with use_cron_store(plan.target_dir):
        morning = list_jobs(include_disabled=True)[0]
        resume_job(morning["id"])  # the recipient turned the shipped schedule on

    # The author publishes 1.1.0: new skill text, a changed task prompt and a new task.
    (src / "skills" / "digest" / "SKILL.md").write_text("---\nname: digest\ndescription: d\n---\nv2\n")
    (src / "skills" / "extra").mkdir()
    (src / "skills" / "extra" / "SKILL.md").write_text("---\nname: extra\ndescription: e\n---\n")
    with use_cron_store(src):
        update_job(morning["id"], {"prompt": "Summarise my feeds and email them"})
        create_job("Weekly wrap-up", "0 17 * * 5", name="weekly")
    write_manifest(src, DistributionManifest(name="starter", version="1.1.0"))

    out = _run_update(capsys, monkeypatch, "n")

    assert "1.0.0 → 1.1.0" in out
    assert "changed  skills/digest" in out
    assert "new      skills/extra" in out
    assert "SOUL.md" not in out.split("Changes")[1]  # unchanged files are not listed
    assert "morning" in out and "enabled" in out  # an enabled task whose text changes is called out
    assert "weekly" in out and "arrives paused" in out
    assert "Update cancelled." in out
    installed = plan.target_dir / "skills" / "digest" / "SKILL.md"
    assert installed.read_text().endswith("v1\n")
    assert not (plan.target_dir / "skills" / "extra").exists()


def test_withdrawn_source_reports_failure_and_keeps_the_installed_copy(profile_env, capsys, monkeypatch):
    src = _author_copy(profile_env)
    plan = install_distribution(str(src))
    shutil.rmtree(src)  # the author withdrew the template

    out = _run_update(capsys, monkeypatch, "exit", yes=True)

    assert "Could not fetch the new version" in out
    assert "installed copy of 'starter' is unchanged" in out
    assert (plan.target_dir / "SOUL.md").read_text() == "I summarise.\n"
