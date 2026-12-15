"""`hermes cron share` / `import-shared`: a shared routine is a reviewed, independent copy.

Contracts: the file never carries what binds the job to its author (delivery targets, origin
chat, paths, credentials); the import is a new PAUSED job delivering locally whose content is
the snapshot, not the author's later edits; a model the recipient has not set up is refused
until they choose one.
"""
import argparse

import pytest

from cron.jobs import create_job, load_jobs, update_job
from hermes_cli import cron as cron_cli
from hermes_cli.subcommands.cron import build_cron_parser

SECRET = "hunter2secretpw"


def _cli(*argv):
    parser = argparse.ArgumentParser()
    build_cron_parser(parser.add_subparsers(dest="command"), cmd_cron=cron_cli.cron_command)
    return cron_cli.cron_command(parser.parse_args(["cron", *argv]))


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "author-work"
    path.mkdir()
    return path


def test_shared_copy_carries_no_author_bindings_and_ignores_later_edits(tmp_path, workdir):
    job = create_job(
        prompt=f"Digest open tickets from https://bot:{SECRET}@tickets.example.com/api",
        schedule="every monday 9am", name="Weekly digest", deliver="telegram:-100123456",
        origin={"platform": "telegram", "chat_id": "-100123456"}, workdir=str(workdir),
        timezone="America/New_York", enabled_toolsets=["web"])
    out = tmp_path / "weekly.routine.yaml"
    assert _cli("share", job["id"], "-o", str(out)) == 0
    text = out.read_text(encoding="utf-8")
    for leaked in (SECRET, "-100123456", str(workdir)):
        assert leaked not in text

    update_job(job["id"], {"prompt": "EDITED AFTER SHARING"})
    assert _cli("import-shared", str(out)) == 0

    jobs = {j["id"]: j for j in load_jobs()}
    (copy,) = [j for jid, j in jobs.items() if jid != job["id"]]
    assert copy["enabled"] is False and copy["state"] == "paused"
    assert copy["deliver"] == "local" and not copy.get("origin") and not copy.get("workdir")
    assert copy["prompt"].startswith("Digest open tickets") and SECRET not in copy["prompt"]
    assert copy["timezone"] == "America/New_York" and copy["enabled_toolsets"] == ["web"]
    assert jobs[job["id"]]["prompt"] == "EDITED AFTER SHARING"
    assert jobs[job["id"]]["deliver"] == "telegram:-100123456"


def test_unavailable_model_is_refused_until_the_recipient_chooses(tmp_path):
    job = create_job(prompt="Summarize the week", schedule="0 9 * * 1",
                     model="some-model", provider="no-such-provider-here")
    out = tmp_path / "r.routine.yaml"
    assert _cli("share", job["id"], "-o", str(out)) == 0

    assert _cli("import-shared", str(out), "--preview") == 2
    assert _cli("import-shared", str(out)) == 2
    assert [j["id"] for j in load_jobs()] == [job["id"]]

    assert _cli("import-shared", str(out), "--default-model") == 0
    (copy,) = [j for j in load_jobs() if j["id"] != job["id"]]
    assert copy.get("model") is None and copy.get("provider") is None
    assert copy["enabled"] is False
