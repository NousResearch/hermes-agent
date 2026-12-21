"""The backend migration never moves an agent Hermes Cloud runs.

The Cloud Portal talks to the agent's own ``hermes dashboard`` and stamps every agent it runs with
``HERMES_HOSTING=nous_cloud``. The plan every entry point builds (``--apply`` in all its forms, the dry run,
the dashboard's routes, the update's dry run) lists the backend it found as one that is not moved here, with
one sentence and no step to follow by hand. ``--restore`` and ``--status`` do not build that plan.
"""

from __future__ import annotations

import json

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli.gateway_migrate_backends import BackendItem
from hermes_cli.gateway_migrate_backends_plan import BackendPlan, HERMES_CLOUD_REFUSAL, format_plan
from tests.hermes_cli.test_gateway_migrate_backends_apply import FakeHost, _args, _files

SENTENCE = "This agent is run by Hermes Cloud, whose Portal uses its dashboard, so it is not moved to the gateway here."


class ImageHost(FakeHost):
    """Inside the Docker image: the dashboard is an s6 slot, which the plan moves by hand."""

    def backends(self):
        return [BackendItem(supervisor="s6", unit="dashboard", running=True, pid=4747, hermes_home=str(self.home),
                            this_home=True, argv=["hermes", "dashboard", "--host", "0.0.0.0", "--port", "9119"])]


def _run(host, capsys, **kw):
    code = engine.cmd_apply(host, _args(**kw))
    return code, capsys.readouterr().out


def test_the_sentence_is_the_agreed_one():
    assert HERMES_CLOUD_REFUSAL == SENTENCE


@pytest.mark.parametrize("stamp", ["nous_cloud", " NOUS_CLOUD "])
@pytest.mark.parametrize("flags", [{}, {"yes": True}, {"force_interrupt": True}, {"dry_run": True},
                                   {"dry_run": True, "force_interrupt": True}, {"detached_run": True}])
def test_no_form_of_apply_moves_a_hermes_cloud_agent(home, capsys, monkeypatch, stamp, flags):
    monkeypatch.setenv("HERMES_HOSTING", stamp)
    host = FakeHost(home)
    before = _files(home)
    code, out = _run(host, capsys, **flags)
    assert code == engine.EXIT_UNSUPPORTED and host.calls == []
    assert not engine.manifest_path(home).exists()
    assert {k: v for k, v in _files(home).items() if not k.startswith("backend_migration")} == \
        {k: v for k, v in before.items() if not k.startswith("backend_migration")}
    if not flags.get("detached_run"):
        assert SENTENCE in " ".join(out.split())
        assert "Steps" not in out and "config set webapp" not in out and "new backend" not in out, out


def test_the_json_plan_carries_the_sentence_and_no_step(home, capsys, monkeypatch):
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    code, out = _run(FakeHost(home), capsys, dry_run=True, json=True)
    plan = json.loads(out)["plan"]
    assert code == engine.EXIT_UNSUPPORTED
    assert [(u["instructions"], u["steps"]) for u in plan["unsupported"]] == [(SENTENCE, [])]
    assert plan["blockers"] == [] and plan["steps"] == [] and plan["old_backend"] is None
    assert plan["nothing_to_do"] is False


def test_a_refused_background_run_says_why_in_status(home, monkeypatch):
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    assert engine.cmd_apply(FakeHost(home), _args(detached_run=True)) == engine.EXIT_UNSUPPORTED
    status = engine.status_payload(FakeHost(home))
    assert SENTENCE in status["message"] and status["manual_steps"] == []


def test_in_the_image_the_sentence_replaces_the_container_steps(home, capsys, monkeypatch):
    code, plain = _run(ImageHost(home), capsys, dry_run=True)
    assert code == engine.EXIT_UNSUPPORTED and "HERMES_DASHBOARD=1" in plain  # an image nobody stamped: by hand
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    code, out = _run(ImageHost(home), capsys, dry_run=True)
    assert code == engine.EXIT_UNSUPPORTED and SENTENCE in " ".join(out.split())
    assert "HERMES_DASHBOARD" not in out and "s6 slot declared" not in out and "Steps" not in out, out


@pytest.mark.parametrize("stamp", ["self_hosted", "", None, "nous_cloud_staging"])
def test_any_other_install_plans_exactly_as_before(home, capsys, monkeypatch, stamp):
    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    _code, reference = _run(FakeHost(home), capsys, dry_run=True, json=True)
    _code, reference_text = _run(FakeHost(home), capsys, dry_run=True)
    if stamp is not None:
        monkeypatch.setenv("HERMES_HOSTING", stamp)
    code, out = _run(FakeHost(home), capsys, dry_run=True, json=True)
    assert code == engine.EXIT_OK and out == reference and SENTENCE not in out
    assert _run(FakeHost(home), capsys, dry_run=True)[1] == reference_text
    host = FakeHost(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK and "old_stop" in host.calls


def test_a_home_with_no_old_backend_says_nothing_about_hermes_cloud(home, capsys, monkeypatch):
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    monkeypatch.setattr(FakeHost, "backends", lambda self: [])
    code, out = _run(FakeHost(home), capsys, dry_run=True)
    assert code == engine.EXIT_OK and "nothing to migrate" in out and SENTENCE not in out


def test_a_move_made_before_the_stamp_is_still_undone_and_reported(home, capsys, monkeypatch):
    host = FakeHost(home)
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK  # moved while it was an ordinary install
    capsys.readouterr()
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    assert engine.print_status(FakeHost(home), True) == engine.EXIT_OK
    assert json.loads(capsys.readouterr().out)["state"] == "done"
    restoring = FakeHost(home)
    assert engine.cmd_restore(restoring, _args(apply=False, restore=True)) == engine.EXIT_OK
    assert SENTENCE not in capsys.readouterr().out
    assert engine.status_payload(FakeHost(home))["state"] == "restored"


def test_format_plan_omits_steps_heading_when_steps_are_empty_regardless_of_string_identity(home):
    item = BackendItem(supervisor="systemd", unit="hermes-dashboard.service", running=True, pid=1234,
                       hermes_home=str(home), this_home=True)
    reconstructed = "".join(list(HERMES_CLOUD_REFUSAL))
    assert reconstructed == HERMES_CLOUD_REFUSAL and reconstructed is not HERMES_CLOUD_REFUSAL

    reconstructed_plan = BackendPlan(home=str(home), unsupported=[(item, reconstructed, [])])
    reconstructed_out = "\n".join(format_plan(reconstructed_plan, dry_run=True))
    assert SENTENCE in reconstructed_out
    assert "Steps" not in reconstructed_out, reconstructed_out

    withheld_plan = BackendPlan(home=str(home), unsupported=[(item, "Manual migration withheld.", [])])
    withheld_out = "\n".join(format_plan(withheld_plan, dry_run=True))
    assert "Manual migration withheld." in withheld_out
    assert "Steps" not in withheld_out, withheld_out

    manual_plan = BackendPlan(home=str(home), unsupported=[(item, "Move by hand.", ["hermes gateway restart"])])
    manual_out = "\n".join(format_plan(manual_plan, dry_run=True))
    assert "Steps, in this order (one command per line):" in manual_out
    assert "      hermes gateway restart" in manual_out
