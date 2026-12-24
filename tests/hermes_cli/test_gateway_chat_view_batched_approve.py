"""`hermes chat` against a gateway answers a batched schedule card with the jobs it keeps: `/approve <id>
once` keeps every listed job, `/approve <id> once 1,3` keeps those. The gateway refuses an allow of a
job list that names none, so a bare `{choice}` could never approve the card."""
import asyncio

import pytest

JOBS = [{"index": 1, "name": "Check-in", "summary": "a"}, {"index": 2, "name": "Pack", "summary": "b"},
        {"index": 3, "name": "Taxi", "summary": "c"}]


class Peer:
    def __init__(self):
        self.events, self.calls = asyncio.Queue(), []

    async def rpc(self, method, **params):
        self.calls.append((method, params))
        return {}


def view_with_card():
    from hermes_cli.gateway_chat_view import GatewayChatView
    view = GatewayChatView(Peer(), {"stored_session_id": "s"})
    view.prompts["p1"] = {"prompt_id": "p1", "kind": "approval", "execution_generation": 2, "jobs": JOBS,
                          "choices": ["once", "deny"]}
    return view


@pytest.mark.asyncio
@pytest.mark.parametrize(("typed", "include"), [("/approve p1 once", [1, 2, 3]), ("/approve p1 once 1,3", [1, 3])])
async def test_approve_names_the_jobs_it_keeps(typed, include):
    view = view_with_card()
    await view.command(typed)
    method, params = view.client.calls[-1]
    assert method == "approval.respond" and params["choice"] == "once" and params["include"] == include, params


@pytest.mark.asyncio
async def test_deny_and_a_stray_job_number_send_no_include():
    from hermes_cli.gateway_client import GatewayClientError
    view = view_with_card()
    await view.command("/approve p1 deny")
    assert "include" not in view.client.calls[-1][1]
    with pytest.raises(GatewayClientError):
        await view.command("/approve p1 once 4")


@pytest.mark.parametrize(("kind", "printed"), [("schedule", False), ("schedule_edit", False), (None, True)])
def test_a_schedule_card_never_prints_the_gates_synthetic_command(capsys, kind, printed):
    from hermes_cli.gateway_chat_view import GatewayChatView
    view = GatewayChatView(Peer(), {"stored_session_id": "s"})
    view.show_prompt({"prompt_id": "p1", "kind": "approval", "command": '<cronjob_manage> (schedule "Pack")',
                      "description": 'Schedule "Pack" (once): pack', "choices": ["once", "deny"],
                      **({"approval_kind": kind} if kind else {})})
    err = capsys.readouterr().err
    assert ('<cronjob_manage>' in err) is printed and 'Schedule "Pack"' in err
