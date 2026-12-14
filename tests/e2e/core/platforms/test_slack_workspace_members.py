"""Real Slack gateway and SDK, local Web API/Socket Mode stand-in, no ID roster."""

import sys

import pytest

from tests.e2e.core.platforms import _contract as contract
from tests.e2e.core.platforms._drv_slack import SlackDriver
from tests.e2e.core.platforms._suite import rig_fixtures
from tests.fakes.platforms._standin import wait_until

pytestmark = [
    pytest.mark.spawns_gateway_lookalike,
    pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group gateway harness"),
]


class MembersDriver(SlackDriver):
    def gateway_config(self):
        return {**super().gateway_config(), "slack": {"workspace_members_only": True}}

    def gateway_env(self):
        return {**super().gateway_env(), "SLACK_ALLOWED_USERS": "", "SLACK_ALLOW_ALL_USERS": "true"}


rig, _ = rig_fixtures(MembersDriver)


def test_member_becomes_guest_without_restarting_or_syncing_a_list(rig):
    slack, user = rig.drv.standin, rig.drv.user_id
    member = dict(slack._user(user), is_restricted=False, is_ultra_restricted=False)
    slack.users[user] = member
    contract.barrier(rig, "member")
    rig.gw.wait_idle()
    previous = len(slack.calls_of("users.info"))
    slack.users[user] = dict(member, is_restricted=True)
    rig.director.script("guest", contract.answer("denied", "unexpected"))
    rig.drv.dm("hello [in:guest]")
    wait_until(lambda: any(c.response.get("user", {}).get("is_restricted") and c.params.get("user") == user
                           for c in slack.calls_of("users.info")[previous:]),
               "recheck the same sender", on_timeout=rig.ctx)
    slack.users[user] = member
    contract.barrier(rig, "reinstated")
    assert contract.turns(rig, "guest") == 0
    assert not rig.gw.user_rows("[in:guest]")
