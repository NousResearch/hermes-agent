"""``/billing`` in a chat: bare and ``topup`` answer exactly what ``/topup`` answers; an unknown word gets the usage."""

import asyncio
from unittest.mock import patch

from agent.account_usage_nous import CreditsView
from tests.agent.test_credits_view import _make_gateway_stub


class _Event:
    def __init__(self, args: str):
        self._args = args

    def get_command_args(self) -> str:
        return self._args


_VIEW = CreditsView(logged_in=True, balance_lines=("Balance: $12.34",), identity_line="alice@example.test",
                    topup_url="https://portal.example.test/billing?topup=open")


def _reply(handler: str, args: str = "") -> str:
    stub = _make_gateway_stub()
    with patch("agent.account_usage_nous.build_credits_view", return_value=_VIEW):
        return asyncio.run(getattr(stub, handler)(_Event(args)))


def test_billing_and_billing_topup_answer_what_topup_answers():
    topup = _reply("_handle_topup_command")
    assert "$12.34" in topup
    assert _reply("_handle_billing_command") == topup
    assert _reply("_handle_billing_command", "topup") == topup


def test_billing_unknown_subcommand_names_the_subcommands():
    reply = _reply("_handle_billing_command", "nonsense")
    assert "/billing" in reply and "topup" in reply and "upgrade" in reply
