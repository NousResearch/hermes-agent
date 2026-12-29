"""Bot Mode and Bot Desktop: the teammate roster, agent-to-agent delivery and the bot's screen.

- ``roster_probe``: the Bot Mode roster, aliases and the Bot Chat system prompt section.
- ``dm_delivery``: ``message_agent``'s delivery lane and its by-path runner (``--run-delivery``,
  ``--fan-out``, ``--wait-reply``); the tool itself is ``tools/message_agent_tool.py``.
- ``dm_chain``: the chain gate every ``message_agent`` target passes before any transport.
- ``dm_coordination``: a fan-out to several teammates and cancelling one's own request.
- ``dm_outcome``: one plain sentence per ``message_agent`` request outcome.
- ``live_delivery``: the canonical Bot Chat transport and its durable delivery receipts.
- ``delivery_status``: a read-only view of one bot's unsettled teammate deliveries.
- ``relay``: the cross-connection relay mailbox between Desktop-connected gateways.
- ``failure_reasons``: typed failure-reason codes for bot turns and relay replies.
- ``desktop``: the Bot Desktop, a per-profile headless Xfce screen over RFB.
"""
from hermes_agent.compat.loaded_modules import rebind_loaded_modules

rebind_loaded_modules(__name__)
