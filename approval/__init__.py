"""The approval gate: dangerous-command and write approval, and the prompts that ask a person.

- ``gate``: the command gate flow and per-session approval state.
- ``context``: who is asking, from where, under which ``approvals.*`` policy.
- ``floors``: pre-gate floors, decisions that never reach a prompt.
- ``smart``: the auxiliary-LLM risk verdict.
- ``gate_cards``: payload helpers for the cards the gate draws.
- ``prompt``: the CLI prompt and the plugin approval transport.
- ``gateway_wait``: the blocking gateway approval wait.
- ``human_wait``: per-session accounting of time spent waiting on a person.
- ``notify_lease``: the dispatch-owned approval transport for background children.
- ``provenance``: why a flagged command ran without a prompt.
- ``allowlist_file``: the ``command_allowlist`` config value: parse it, roll back an unverified write.
- ``expired_rules``: save an expired prompt's proposal as a rule for next time.
- ``yolo``: the session ``/yolo`` toggle, restore and carry contract.
- ``preapproved``: per-chat preapproved-only mode: refuse every prompt at once and list what was skipped.
- ``clarify_gateway``: the gateway-side clarify queue; ``clarify_batch`` is a batch clarify's terminal result.
- ``slash_confirm``: the gateway-side slash-command confirmation prompt.
- ``human_input_hooks``: plugin observers for every wait on a person.
- ``write_approval``: the write-approval gate and pending store for memory and skill writes.
- ``threat_patterns``: content threat verdicts for memory, skill and context writes.
- ``detection``: dangerous-command detection (see its docstring).
- ``batch_run``: marks a ``batch_runner.py`` prompt, so the gate follows ``approvals.batch_mode``.
- ``unattended``: the contexts nobody watches (``-q``, cron, batch, ...) and the text of their refusals.
- ``tool_policy``: the per-tool ``approvals.tools`` allow / ask / deny policy.
"""
from hermes_agent.compat.loaded_modules import rebind_loaded_modules

rebind_loaded_modules(__name__)
