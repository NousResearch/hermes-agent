"""Delegated child agents: routing, building and running them, and tracking each one afterwards.

- ``spawn``: ``delegate_task``; routes one call's tasks, builds each child ``AIAgent`` and runs a single child.
- ``batch``: runs a call's children joined in the call or as detached background units.
- ``waves``: a call's rolling window of running children, its spend ceiling and fail-fast groups.
- ``child_run``: one pre-built child's run: heartbeat, workspace, timeout, result entry and cleanup.
- ``config``: the ``delegation.*`` settings and a child's credential and provider resolution.
- ``routes``: per-task routes from the active delegation provider.
- ``tuning``: a child's speed tier.
- ``toolsets``: which tools a child may use.
- ``prefix_gate``: holds sibling children until the prompt cache they share is warm.
- ``worktree``: a git worktree per child.
- ``registry``: live children, and the list, steer and stop actions on them.
- ``progress``: progress relay to the parent, failure text and the child's system prompt.
- ``results``: summary budget, tool-trace summaries, stop hooks and cost rollup.
- ``redaction``: redacted copies of child output.
- ``output_schema``: per-task structured output: the contract text, validation and the one retry.
- ``live_log``: a tail-able transcript per child.
- ``sessions``: a child's stored session, found by its ``subagent_id``.
- ``background``: background units, their ledger and the delivery of their results.
- ``worker_ledger``: a worker process's delegation ledger, kept on its owner.
- ``recovery_hints``: what an abandoned unit's recovery notice says about where its child got to.
- ``resumable``: the durable records a stopped child is continued from.
- ``continuation``: ``action='continue'``; a finished child runs again on its own conversation.
- ``auto_resume``: continues stopped children without a person.
"""
