"""Planning and coordination layered on the Kanban swarm graph builder.

Modules (import them directly; this facade carries no behaviour):

- ``ownership``: worker ownership contracts (owned/read paths, definition of
  done, serial order) and the pre-launch overlap check.
- ``posts``: addressed, sequenced posts on the swarm root, per-card delivery
  cursors and the token-free wait that only a post can end early.
- ``replay``: read-only replay of who addressed whom, up to a chosen post,
  kept apart from the cards' dependency blockers.
- ``outcome``: draft a swarm from one outcome and acceptance test, preview the
  resolved topology (installed profiles, fan-out, tools, missing roles,
  conflicts) and the plan file a user edits before confirming.
"""

__all__: list[str] = []
