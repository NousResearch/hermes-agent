"""Zero-mock Hypothesis properties for gateway compaction (R4) that replace legacy mock-based test files.

Every example drives shipped code: a real ``GatewayRunner`` / ``SessionStore`` / ``SessionAuthority`` /
``AuthorityConnection`` over private real SQLite stores, real ``config.yaml`` in a per-example ``HERMES_HOME``,
and a loopback ``FakeLLMServer`` for every model call (turns, summaries, the goal judge). No ``unittest.mock``,
``patch`` or ``monkeypatch.setattr`` of production code. Each module's docstring lists its properties and every
remaining stand-in with the reason for it.

* ``test_local_receipt_and_resume_properties``: a local receipt's catch-up of an older writer's compression chain,
  and ``session.resume`` / read paths by a compression, reset or legacy segment.
* ``test_canonical_compress_mutation_properties``: canonical ``session.mutate(compress)`` on messaging and local
  sessions (receipts, conflicts, busy guards, preview, no-op reports, failures, rotation, data use).
* ``test_canonical_compress_hygiene_properties``: the detached hygiene / ``/compress`` agents (seeded prompt at the
  commit boundary, cache TTL after the context engine starts, cold request estimate).
* ``test_route_fifo_reset_properties``: native FIFO identity across a compression, overflow-reset history, route
  heal of a compressed worker.
* ``test_compress_automation_carry_properties``: compressed turn receipts, and goal / loop / heartbeat rows across
  manual compresses.
* ``test_telegram_overflow_delivery_properties``: Telegram tool-progress bubble and final-reply overflow delivery.
"""
