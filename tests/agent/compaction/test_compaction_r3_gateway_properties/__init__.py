"""Zero-mock Hypothesis properties for gateway compaction (R3) that replace legacy mock-based test files.

Every example drives shipped gateway code: a real ``GatewayRunner`` over a real ``SessionStore`` and its
profile ``state.db`` under the isolated ``HERMES_HOME``, real compression lock rows and in-place
attestations, real ``config.yaml`` files, real ``AIAgent`` objects routed to a loopback ``FakeLLMServer``
and real platform adapters whose transport is the only stand-in. No ``unittest.mock`` or ``patch``. Each
module's docstring lists its properties and every remaining stand-in with the reason for it.

* ``test_hold_credit``: per-attempt wait credit of the fresh-turn hold (handoffs, stalls, failed reads,
  late settings, rotating successors, TTL lapse, refresh, wall-clock steps, a stalled first check).
* ``test_lock_probe_and_attestation``: the lock probe under stalled pools, stops and shutdown fences; in-place
  attestation while summarizing; concurrent attempts on shared and distinct sessions.
* ``test_manual_compress``: ``/compress`` commit, aux-failure reporting, temp-agent identity, secret scope,
  off-loop teardown, background triggers, published children, commit after ``/resume``, Codex dispatch.
* ``test_codex_and_failure_sync``: Codex app-server hygiene/manual compaction and the session split a failed
  turn still syncs.
* ``test_admission_and_fifo``: API/automation admission across compaction route changes and the busy FIFO.
* ``test_status_and_discord_overflow``: the ``compression.progress_notices`` status gate and Discord
  oversized-edit split-and-deliver.
"""
