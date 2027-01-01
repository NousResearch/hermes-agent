"""Zero-mock Hypothesis properties replacing the R1 legacy agent compaction mock suites.

Each module in this package replaces whole legacy files; its leading comment block names the stand-ins it uses
(all at a process, network or plugin boundary) and the properties it checks. Every module builds real production
objects: ``AIAgent`` routed to a loopback ``FakeLLMServer``, ``ContextCompressor``, real SQLite stores opened per
example inside their own temporary directory, real compression-lock holders and real store failures (SQLite
triggers, held write locks). Nothing is patched; slow examples run with shrinking off.

* ``test_overflow_413_and_timeouts_properties``: provider overflow (413 / context-length 400 / long-context 429)
  recovery, compaction lifecycle status, the hard ceiling and the owned compression timeout.
* ``test_concurrent_fork_and_fences_properties``: the per-session compression lock and heartbeat, in-place commit,
  cancellation and commit fences, cooldown restore and the resumed subagent's fence owner.
* ``test_feasibility_anchor_rearm_properties``: the summariser feasibility probe and its latch, the latest-reply
  anchor at the compaction boundary and the post-fallback compression budget re-arm.
* ``test_events_offload_replay_lockdefer_properties``: compaction offload of original tool results, summary-carrier
  replay and sidecars, and lock-contended overflow deferral.
"""
