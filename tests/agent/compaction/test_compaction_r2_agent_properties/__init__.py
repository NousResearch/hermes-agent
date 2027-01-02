"""Zero-mock Hypothesis properties replacing the R2 legacy agent compaction mock suites.

Each module replaces whole legacy files; its leading comment block names the stand-ins it uses (all at a
process, network, logging or plugin boundary) and the properties it checks. Every module builds real production
objects: ``AIAgent`` routed to a loopback ``FakeLLMServer``, ``ContextCompressor``, real SQLite stores opened per
example inside their own temporary directory and real plugins. Nothing is patched; slow examples run with
shrinking off.

* ``test_overflow_and_timeout_terminal_properties``: provider overflow, 413 and compaction timeouts as turn
  terminals, overhead-aware overflow estimates, partial-stream overflow stubs, and Stop during compaction.
* ``test_prepared_pass_properties``: the prepared-compaction pass, its splice, its wait and the manual
  ``/compress`` path, and the stopped-turn finalizer.
* ``test_prepared_defer_properties``: deferring foreground compaction behind a running prepared pass and the
  full-wire fit guard.
* ``test_idle_anchor_and_overflow_warning_properties``: dated summary prompts, idle-compaction guards, the blocked
  overflow warning and a lost save acknowledgement before turn-start compaction.
"""
