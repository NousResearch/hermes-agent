"""Zero-mock Hypothesis properties replacing the D6C legacy mock suites (compaction, persistence, trajectories).

Each module in this package replaces whole legacy files; its leading comment block names the stand-ins it uses
(all at a process, network or plugin boundary) and the properties it checks. Every module builds real production
objects: ``AIAgent`` routed to a loopback ``FakeLLMServer``, ``ContextCompressor``, ``TrajectoryCompressor``, real
SQLite stores opened per example inside their own temporary directory, real lock holders (live and exited
processes) and real metrics stores. Nothing is patched; slow examples run with shrinking off.

* ``test_native_compaction_properties``: native (server-side) compaction gates, thresholds, request shaping,
  replay and the eval preflight probe.
* ``test_compression_chain_and_locks_properties``: compression chain projection and the compression lock table.
* ``test_trajectory_and_transcript_properties``: trajectory compression, the continuation marker, voice
  transcripts and pre-compress memory context.
* ``test_compression_telemetry_and_recovery_properties``: attempt telemetry, the repeated-compression warning and
  read-side recovery of rotated sessions.
* ``test_compression_stall_and_isolation_properties``: the stalled-summary fallback and worker isolation.
* ``test_turn_input_saved_properties``: the turn's input is durably saved before turn-start compaction.
"""
