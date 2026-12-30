"""Zero-mock Hypothesis properties for compaction (D6D) that replace legacy mock-based test files.

Every example drives shipped code: a real ``AIAgent`` routed to a loopback ``FakeLLMServer``, a real
``ContextCompressor`` (or a real ``ContextEngine`` / ``ContextCompressor`` subclass bound with
``agent.context_compressor = engine`` that overrides only the engine boundary ``compress`` or the summary-model
call ``_call_summary_llm``), private real SQLite stores opened per example inside their own
``TemporaryDirectory``, real ``config.yaml`` files in the isolated ``HERMES_HOME``, and real sinks (log records,
the Relay ATOF file sink, a real ``post_compaction`` plugin, the agent's ``status_callback``). No ``unittest.mock``
or ``patch``. Each module's docstring lists its properties and every remaining stand-in with the reason for it.

* ``test_lineage_replay_columns_trajectory``: compression lineage guard, holder replay on a live compression
  lease, compact-row columns, trajectory compressor async client.
* ``test_routing_config_preflight``: fallback rebinding, authoritative auxiliary compression route, preflight
  attempt cap, uncompressed overflow warning, over-window fail-closed, growth never replaces the chat.
* ``test_commit_fence_and_stall``: commit fence + durable lease, host timeout wait, admission saturation,
  stall-interrupt backoff.
* ``test_in_place_commit``: in-place compaction commit and refusal on a real store.
* ``test_telemetry_sinks``: attempt records, ``hermes.compaction`` marks, ``post_compaction`` and shared metrics.
"""
