"""Zero-mock Hypothesis properties replacing the R5 TUI / Desktop / classic-CLI / dashboard mock files.

One module per surface so each stays well under the code-health ``FILE_LINES`` cap and the runner can schedule
them in parallel:

* ``test_cli_and_dashboard_properties`` - classic CLI title and ``--resume`` on a compressed chain, the
  model-switch preflight warning sources, the dashboard sessions endpoints and the SPA's precompressed assets;
* ``test_tui_server_properties`` - the TUI gateway's manual-compress busy claim, cache-edge compaction and
  offload owners, compaction status re-tagging and the compute host's late compress acks;
* ``test_compressor_and_metrics_properties`` - live compression config reload, the manual-compress snapshot
  fence on a real ``AIAgent`` and store, and the compression / prepared-compaction shared metrics.

Each module names its boundary stand-ins in its own docstring.
"""
