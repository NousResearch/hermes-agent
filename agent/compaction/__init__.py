"""Context compaction: one package for every compaction decision and all compaction state.

Migration in progress (see plans/2026-12-25-compaction-package-move): modules move here with
their stems unchanged; typed decision surfaces (Trigger, Guard, Window, Outcome) land with
their first production consumer. No re-exports of old paths: import the full new path.
"""
