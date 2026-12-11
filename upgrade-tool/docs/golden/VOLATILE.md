# Measured same-input volatility

A = independently published original target stage; B = an independent replay of the exact source tar. Evidence below is confined to these fixtures and these runs, not a proof that no other field can vary. A no-difference cell licenses no mask. The source lineage equals the oldest lineage in the first pair.

## 0.20.0 → 0.20.1
- 0.20.0: identical

## 0.20.1 → 0.20.2
- 0.20.0: identical
- 0.20.1: identical

## 0.20.2 → 0.20.3
- 0.20.0: identical
- 0.20.2: identical

## 0.20.3 → 0.20.4
- 0.20.0: identical
- 0.20.3: identical

## 0.20.4 → 0.20.5
- 0.20.0: identical
- 0.20.4: identical

## 0.20.5 → 0.20.6
- 0.20.0: identical
- 0.20.5: identical

## 0.20.6 → 0.21.0
- 0.20.0: identical
- 0.20.6: identical

## 0.21.0 → 0.21.1
- 0.20.0: profiles/fixture/state.db::state_meta.value WHERE {"key":"db_file_generation"} — uuid.uuid4().hex; v2026.9.7:hermes_state.py:914; state.db::state_meta.value WHERE {"key":"db_file_generation"} — uuid.uuid4().hex; v2026.9.7:hermes_state.py:914
- 0.21.0: profiles/fixture/state.db::state_meta.value WHERE {"key":"db_file_generation"} — uuid.uuid4().hex; v2026.9.7:hermes_state.py:914; state.db::state_meta.value WHERE {"key":"db_file_generation"} — uuid.uuid4().hex; v2026.9.7:hermes_state.py:914

## 0.21.1 → 0.21.2
- 0.20.0: identical
- 0.21.1: identical

## 0.21.2 → 0.21.3
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.21.2: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v2026.9.14:hermes_cli/config_backups.py:60`.

## 0.21.3 → 0.21.4
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; shared-state.db::hosted_room_legacy_imports.imported_at — clock(None); v2026.9.21:gateway/hosted_rooms_legacy_import.py:139–140
- 0.21.3: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; shared-state.db::hosted_room_legacy_imports.imported_at — clock(None); v2026.9.21:gateway/hosted_rooms_legacy_import.py:139–140
  Backup filename source: `v2026.9.21:hermes_cli/config_backups.py:60`.

## 0.21.4 → 0.21.5
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.21.4: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v2026.9.24:hermes_cli/config_backups.py:60`.

## 0.21.5 → 0.21.6
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/state.db::messages.message_uid — SQL lower(hex(randomblob(16))); v0.21.6:hermes_state_schema.py:1130; state.db::messages.message_uid — SQL lower(hex(randomblob(16))); v0.21.6:hermes_state_schema.py:1130
- 0.21.5: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/state.db::messages.message_uid — SQL lower(hex(randomblob(16))); v0.21.6:hermes_state_schema.py:1130; state.db::messages.message_uid — SQL lower(hex(randomblob(16))); v0.21.6:hermes_state_schema.py:1130
  Backup filename source: `v0.21.6:hermes_cli/config_backups.py:60`.

## 0.21.6 → 0.21.7
- 0.20.0: identical
- 0.21.6: identical

## 0.21.7 → 0.22.0
- 0.20.0: identical
- 0.21.7: identical

## 0.22.0 → 0.22.2
- 0.20.0: identical
- 0.22.0: identical

## 0.22.2 → 0.22.1
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.22.2: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v0.22.1:hermes_cli/config_backups.py:60`.

## 0.22.1 → 0.22.3
- 0.20.0: identical
- 0.22.1: identical

## 0.22.3 → 0.22.4
- 0.20.0: identical
- 0.22.3: identical

## 0.22.4 → 0.22.5
- 0.20.0: identical
- 0.22.4: identical

## 0.22.5 → 0.22.6
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.22.5: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v0.22.6:hermes_cli/config_backups.py:65`.

## 0.22.6 → 0.22.7
- 0.20.0: identical
- 0.22.6: identical

## 0.22.7 → 0.23.0
- 0.20.0: identical
- 0.22.7: identical

## 0.23.0 → 0.23.1
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.23.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v0.23.1:hermes_cli/config_backups.py:65`.

## 0.23.1 → 0.23.2
- 0.20.0: identical
- 0.23.1: identical

## 0.23.2 → 0.23.3
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.23.2: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v0.23.3:hermes_cli/config_backups.py:72`.

## 0.23.3 → 0.23.4
- 0.20.0: identical
- 0.23.3: identical

## 0.23.4 → 0.23.5
- 0.20.0: identical
- 0.23.4: identical

## 0.23.5 → 0.23.6
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.23.5: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v0.23.6:hermes_cli/config_backups.py:72`.

## 0.23.6 → 1.0.0
- 0.20.0: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
- 0.23.6: backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical; profiles/fixture/backups/config/config.yaml.good.<timestamp> — filename only; local-clock last-known-good copy; bytes and mode identical
  Backup filename source: `v1.0.0:hermes_cli/config_backups.py:72`.

## 1.0.0 → 1.0.1
- 0.20.0: identical
- 1.0.0: identical

## 1.0.1 → 1.0.2
- 0.20.0: identical
- 1.0.1: identical

## Environment-bound, not a volatility mask

Search covered persisted text/link values and string-valued table cells, with absolute sandbox paths and the actual hostname as probes. These are provenance observations, not proof of portability. Numeric PID/UIDs and bare usernames cannot be attributed by spelling alone.
No probed literal observed.

Seed environment, not target-replay volatility: root and `profiles/fixture/cron/jobs.json` persist UTC offsets and local-midnight schedules from this sandbox (`created_at`, `updated_at`, `next_run_at`; e.g. v1.0.2:cron/jobs.py:1571,1840,1866). The room event time literals and session IDs are explicit fixture inputs. `state.db.sessions.profile_name` may derive default/fixture from the physical store placement (v1.0.2:persistence/sqlite/conversation/_store/sessions.py:367–380). Seed-generated IDs, existing timestamps and FTS bytes remain data: do not mask them merely because independent SEEDS differ. No altered-hostname, timezone, umask, UID or filesystem experiment was performed.
