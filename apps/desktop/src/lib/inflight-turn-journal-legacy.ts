export const LEGACY_STORAGE_KEY = 'hermes.desktop.inflightTurnJournal.v1'
export const LEGACY_MIGRATION_KEY = 'hermes.desktop.inflightTurnJournal.v2.migrated'

// Latch once a non-throwing read confirms either the migration marker exists or
// no legacy v1 key is present, avoiding two synchronous getItem misses on every
// journal read/write.
let legacyMigrationChecked = false

export function markLegacyMigrationChecked(): void {
  legacyMigrationChecked = true
}

export function resetLegacyMigrationCheckForTests(): void {
  legacyMigrationChecked = false
}

export function readUnmigratedLegacyStore(store: Storage): null | string {
  if (legacyMigrationChecked) {
    return null
  }

  let raw: null | string = null

  try {
    if (store.getItem(LEGACY_MIGRATION_KEY) !== null) {
      legacyMigrationChecked = true

      return null
    }

    raw = store.getItem(LEGACY_STORAGE_KEY)
  } catch {
    return null
  }

  if (raw === null) {
    legacyMigrationChecked = true
  }

  return raw
}
