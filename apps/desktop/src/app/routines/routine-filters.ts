import { Codecs, persistentAtom } from '@/lib/persisted'

import { NO_ROUTINE_FILTERS, type RoutineFilters } from './routine-model'

// Which routines the Routines list leaves out. Persisted (unlike the in-memory selection beside it in
// routines-store.ts): a person who tucks hourly and paused routines away wants them tucked on the next
// launch too, and the list says how many are hidden, so a stale choice cannot silently lose a routine.
const ROUTINE_FILTERS_STORAGE_KEY = 'hermes.desktop.routines.filters.v1'

/** Stored JSON is untrusted: keep only real booleans, so a hand-edited or older shape reads as "off". */
function sanitize(value: unknown): RoutineFilters {
  const record = value && typeof value === 'object' ? (value as Record<string, unknown>) : {}

  return {
    hideFrequent: record.hideFrequent === true,
    hidePaused: record.hidePaused === true
  }
}

export const $routineFilters = persistentAtom<RoutineFilters>(
  ROUTINE_FILTERS_STORAGE_KEY,
  NO_ROUTINE_FILTERS,
  Codecs.json(sanitize)
)

export function setRoutineFilter(key: keyof RoutineFilters, on: boolean): void {
  $routineFilters.set({ ...$routineFilters.get(), [key]: on })
}

export function resetRoutineFilters(): void {
  $routineFilters.set(NO_ROUTINE_FILTERS)
}
