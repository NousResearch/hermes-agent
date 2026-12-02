/** Sheet row names and the roam's row picks: pure, shared by the sprite and the store. */

import type { PetState } from '@/store/pet'

// Mirrors agent.pet.constants.CODEX_STATE_ROWS (Petdex current taxonomy).
export const DEFAULT_STATE_ROWS = [
  'idle',
  'running-right',
  'running-left',
  'waving',
  'jumping',
  'failed',
  'waiting',
  'running',
  'review'
]

export const DEFAULT_LOOP_MS = 1100

export const STATE_ALIASES: Partial<Record<PetState, string[]>> = {
  idle: ['idle'],
  wave: ['wave', 'waving'],
  jump: ['jump', 'jumping'],
  run: ['run', 'running'],
  failed: ['failed'],
  review: ['review'],
  waiting: ['waiting'],
  // Opt-in (pet.json `behaviors.sleep`); without it the idle row shows.
  sleep: ['sleep', 'idle']
}

export const ROW_TO_STATE: Record<string, PetState> = {
  idle: 'idle',
  wave: 'wave',
  waving: 'wave',
  jump: 'jump',
  jumping: 'jump',
  run: 'run',
  running: 'run',
  'running-right': 'run',
  'running-left': 'run',
  failed: 'failed',
  review: 'review',
  waiting: 'waiting'
}

/** Which way a pet's art looks (pet.json `facing`); petdex art faces left by convention. */
export type PetFacing = 'left' | 'right'

/** Mirror art that looks `art`-ward so the pet looks toward `look` (-1 left, 1 right)? */
export const mirrorToFace = (look: -1 | 1, art: PetFacing = 'left'): boolean => look > 0 !== (art === 'right')

// The sheet's own row for `state`: roaming bypasses pet.json remaps so a
// remapped jump/run (a smile, a laptop) never plays while the pet moves.
const sheetRow = (state: PetState, stateRows: string[]) => stateRows.find(r => STATE_ALIASES[state]?.includes(r))

export function roamHopRow(motion: string | null, stateRows = DEFAULT_STATE_ROWS): string | undefined {
  return motion === 'jump' ? sheetRow('jump', stateRows) : undefined
}

/**
 * The walk row + mirror for a travel direction: a dedicated `running-left` /
 * `running-right` row already faces its way (the opposite one is mirrored);
 * otherwise the sheet's run row, mirrored from the art's `facing`.
 */
export function roamWalkRow(
  dir: -1 | 0 | 1,
  stateRows = DEFAULT_STATE_ROWS,
  art: PetFacing = 'left'
): { row?: string; mirror: boolean } {
  if (dir === 0) {
    return { mirror: false }
  }

  const [own, other] = dir > 0 ? ['running-right', 'running-left'] : ['running-left', 'running-right']

  if (stateRows.includes(own)) {
    return { mirror: false, row: own }
  }

  return stateRows.includes(other)
    ? { mirror: true, row: other }
    : { mirror: mirrorToFace(dir, art), row: sheetRow('run', stateRows) }
}
