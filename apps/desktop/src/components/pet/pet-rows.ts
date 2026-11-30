/** Sheet row names and the roam's row picks: pure, shared by the sprite and the store. */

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

/** Which way a pet's art looks (pet.json `facing`); petdex art faces left by convention. */
export type PetFacing = 'left' | 'right'

/** Mirror art that looks `art`-ward so the pet looks toward `look` (-1 left, 1 right)? */
export const mirrorToFace = (look: -1 | 1, art: PetFacing = 'left'): boolean => look > 0 !== (art === 'right')

/**
 * Row for a roam hop: the sheet's own jump row, so a pet.json remap of the
 * celebrate `jump` state (e.g. to a smile) never fires mid-wander.
 */
export function roamHopRow(motion: string | null, stateRows = DEFAULT_STATE_ROWS): string | undefined {
  return motion === 'jump' ? stateRows.find(r => r === 'jumping' || r === 'jump') : undefined
}

/**
 * Pick the running row + mirror for a horizontal travel direction.
 *
 * Codex sheets ship dedicated `running-left` / `running-right` locomotion rows
 * (already facing their way → no flip; the opposite one is mirrored). Pets
 * without them get no `row`, so the `run` state resolves it, mirrored to face the
 * travel direction from the art's own `facing`.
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

  return stateRows.includes(other) ? { mirror: true, row: other } : { mirror: mirrorToFace(dir, art) }
}
