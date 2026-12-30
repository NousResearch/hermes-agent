import { prewarmProfileBackend } from '@/store/profile'

import { HOVER_DWELL_MS, useHoverDwell } from './use-hover-dwell'

export const PREWARM_DWELL_MS = HOVER_DWELL_MS

/**
 * useHoverDwell handlers that pre-warm `profile`'s route (see
 * prewarmProfileBackend). Rows that pick a profile on the current source pass
 * prewarmProfilePick, so the warm follows the same route as the click.
 */
export function useProfilePrewarm(
  profile: string | null | undefined,
  warm: (profile: string) => void = prewarmProfileBackend
) {
  const { armDwell, cancelDwell, noteDwellMove } = useHoverDwell(() => warm(profile || 'default'))

  return { cancelPrewarm: cancelDwell, notePointerMove: noteDwellMove, startPrewarm: armDwell }
}
