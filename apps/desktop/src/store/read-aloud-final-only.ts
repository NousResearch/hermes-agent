import { atom } from 'nanostores'

import { persistBoolean, storedBoolean } from '@/lib/storage'

// Read-aloud reads only a turn's FINAL reply, once the turn has finished, and stays silent through
// its progress notes. Off: every reply message is read as it is written.
const FINAL_ONLY_KEY = 'hermes.desktop.readAloudFinalOnly'

export const $readAloudFinalOnly = atom<boolean>(storedBoolean(FINAL_ONLY_KEY, false))

export function setReadAloudFinalOnly(enabled: boolean) {
  $readAloudFinalOnly.set(enabled)
  persistBoolean(FINAL_ONLY_KEY, enabled)
}
