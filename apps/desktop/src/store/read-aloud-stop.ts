import { atom } from 'nanostores'

import type { StopMode } from '@/lib/speech-delivery'
import { persistString, storedString } from '@/lib/storage'

// What one read-aloud Stop silences. 'current' (default): what is being read and what is already
// queued; a reply message that starts later in the same turn is read. 'turn': the rest of the
// turn, until your next message.
const STOP_MODE_KEY = 'hermes.desktop.readAloudStopMode'

function storedMode(): StopMode {
  return storedString(STOP_MODE_KEY) === 'turn' ? 'turn' : 'current'
}

export const $readAloudStopMode = atom<StopMode>(storedMode())

export function setReadAloudStopMode(mode: StopMode) {
  $readAloudStopMode.set(mode)
  persistString(STOP_MODE_KEY, mode)
}
