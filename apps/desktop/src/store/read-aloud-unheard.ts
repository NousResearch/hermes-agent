import { atom } from 'nanostores'

import { persistBoolean, storedBoolean } from '@/lib/storage'

// Off (default): read-aloud reads the replies that arrive while a chat is on screen, and finishes one
// it had started. On: opening a chat also reads the replies you have not heard yet.
const UNHEARD_KEY = 'hermes.desktop.readAloudUnheard'

export const $readAloudUnheard = atom<boolean>(storedBoolean(UNHEARD_KEY, false))

export function setReadAloudUnheard(enabled: boolean) {
  $readAloudUnheard.set(enabled)
  persistBoolean(UNHEARD_KEY, enabled)
}
