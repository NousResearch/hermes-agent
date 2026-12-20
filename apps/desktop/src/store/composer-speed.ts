import { persistBoolean, persistString, storedBoolean, storedString } from '@/lib/storage'

const FAST_KEY = 'hermes.desktop.composer.fast'
const TIER_KEY = 'hermes.desktop.composer.service-tier'

// This is the choice for new chats, not the speed of the foreground session.
let speed = { fast: storedBoolean(FAST_KEY, false), serviceTier: storedString(TIER_KEY) ?? '' }
let issued = 0
let committed = 0

export const getComposerSpeed = (): Readonly<typeof speed> => speed

// Draft choices commit immediately. Live edits commit only on success; a slow
// response must not supersede a more recent choice, even across sessions.
export function stageComposerSpeed(patch: Partial<typeof speed>) {
  const order = ++issued

  return () => {
    if (order <= committed) {
      return
    }

    committed = order
    speed = { ...speed, ...patch }
    persistBoolean(FAST_KEY, speed.fast)
    persistString(TIER_KEY, speed.serviceTier)
  }
}
