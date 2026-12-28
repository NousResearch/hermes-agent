/**
 * Hide private text (emails, keys, passwords) while the screen is shared.
 * Off by default. The masking itself is `lib/streamer-mask.ts`; this store
 * switches it on in every window, helper windows included.
 */

import { Codecs, persistentAtom } from '@/lib/persisted'
import { startStreamerMask } from '@/lib/streamer-mask'

export const $streamerMode = persistentAtom('hermes.desktop.streamerMode.v1', false, Codecs.bool)

let stop: (() => void) | null = null

$streamerMode.subscribe(on => {
  stop?.()
  stop = on ? startStreamerMask() : null
})

export function setStreamerMode(enabled: boolean): void {
  $streamerMode.set(enabled)
}
