import { useEffect } from 'react'

import { holdsUnsentInput } from '@/store/unsent-input'
import { $dictating, $voiceOwner } from '@/store/voice-owner'
import { $voicePlayback } from '@/store/voice-playback'
import { $voiceStreamPaintOwners } from '@/store/voice-stream-paint'

/** Attached files, an unsent edit, a recording, its transcript, a call or speech: all of it lives in
 *  this page and ends with it. Typed text is saved and moves to the main window. */
const hudHoldsWork = (): boolean => {
  const voice = $voiceOwner.get()

  return (
    holdsUnsentInput() ||
    $dictating.get() ||
    Boolean(voice && !voice.remote) ||
    $voiceStreamPaintOwners.get() > 0 ||
    $voicePlayback.get().status !== 'idle'
  )
}

/** HUD side of a Dock click: may the main process close this window now? */
export function useHudYield(): void {
  useEffect(() => window.hermesDesktop?.hud?.onYieldRequest?.(() => !hudHoldsWork()), [])
}
