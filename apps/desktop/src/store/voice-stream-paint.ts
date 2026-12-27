import { atom } from 'nanostores'

// One lease per live voice conversation. Replies consume the frame-published transcript, and the
// main process keeps the owning window unthrottled until the last lease goes, hidden or idle
// (`electron/stream-throttle.ts`). Release it when the call ends, or that window never sleeps.
export const $voiceStreamPaintOwners = atom(0)

export function retainVoiceStreamPaint(): () => void {
  $voiceStreamPaintOwners.set($voiceStreamPaintOwners.get() + 1)

  return () => {
    $voiceStreamPaintOwners.set($voiceStreamPaintOwners.get() - 1)
  }
}
