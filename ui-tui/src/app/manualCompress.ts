// The manual /compress a chat is waiting on, so Ctrl+C / Esc Esc cancel it. No turn runs meanwhile (`busy` is
// false), so those keys would otherwise quit Hermes or open /rewind while the summary is still being written.
import { t } from '../i18n/runtime.js'

import { getUiState } from './uiStore.js'

interface RunningCompress {
  cancelled: boolean
  gw: { request: (method: string, params?: Record<string, unknown>) => Promise<unknown> }
  sid: string
}

let running: null | RunningCompress = null

/** Track one compress; returns the release for its `finally`. */
export function trackManualCompress(gw: RunningCompress['gw'], sid: string): () => void {
  const mine = { cancelled: false, gw, sid }
  running = mine

  return () => {
    if (running === mine) {
      running = null
    }
  }
}

/** A compress of `sid` that can still be cancelled. */
export const canCancelCompress = (sid: null | string): boolean => Boolean(sid && running?.sid === sid && !running.cancelled)

/** Ask the owner to stop it; its reply prints the outcome. False when there is nothing (left) to cancel, so a
 *  second Ctrl+C keeps its usual meaning. */
export function cancelManualCompress(sid: null | string, sys: (text: string) => void): boolean {
  if (!running || !canCancelCompress(sid)) {
    return false
  }

  running.cancelled = true
  sys(t('canonical.controls.compressCancelling'))
  running.gw
    .request('session.interrupt', { session_id: sid, execution_generation: getUiState().info?.execution_generation })
    .catch(() => {})

  return true
}
