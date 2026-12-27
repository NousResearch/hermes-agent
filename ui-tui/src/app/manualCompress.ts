// The manual /compress each chat is waiting on, so Ctrl+C / Esc Esc cancel it. No turn runs meanwhile (`busy` is
// false), so those keys would otherwise quit Hermes or open /rewind while the summary is still being written.
import { t } from '../i18n/runtime.js'

import { getUiState } from './uiStore.js'

export interface RunningCompress {
  cancelled: boolean
  /** The generation the request was sent under; unknown until its snapshot is read. */
  generation?: number
  gw: { request: (method: string, params?: Record<string, unknown>) => Promise<unknown> }
}

const running = new Map<string, RunningCompress>()

/** Track one compress of `sid`; pair with `releaseManualCompress` in a `finally`. */
export function trackManualCompress(gw: RunningCompress['gw'], sid: string): RunningCompress {
  const mine = { cancelled: false, gw }
  running.set(sid, mine)

  return mine
}

export function releaseManualCompress(sid: string, mine: RunningCompress): void {
  if (running.get(sid) === mine) {
    running.delete(sid)
  }
}

/** A compress of `sid` that can still be cancelled. */
export const canCancelCompress = (sid: null | string): boolean => Boolean(sid && running.get(sid)?.cancelled === false)

/** Ask the owner to stop it; its reply prints the outcome. False when there is nothing (left) to cancel, so a
 *  second Ctrl+C keeps its usual meaning. `cancelled` also stops a request that has not been sent yet. */
export function cancelManualCompress(sid: null | string, sys: (text: string) => void): boolean {
  const mine = sid ? running.get(sid) : undefined

  if (!mine || mine.cancelled) {
    return false
  }

  mine.cancelled = true
  sys(t('canonical.controls.compressCancelling'))
  mine.gw
    .request('session.interrupt', {
      session_id: sid,
      execution_generation: mine.generation ?? getUiState().info?.execution_generation
    })
    .catch(() => {})

  return true
}
