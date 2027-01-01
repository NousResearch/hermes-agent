/**
 * The free tier's sign-in and the update as closed IA counters (`ia.sign_in.*`, `ia.update.*`), read
 * off the stores' own transitions; nothing here changes either flow. The update toast's offer and its
 * "See what's new" count where the toast is raised (store/updates.ts), the Webapp notice's buttons
 * where they are (app/discovery/update-ready-notice.tsx).
 */

import { $freeTierSignIn, type FreeTierSignInFailure, type FreeTierSignInState } from './free-tier-sign-in'
import { recordIaAction } from './ia-metrics'
import type { IaAction } from './ia-metrics-contract'
import { $newVersionNoticeShown } from './new-version'
import { $backendUpdateApply, $updateApply, type UpdateApplyState } from './updates'

const SIGN_IN_FAILED: Record<FreeTierSignInFailure, IaAction> = {
  busy: 'ia.sign_in.failed_busy',
  error: 'ia.sign_in.failed_error',
  timed_out: 'ia.sign_in.failed_timed_out',
  unavailable: 'ia.sign_in.failed_unavailable',
  unreachable: 'ia.sign_in.failed_unreachable'
}

function signInAction(prev: FreeTierSignInState, next: FreeTierSignInState): IaAction | null {
  if (prev.status === 'closed' && (next.status === 'offer' || next.status === 'requested')) {
    return 'ia.sign_in.shown'
  }

  // A try again from a failed screen is not a new start.
  if (next.status === 'setting_up' && prev.status === 'offer') {
    return 'ia.sign_in.from_offer'
  }

  if (next.status === 'setting_up' && prev.status === 'requested') {
    return 'ia.sign_in.from_button'
  }

  if (next.status === 'completed') {
    return 'ia.sign_in.completed'
  }

  return next.status === 'failed' ? SIGN_IN_FAILED[next.kind] : null
}

export function signInIaTransition(prev: FreeTierSignInState, next: FreeTierSignInState): void {
  const action = prev.status === next.status ? null : signInAction(prev, next)

  if (action) {
    recordIaAction(action, 'state')
  }
}

/** How an apply that stopped running ended. A desktop `restart` is not one yet: it is announced
 *  before the updater's hand-off is confirmed and may still turn into an `error`. */
const APPLY_ENDED: Partial<Record<UpdateApplyState['stage'], IaAction>> = {
  done: 'ia.update.finished',
  error: 'ia.update.failed',
  guiSkew: 'ia.update.manual',
  idle: 'ia.update.finished',
  manual: 'ia.update.manual'
}

/** The desktop updater announced its hand-off and the window is waiting for it to go through. */
const handingOff = (state: UpdateApplyState) => !state.applying && state.stage === 'restart'

function updateApplyAction(prev: UpdateApplyState, next: UpdateApplyState): IaAction | undefined {
  if (!prev.applying && next.applying) {
    return 'ia.update.started'
  }

  if (prev.applying && !next.applying) {
    return APPLY_ENDED[next.stage]
  }

  return handingOff(prev) && next.stage === 'error' ? 'ia.update.failed' : undefined
}

export function updateApplyIaTransition(prev: UpdateApplyState, next: UpdateApplyState): void {
  const action = updateApplyAction(prev, next)

  if (action) {
    recordIaAction(action, 'state')
  }
}

/** The window is going away while a hand-off is still pending: the updater took over (every
 *  updater quits the app only once the hand-off went through, and a refused one lands on `error`
 *  first). Runs in the capture phase, ahead of the metrics store's own pagehide persist. */
function finishHandOff(): void {
  if (handingOff($updateApply.get())) {
    recordIaAction('ia.update.finished', 'state')
  }
}

function follow<T>(
  store: { get: () => T; listen: (cb: (next: T) => void) => () => void },
  step: (prev: T, next: T) => void
) {
  let current = store.get()

  return store.listen(next => {
    const prev = current

    current = next
    step(prev, next)
  })
}

/** Subscribe the sign-in, both update applies and the Webapp's newer-build notice; returns the
 *  unsubscribe. */
export function observeIaFlows(): () => void {
  const stops = [
    follow($freeTierSignIn, signInIaTransition),
    follow($updateApply, updateApplyIaTransition),
    follow($backendUpdateApply, updateApplyIaTransition),
    follow($newVersionNoticeShown, (prev, next) => {
      if (!prev && next) {
        recordIaAction('ia.update.web_offered', 'state')
      }
    })
  ]

  window.addEventListener('pagehide', finishHandOff, { capture: true })
  stops.push(() => window.removeEventListener('pagehide', finishHandOff, { capture: true }))

  return () => stops.forEach(stop => stop())
}
