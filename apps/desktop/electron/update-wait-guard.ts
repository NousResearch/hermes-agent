/**
 * One live update wait per process, and one bundle-swap relaunch per process.
 *
 * Every local backend start (boot, Reset, Repair, a renderer reconnect) parks in
 * waitForUpdateToFinish while the detached updater runs. A start that a newer attempt
 * superseded used to keep polling: nothing cancelled its wait, so a stack of them sat parked,
 * and when the updater swapped the bundle every one of them reached the relaunch step.
 *
 * begin() hands out the one live wait and aborts the one it replaces, so a superseded wait
 * stops polling, releases nothing it does not own, and never reaches the relaunch step.
 */

export const UPDATE_WAIT_SUPERSEDED_MESSAGE = 'Hermes update wait was superseded by a newer wait.'

export interface UpdateWait {
  /** Aborts when the owner of the wait (app shutdown) or a newer wait cancels this one. */
  signal: AbortSignal
  /** True once a newer wait replaced this one; it must not touch the shared hold screen or relaunch. */
  superseded: () => boolean
  /** The wait ended on its own; a later begin() has nothing of ours to cancel. */
  release: () => void
}

export interface UpdateWaitGuard {
  begin: (parent?: AbortSignal) => UpdateWait
  /** Whether a wait is currently parked. */
  active: () => boolean
}

export function createUpdateWaitGuard(): UpdateWaitGuard {
  let current: { controller: AbortController; superseded: boolean } | null = null

  return {
    active: () => current !== null,
    begin(parent) {
      if (current) {
        current.superseded = true
        current.controller.abort(new Error(UPDATE_WAIT_SUPERSEDED_MESSAGE))
      }

      const entry = { controller: new AbortController(), superseded: false }
      const onParentAbort = () => entry.controller.abort(parent?.reason)

      if (parent?.aborted) {
        onParentAbort()
      } else {
        parent?.addEventListener('abort', onParentAbort, { once: true })
      }

      current = entry

      return {
        signal: entry.controller.signal,
        superseded: () => entry.superseded,
        release: () => {
          parent?.removeEventListener('abort', onParentAbort)

          if (current === entry) {
            current = null
          }
        }
      }
    }
  }
}
