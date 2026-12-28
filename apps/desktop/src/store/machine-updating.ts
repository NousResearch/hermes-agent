/**
 * The machine this window is on is being updated: say so once, by name, and keep it up until the
 * window is connected again. Every refused redial in between is expected, not a lost connection.
 */

import { updatingMachine } from '@hermes/shared'
import { atom } from 'nanostores'

import { translateNow } from '@/i18n'
import { dismissNotification, notify } from '@/store/notifications'
import { $gatewayState } from '@/store/session'

const NOTICE_ID = 'machine-updating'

/** The window's machine while it updates, with the refusal its last dial met; null once connected. */
export const $windowMachineUpdating = atom<null | { machine: string; refusal: unknown }>(null)

let stopWatching = (): void => undefined

function clear(): void {
  stopWatching()
  $windowMachineUpdating.set(null)
  dismissNotification(NOTICE_ID)
}

/** A dial of the window's machine failed with *error*: show the notice when it is being updated. False for any other error. */
export function noteMachineUpdating(error: unknown): boolean {
  const machine = updatingMachine(error)
  const shown = $windowMachineUpdating.get()

  // Another reason, or another machine: the old notice no longer says what the user waits for.
  if (shown && shown.machine !== machine) {
    clear()
  }

  if (!machine) {
    return false
  }

  if (!$windowMachineUpdating.get()) {
    notify({
      durationMs: 0,
      id: NOTICE_ID,
      kind: 'info',
      message: translateNow('boot.errors.machineUpdatingDetail'),
      title: translateNow('boot.errors.machineUpdating', machine)
    })

    stopWatching = $gatewayState.listen(state => state === 'open' && clear())
  }

  $windowMachineUpdating.set({ machine, refusal: error })

  return true
}
