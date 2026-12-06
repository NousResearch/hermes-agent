/**
 * A newcomer's first result, as closed IA counters (`ia.first_result.*`): their window could first
 * run a message, and their first message. The first chat a task finished in and the first routine
 * result count where they happen (store/starter-ideas.ts, store/inbox.ts).
 *
 * "First" is read from state the app already keeps (a newcomer with no finished task yet), never
 * from a latch of this module's own, so nothing is kept while collection is off. Each counts at most
 * once per page load, and only when it was actually recorded: a moment that passed while the consent
 * gate was off is not replayed later.
 */

import { $desktopMetricsGate, desktopMetricsEnabled, type DesktopMode, noteMessageSent } from './desktop-metrics'
import { $newcomer } from './first-time-splash'
import { $finishedTaskChats } from './guidance-ledger'
import { recordIaAction } from './ia-metrics'
import { $onboardingPhase, $setupGuidePhase } from './onboarding-phase'
import { $gatewayState } from './session'
import { $recordsIaMetrics } from './shell-policy'

let instanceReadyCounted = false
let firstMessageCounted = false

const collecting = () => desktopMetricsEnabled() && $recordsIaMetrics.get()

/** A newcomer who has not had a task finish yet. */
const beforeFirstResult = () => $newcomer.get() && $finishedTaskChats.get() === 0

/** The newcomer's window can run a message: connected, setup off screen. */
function noteInstanceReady(): void {
  const settingUp = $onboardingPhase.get() === 'shown' || $setupGuidePhase.get() === 'shown'

  if (instanceReadyCounted || settingUp || $gatewayState.get() !== 'open' || !beforeFirstResult() || !collecting()) {
    return
  }

  instanceReadyCounted = true
  recordIaAction('ia.first_result.instance_ready', 'state')
}

/** Watch for the newcomer's window becoming able to run (the consent gate is read after the
 *  connection opens, so it is watched too); returns the unsubscribe. */
export function observeInstanceReady(): () => void {
  // The gate flips before its collector exists (setDesktopMetricsGate): a count in that same tick
  // would be dropped, so the consent answer is read once the turn of the event loop settles.
  const onGate = $desktopMetricsGate.listen(() => queueMicrotask(noteInstanceReady))

  const stores = [
    $finishedTaskChats,
    $gatewayState,
    $newcomer,
    $onboardingPhase,
    $recordsIaMetrics,
    $setupGuidePhase
  ]

  const stops = [onGate, ...stores.map(store => store.listen(noteInstanceReady))]

  noteInstanceReady()

  return () => stops.forEach(stop => stop())
}

/** A message was sent from a session in `mode`: the mode's message count, and a newcomer's first
 *  message (the one before any task of theirs finished). */
export function noteSentMessage(mode: DesktopMode): void {
  noteMessageSent(mode)

  if (firstMessageCounted || !beforeFirstResult() || !collecting()) {
    return
  }

  firstMessageCounted = true
  recordIaAction('ia.first_result.message', 'state')
}

export function resetFirstResultForTests(): void {
  instanceReadyCounted = false
  firstMessageCounted = false
}
