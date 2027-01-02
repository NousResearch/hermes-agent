/**
 * A newcomer's first result, as closed IA counters (`ia.first_result.*`): their window could first
 * run a message, and their first message. The first chat a task finished in and the first routine
 * result count where they happen (store/starter-ideas.ts, store/inbox.ts).
 *
 * "First" is read from state the app already keeps (a newcomer with no finished task yet). Each is
 * observed at most once per page load: a first that passed while collection was explicitly off is
 * spent, never recorded by a later opt-in. An unanswered gate waits, as the answer is read after the
 * connection opens.
 */

import { $desktopMetricsGate, desktopMetricsEnabled, type DesktopMode, noteMessageSent } from './desktop-metrics'
import { $newcomer } from './first-time-splash'
import { $finishedTaskChats } from './guidance-ledger'
import { recordIaAction } from './ia-metrics'
import { $onboardingPhase, $setupGuidePhase } from './onboarding-phase'
import { $gatewayState } from './session'
import { $recordsIaMetrics } from './shell-policy'

let instanceReadySeen = false
let firstMessageSeen = false

const collecting = () => desktopMetricsEnabled() && $recordsIaMetrics.get()

/** Observe a first once: record it while collecting, or spend it when the person said no. Anything
 *  else (the answer not read yet, the collector not bound yet) waits for the next look. */
function observeFirst(record: () => void): boolean {
  if (collecting()) {
    record()

    return true
  }

  return $desktopMetricsGate.get() === 'off'
}

/** A newcomer who has not had a task finish yet. */
const beforeFirstResult = () => $newcomer.get() && $finishedTaskChats.get() === 0

/** The newcomer's window can run a message: connected, setup off screen. */
function noteInstanceReady(): void {
  const settingUp = $onboardingPhase.get() === 'shown' || $setupGuidePhase.get() === 'shown'

  if (instanceReadySeen || settingUp || $gatewayState.get() !== 'open' || !beforeFirstResult()) {
    return
  }

  instanceReadySeen = observeFirst(() => recordIaAction('ia.first_result.instance_ready', 'state'))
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
 *  message (the one before any task of theirs finished). Called once prompt.submit took the message,
 *  so a refused send spends nothing. A bot's chat is a tile scoped to the `bots` workspace; the
 *  primary chat is Sessions mode. */
export function noteSentMessage(mode: DesktopMode): void {
  noteMessageSent(mode)

  if (firstMessageSeen || !beforeFirstResult()) {
    return
  }

  firstMessageSeen = observeFirst(() => recordIaAction('ia.first_result.message', 'state'))
}

export function resetFirstResultForTests(): void {
  instanceReadySeen = false
  firstMessageSeen = false
}
