import type { ReadableAtom } from 'nanostores'

import { $apiRequestScope } from '@/api/client'

import { $desktopMetricsGate, type DesktopActionVia, desktopMetricsEnabled, recordAction } from './desktop-metrics'
import type { IaAction } from './ia-metrics-contract'
import { $recordsIaMetrics } from './shell-policy'

// A consent change invalidates in-flight work even if collection is subsequently re-enabled.
let consentGeneration = 0
$desktopMetricsGate.listen(() => consentGeneration++)
$recordsIaMetrics.listen(() => consentGeneration++)
$apiRequestScope.listen((next, previous) => {
  if (next.connectionId !== previous.connectionId || next.profile !== previous.profile) {
    consentGeneration++
  }
})

export function recordIaAction(action: IaAction, via: DesktopActionVia = 'click'): void {
  if ($recordsIaMetrics.get()) {
    recordAction(action, via)
  }
}

/** State-shaped actions already counted this page load (observeIaState). */
const countedStates = new Set<IaAction>()

/** Count `action` once per page load, the first time `$holds` is true while collection is on. It is
 *  re-read when the consent answer arrives: a state that started before it (a splash shown at boot)
 *  still counts if it holds then, while one that ended first never does. The latch belongs to the
 *  page load, not the subscription, so a re-subscribe (a remounted view) never counts it again.
 *  Returns the unsubscribe. */
export function observeIaState(action: IaAction, $holds: ReadableAtom<boolean>): () => void {
  const note = () => {
    if (countedStates.has(action) || !$holds.get() || !desktopMetricsEnabled() || !$recordsIaMetrics.get()) {
      return
    }

    countedStates.add(action)
    recordIaAction(action, 'state')
  }

  // The gate flips before its collector exists (setDesktopMetricsGate): a count in that same tick
  // would be dropped, so the consent answer is read once the turn of the event loop settles.
  const stops = [
    $desktopMetricsGate.listen(() => queueMicrotask(note)),
    $recordsIaMetrics.listen(note),
    $holds.listen(note)
  ]

  note()

  return () => stops.forEach(stop => stop())
}

export function resetIaStatesForTests(): void {
  countedStates.clear()
}

/** Async outcomes belong to the consenting profile that started the operation. */
export function captureIaRecorder(via: DesktopActionVia = 'state'): (action: IaAction) => void {
  const scope = $apiRequestScope.get()
  const generation = consentGeneration
  const enabled = desktopMetricsEnabled() && $recordsIaMetrics.get()

  return action => {
    const current = $apiRequestScope.get()

    if (
      enabled &&
      generation === consentGeneration &&
      scope.connectionId === current.connectionId &&
      scope.profile === current.profile
    ) {
      recordIaAction(action, via)
    }
  }
}
