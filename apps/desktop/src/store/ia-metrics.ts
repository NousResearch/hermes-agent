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

/** Count `action` once while `$holds` is true and collection is on, re-read when the consent answer
 *  arrives: a state that started before it (a splash shown at boot) still counts if it holds then,
 *  while one that ended first never does. Counts again only after `$holds` has gone false; returns
 *  the unsubscribe. */
export function observeIaState(action: IaAction, $holds: ReadableAtom<boolean>): () => void {
  let counted = false

  const note = () => {
    if (!$holds.get()) {
      counted = false

      return
    }

    if (counted || !desktopMetricsEnabled() || !$recordsIaMetrics.get()) {
      return
    }

    counted = true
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
