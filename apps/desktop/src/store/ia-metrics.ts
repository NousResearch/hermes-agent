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
