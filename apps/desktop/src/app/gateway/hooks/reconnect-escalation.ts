/** When the primary's failing reconnect loop tells the user, and what it says. */

import { translateNow } from '@/i18n'
import { reconnectGateway } from '@/store/gateway-reconnect'
import { windowGatewayStopped } from '@/store/gateway-stopped'
import { $windowMachineUpdating } from '@/store/machine-updating'
import { notify, RECOVERY_ACTIONS } from '@/store/notifications'

// After the reconnect loop has been failing for this long, raise a NON-blocking
// warning toast. Full-screen BootFailureOverlay used to lock the user out of
// reading/drafting for the whole blip even though the transcript is still on
// screen underneath. Confirmed reauth still escalates to the overlay (Sign in
// is required). Time-based (not attempt-count) because full-jitter backoff
// makes attempt counts a meaningless clock.
//
// 5 minutes (not the historical ~45s) so brief transport weather — ticket mint
// flaps, sleep/wake, Wi‑Fi blips that self-heal in 1–3 minutes — never even
// toast. Chat stays readable/draftable the whole time either way.
const RECONNECT_ESCALATE_AFTER_MS = 300_000

/**
 * Warn once that the primary's reconnect loop has failed too long; returns whether it has. Non-blocking:
 * chat stays readable/draftable while the loop keeps retrying, Settings / Gateway menu reachable. A
 * machine being updated, or whose gateway was stopped there, has its own notice (store/machine-updating.ts,
 * store/gateway-stopped.ts).
 */
export function escalateLostConnection(failingSince: number, escalated: boolean): boolean {
  const explained = $windowMachineUpdating.get() || windowGatewayStopped()

  if (escalated || Date.now() - failingSince < RECONNECT_ESCALATE_AFTER_MS || explained) {
    return escalated
  }

  notify({
    kind: 'warning',
    title: translateNow('boot.errors.gatewayConnectionLost'),
    message: translateNow('boot.errors.gatewayConnectionLostDetail'),
    durationMs: 0,
    action: {
      label: translateNow('boot.errors.reconnectNow'),
      onClick: () => void reconnectGateway().catch(() => undefined)
    },
    secondaryAction: RECOVERY_ACTIONS.openGateways()
  })

  return true
}
