/** Cadences for the floating-pet `pet.info` refresh timer.

Event-capable backends rely on `pet.changed` for live updates but still need
a slow backstop: the gateway seeds the pet signature silently at boot and only
broadcasts when it *moves*, and the one-shot connect pull can race a still-
warming backend (`pet.info` fail-opens to `enabled:false`).
*/

import { batteryPollInterval } from '@/store/power'

export const PET_POLL_MS = 3_000
export const PET_ACTIVE_REFRESH_MS = 15_000
/** Slow safety net when `pet.changed` is available (matches cron backstop). */
export const PET_BACKSTOP_MS = 5 * 60_000
/** Collapse rapid alt-tab / visibilitychange + focus bursts on return. */
export const PET_FOCUS_MIN_GAP_MS = 5_000
/** Cold-start retries after the first connect pull (fail-open recovery). */
export const PET_STARTUP_RETRY_MS = [1_000, 3_000, 8_000] as const

export function petInfoPollIntervalMs(changeEventsAvailable: boolean, active: boolean, onBattery = false): number {
  if (changeEventsAvailable) {
    return batteryPollInterval(PET_BACKSTOP_MS, onBattery)
  }

  return active ? PET_ACTIVE_REFRESH_MS : PET_POLL_MS
}
