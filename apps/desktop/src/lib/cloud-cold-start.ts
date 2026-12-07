import { isTimeoutError } from '@/lib/with-timeout'

/**
 * Whether a failed dial of a Hermes Cloud machine is its cold start: the machine (asleep, or still
 * starting) did not answer in time, or answered "not yet" (503). Only that is the "available,
 * waking" state the app parks and retries quietly. Anything else (stopped, access lost, an update
 * required, a local gateway that will not start) is a real failure the user sees with its reason.
 *
 * Main's dial errors cross IPC as their message (Electron drops custom fields), so the cold-start
 * class is read from main's own transport wording: its connect timeouts and the ticket mint's
 * unreachable-host answer. A refused connection (nothing listening) is not a cold start.
 */
const COLD_START_MARKERS = [
  'Timed out connecting to Hermes backend',
  'Timed out reconnecting to Hermes backend',
  'Timed out re-minting the gateway WebSocket URL',
  'the connection timed out or the host could not be resolved',
  'while refreshing its WebSocket ticket. Try reconnecting.'
] as const

/** A 503 ("not yet") from the machine, as main's API transport words it (`503: <detail>`). */
const NOT_YET = /(^|[\s:])503: |\(status 503\)/

export function isCloudColdStart(error: unknown): boolean {
  if (isTimeoutError(error)) {
    return true
  }

  const message = error instanceof Error ? error.message : typeof error === 'string' ? error : ''

  return COLD_START_MARKERS.some(marker => message.includes(marker)) || NOT_YET.test(message)
}
