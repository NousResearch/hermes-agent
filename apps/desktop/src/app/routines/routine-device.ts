import type { CronDeviceProbe, CronJob } from '@/types/cron'

/**
 * A routine's dependency on the user's computer (`requires_device`, cron/scheduler_device.py): the
 * backend refuses each fire while that computer is not connected and stamps the check on the job as
 * `device_probe`. This module reads both for Routines and says, before the user turns the dependency
 * on or resumes such a routine, what on THIS computer would keep it from being connected while
 * nobody is at it. Nothing here infers a dependency: only `requires_device` declares one.
 */

/** `requires_device: "user"`: the computer attached to the chat the routine was made from. */
export const CHAT_COMPUTER = 'user'

export interface RoutineDevice {
  /** `"user"` or a device id, as stored. */
  required: string
  /** The newest pre-fire check, or null before the first one. */
  probe: CronDeviceProbe | null
  /** The required computer is the one this window runs on (by device id), when that is knowable. */
  thisComputer: boolean
}

export function routineDevice(job: CronJob, thisDeviceId: null | string): null | RoutineDevice {
  const required = typeof job.requires_device === 'string' ? job.requires_device.trim() : ''

  if (!required) {
    return null
  }

  const probe = job.device_probe && typeof job.device_probe === 'object' ? job.device_probe : null
  const id = required === CHAT_COMPUTER ? (probe?.device_id ?? null) : required

  return { probe, required, thisComputer: Boolean(thisDeviceId && id === thisDeviceId) }
}

/** A check older than this reads as stale: the computer may have come or gone since. */
export const PROBE_STALE_MS = 24 * 60 * 60 * 1000

export type ProbeFreshness = 'connected' | 'missing' | 'never' | 'stale'

/** How much the last check tells you now: never checked, stale, or a fresh connected/missing answer. */
export function probeFreshness(probe: CronDeviceProbe | null, nowMs = Date.now()): ProbeFreshness {
  const checked = probe?.checked_at ? Date.parse(probe.checked_at) : NaN

  if (!probe || !Number.isFinite(checked)) {
    return 'never'
  }

  if (nowMs - checked > PROBE_STALE_MS) {
    return 'stale'
  }

  return probe.connected ? 'connected' : 'missing'
}

/** Why this computer may not be connected when the routine fires while nobody is at it. */
export type UnattendedGap = 'agentOff' | 'appCloses' | 'noBridge' | 'otherComputer' | 'sleeps'

export interface UnattendedInput {
  /** This window can carry execution on this computer (the Electron app; never the Webapp). */
  bridge: boolean
  /** The routine's agent's "This computer" setting here; null when unknown or not applicable. */
  agentOn: boolean | null
  /** Closing the window keeps the app running (Minimize to tray on and a tray available). */
  staysOpen: boolean
  /** Keep awake is "always": a timed sleep can't drop the connection. */
  staysAwake: boolean
  /** The required computer is this one (false: another computer, which this window can't judge). */
  thisComputer: boolean
}

/** Everything on this computer that would leave the routine's runs blocked while unattended, in the
 *  order a user fixes them. Empty: nothing known stands in the way. */
export function unattendedGaps(input: UnattendedInput): UnattendedGap[] {
  if (!input.bridge) {
    return ['noBridge']
  }

  if (!input.thisComputer) {
    return ['otherComputer']
  }

  const gaps: UnattendedGap[] = []

  if (input.agentOn === false) {
    gaps.push('agentOff')
  }

  if (!input.staysOpen) {
    gaps.push('appCloses')
  }

  if (!input.staysAwake) {
    gaps.push('sleeps')
  }

  return gaps
}
