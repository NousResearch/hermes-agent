import type { CronJob, CronRunPreview } from '@/hermes'

// Which run setups the person has already looked at, per routine on one machine. Scoped in the key
// by connection, agent (profile) and routine id: the same id on another agent or machine is a
// different routine. Only the digest is kept, never the setup itself.
const STORAGE_KEY = 'hermes:routines:run-reviewed:v1'

export const reviewKey = (connectionId: null | string, job: Pick<CronJob, 'id' | 'profile'>) =>
  `${connectionId ?? ''}\u0000${job.profile ?? ''}\u0000${job.id}`

function readReviewed(): Record<string, string> {
  try {
    const parsed: unknown = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? '{}')

    return parsed && typeof parsed === 'object' ? (parsed as Record<string, string>) : {}
  } catch {
    return {}
  }
}

export function reviewedDigest(key: string): null | string {
  return readReviewed()[key] ?? null
}

export function rememberReviewed(key: string, digest: string): void {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify({ ...readReviewed(), [key]: digest }))
  } catch {
    // Storage full or blocked: the next Run now asks again, which is the safe side.
  }
}

/**
 * Whether Run now shows what the run will do before it starts. Always for a paused routine (it may
 * not have run in a while, and the run is an extra one) and for a run the scheduler would refuse;
 * otherwise only before the first manual run of this setup, unless its last scheduled run already
 * ran with exactly this setup (the extra run then does what the schedule already does).
 */
export function needsRunReview(preview: CronRunPreview, reviewed: null | string): boolean {
  if (!preview.manifest || preview.paused) {
    return true
  }

  if (reviewed === preview.manifest.digest) {
    return false
  }

  return preview.matches_last_scheduled !== true
}
