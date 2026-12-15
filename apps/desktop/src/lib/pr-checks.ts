import type { HermesPrCheck, HermesReviewShipInfo } from '@/global'

export type PrCheckBucket = 'fail' | 'pass' | 'pending' | 'skipped'

/** What the ship bar can honestly say about the branch's PR checks.
 *  - `unknown`: gh could not answer (signed out, offline, older backend) — never shown as green.
 *  - `outdated`: GitHub's PR head is not the local HEAD, so its checks describe another commit. */
export type PrChecksState = 'failing' | 'none' | 'outdated' | 'passing' | 'pending' | 'unknown' | 'incomplete' | 'skipped'

export interface PrCheckRow {
  bucket: PrCheckBucket
  name: string
  url: string
}

export interface PrChecksSummary {
  state: PrChecksState
  total: number
  failed: PrCheckRow[]
  pending: number
  passed: number
  /** Short SHA of the commit the checks ran on (for `outdated`). */
  headShort: string
}

// GitHub check-run conclusions that are not a failure. Everything else that completed
// (FAILURE, CANCELLED, TIMED_OUT, ACTION_REQUIRED, STARTUP_FAILURE, STALE) blocks.
const RUN_CONCLUSION_BUCKET: Record<string, PrCheckBucket> = {
  NEUTRAL: 'skipped',
  SKIPPED: 'skipped',
  SUCCESS: 'pass'
}

const STATUS_STATE_BUCKET: Record<string, PrCheckBucket> = {
  ERROR: 'fail',
  EXPECTED: 'pending',
  FAILURE: 'fail',
  PENDING: 'pending',
  SUCCESS: 'pass'
}

export function checkBucket(check: HermesPrCheck): PrCheckBucket {
  if (check.kind === 'status') {
    return STATUS_STATE_BUCKET[check.state.toUpperCase()] ?? 'pending'
  }

  if (check.status.toUpperCase() !== 'COMPLETED') {
    return 'pending'
  }

  return RUN_CONCLUSION_BUCKET[check.conclusion.toUpperCase()] ?? 'fail'
}

const UNKNOWN: Omit<PrChecksSummary, 'headShort'> = { failed: [], passed: 0, pending: 0, state: 'unknown', total: 0 }

/** Null when there is no PR row to show at all. */
export function summarizePrChecks(info: HermesReviewShipInfo): null | PrChecksSummary {
  const pr = info.pr

  if (!pr) {
    return null
  }

  const headShort = (pr.headSha || '').slice(0, 7)

  if (!info.ghReady || info.prLookupFailed || !Array.isArray(pr.checks)) {
    return { ...UNKNOWN, headShort }
  }

  const rows = pr.checks.map(check => ({ bucket: checkBucket(check), name: check.name, url: check.url }))
  const failed = rows.filter(row => row.bucket === 'fail')
  const pending = rows.filter(row => row.bucket === 'pending').length
  const passed = rows.filter(row => row.bucket === 'pass').length
  const counts = { failed, headShort, passed, pending, total: rows.length }

  // Checks for a commit the checkout has moved past (or not reached) say nothing about HEAD.
  if (!info.localSha || !pr.headSha) {
    return { ...UNKNOWN, headShort }
  }

  if (info.localSha !== pr.headSha) {
    return { ...counts, state: 'outdated' }
  }

  const state: PrChecksState =
    rows.length === 0 ? 'none' : failed.length > 0 ? 'failing' : pending > 0 ? 'pending' : 'passing'

  // Both transports cap the rollup at 100. A later failure may be missing.
  if (state === 'passing' && rows.length >= 100) {
    return { ...counts, state: 'incomplete' }
  }

  return { ...counts, state: state === 'passing' && !passed ? 'skipped' : state }
}
