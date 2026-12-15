import './routines.css'

import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import type { CronJob } from '@/hermes'
import { useI18n } from '@/i18n'
import { $cronJobsAwaitingRefresh, cronJobRowKey } from '@/store/cron'
import { $profiles, profileLabel } from '@/store/profile'

import { StatusLabel, type StatusLabelTone } from '../redesign/status-label'

import { plainRunError, routineErrorText } from './routine-error'
import { type RoutineIssue, routineIssue, routinePaused, type RoutineStatus, type STATUS_TONE } from './routine-model'
import { capitalized, formatMoment, runDay } from './routine-schedule'
import { type RoutinesCopy, useRoutinesCopy } from './routines-copy'

/** An agent's display name by profile key, from this machine's profile list. */
export function useAgentLabel(): (profile: string) => string {
  const profiles = useStore($profiles)

  return profile => {
    const found = profiles.find(candidate => candidate.name === profile)

    return found ? profileLabel(found) : profile || 'default'
  }
}

/** Each routine status in the label's four tones: a failure is an error, anything healthy (on, or a
 *  live run) is ok, paused and attention are warn, finished is neutral. */
const STATUS_LABEL_TONE: Record<RoutineStatus, StatusLabelTone> = {
  delivery: 'warn',
  failed: 'error',
  finished: 'neutral',
  on: 'ok',
  overdue: 'warn',
  paused: 'warn',
  running: 'ok'
}

/** The chip-tone union a run shares with a routine status. */
export const RUN_LABEL_TONE: Record<(typeof STATUS_TONE)[RoutineStatus], StatusLabelTone> = {
  bad: 'error',
  good: 'ok',
  muted: 'neutral',
  running: 'ok',
  warn: 'warn'
}

/** A routine's status, in the redesign's one status label. */
export function StatusChip({ status }: { status: RoutineStatus }) {
  const copy = useRoutinesCopy()

  return <StatusLabel tone={STATUS_LABEL_TONE[status]}>{copy.status[status]}</StatusLabel>
}

/** A pause/resume the backend confirmed while the list could not be re-read: the row shows the
 *  confirmed state, and says so until a list lands. */
export function AwaitingRefreshNote({ job }: { job: CronJob }) {
  const copy = useRoutinesCopy()
  const awaiting = useStore($cronJobsAwaitingRefresh)

  return awaiting.has(cronJobRowKey(job)) ? (
    <span className="routines-awaiting-refresh" data-slot="routine-awaiting-refresh">
      {copy.awaitingRefresh}
    </span>
  ) : null
}

/** The agent a routine belongs to (proposal: rows never said which agent). */
export function AgentTag({ label }: { label: string }) {
  return (
    <span className="routines-agent-tag" title={label}>
      {label}
    </span>
  )
}

/** The banner's heading: which run went wrong, by its day ("Yesterday’s run failed"). */
function bannerTitle(issue: RoutineIssue, job: CronJob, copy: RoutinesCopy, locale: string): string {
  if (issue === 'overdue') {
    return copy.banner.overdue
  }

  const streak = job.failure_streak ?? 0

  if (issue === 'failed' && streak > 1) {
    return copy.banner.failedStreak(streak)
  }

  const day = job.last_run_at ? runDay(job.last_run_at, locale) : null
  const words = issue === 'failed' ? copy.banner.failed : copy.banner.notDelivered

  return day ? words[day.kind](day.date) : words.last
}

interface RoutineBannerProps {
  job: CronJob
  busy: boolean
  onRetry: () => void
}

/** A routine whose last run went wrong (rev 1383:21029): which run, the chip, the reason in one plain
 *  sentence, when it tries again, and Retry. Shown only while there is a problem. */
export function RoutineBanner({ busy, job, onRetry }: RoutineBannerProps) {
  const copy = useRoutinesCopy()
  const agentLabel = useAgentLabel()
  const { locale } = useI18n()
  const issue = routineIssue(job)

  if (!issue) {
    return null
  }

  const next =
    issue === 'overdue'
      ? copy.banner.overdueHint
      : job.next_run_at && !routinePaused(job)
        ? copy.banner.retryAt(formatMoment(job.next_run_at, locale))
        : ''

  const raw = routineErrorText(job)
  const detail = raw ? plainRunError(raw, copy, agentLabel(job.profile ?? '')) : ''

  return (
    <div className="routines-banner" role="status">
      <div className="routines-banner-text">
        <p className="routines-banner-title">
          <span>{capitalized(bannerTitle(issue, job, copy, locale), locale)}</span>
          <StatusChip status={issue} />
        </p>
        {(detail || next) && (
          <p className="routines-banner-detail">
            {detail && next
              ? `${detail}${/[.!?。！？]$/.test(detail) ? ' ' : ' · '}${next}`
              : detail || next}
          </p>
        )}
        {/* The plain sentence is for reading; the backend's own words stay one click away for a fix. */}
        {raw && raw !== detail && (
          <details className="routines-banner-raw">
            <summary>{copy.banner.details}</summary>
            <p>{raw}</p>
          </details>
        )}
      </div>
      <Button disabled={busy} onClick={onRetry} variant="secondary">
        {copy.actions.retry}
      </Button>
    </div>
  )
}
