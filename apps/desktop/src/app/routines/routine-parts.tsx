import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import { Tip } from '@/components/ui/tooltip'
import type { CronJob } from '@/hermes'
import { useI18n } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $fleetRoster } from '@/store/fleet-roster'
import { machineOrderKey } from '@/store/portal-agent-order'
import { $profiles, defaultAgentDisplayName, profileLabel } from '@/store/profile'

import { StatusLabel, type StatusLabelTone } from '../redesign/status-label'

import { dismissRoutineFailure } from './routine-dismissal'
import { plainRunError, routineErrorText } from './routine-error'
import { $otherMachines, $windowMachine } from './routine-machines'
import {
  routineFailureDismissible,
  type RoutineIssue,
  routineIssue,
  routinePaused,
  type RoutineStatus,
  type STATUS_TONE
} from './routine-model'
import { capitalized, formatMoment, runDay } from './routine-schedule'
import { type RoutinesCopy, useRoutinesCopy } from './routines-copy'

/** An agent's display name by profile key: from the window machine's profile list, or, for an agent of
 *  another machine, from the roster that names every machine's agents. */
export function useAgentLabel(): (profile: string, connectionId?: null | string) => string {
  const profiles = useStore($profiles)
  const roster = useStore($fleetRoster)
  const own = machineOrderKey(useStore($windowMachine))

  return (profile, connectionId) => {
    if (connectionId && machineOrderKey(connectionId) !== own) {
      const named = roster?.agents.find(row => row.connectionId === connectionId && row.profile === profile)

      return (
        named?.profileMetadata?.title?.trim() ||
        named?.profileMetadata?.display_name?.trim() ||
        defaultAgentDisplayName(profile || 'default')
      )
    }

    const found = profiles.find(candidate => candidate.name === profile)

    return found ? profileLabel(found) : profile || 'default'
  }
}

/** The saved name of a machine by its connection; the window's own for null. */
export function useMachineLabel(): (connectionId: null | string | undefined) => string {
  const registry = useStore($connectionsRegistry)
  const own = useStore($windowMachine)

  return connectionId =>
    registry?.connections.find(row => machineOrderKey(row.id) === machineOrderKey(connectionId || own))?.label.trim() ??
    ''
}

/** Whose a routine is, in words: its agent, and the machine too once there is more than one, since two
 *  machines can each have an agent of the same name. */
export function useOwnerLabel(): (job: Pick<CronJob, 'connection_id' | 'profile'>) => string {
  const agentLabel = useAgentLabel()
  const machineLabel = useMachineLabel()
  const several = useStore($otherMachines).length > 0

  return job =>
    [agentLabel(job.profile ?? '', job.connection_id), several ? machineLabel(job.connection_id) : '']
      .filter(Boolean)
      .join(' · ')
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
 *  sentence, when it tries again, Dismiss and Retry. Shown only while there is a problem. */
export function RoutineBanner({ busy, job, onRetry }: RoutineBannerProps) {
  const copy = useRoutinesCopy()
  const agentLabel = useAgentLabel()
  const { locale } = useI18n()
  const issue = routineIssue(job)

  if (!issue) {
    return null
  }

  const next =
    issue === 'overdue' && !job.external_scheduler
      ? copy.banner.overdueHint
      : job.next_run_at && !job.external_scheduler && !routinePaused(job)
        ? copy.banner.retryAt(formatMoment(job.next_run_at, locale))
        : ''

  const raw = routineErrorText(job)
  const detail = raw ? plainRunError(raw, copy, agentLabel(job.profile ?? '', job.connection_id)) : ''

  return (
    <div className="routines-banner" role="status">
      <div className="routines-banner-text">
        <p className="routines-banner-title">
          <span>{capitalized(bannerTitle(issue, job, copy, locale), locale)}</span>
          <StatusChip status={issue} />
        </p>
        {(detail || next) && (
          <p className="routines-banner-detail" data-selectable-text="true">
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
      {routineFailureDismissible(job) && (
        <Tip label={copy.actions.dismissHint}>
          <Button disabled={busy} onClick={() => dismissRoutineFailure(job)} variant="ghost">
            {copy.actions.dismiss}
          </Button>
        </Tip>
      )}
      <Button disabled={busy} onClick={onRetry} variant="secondary">
        {copy.actions.retry}
      </Button>
    </div>
  )
}
