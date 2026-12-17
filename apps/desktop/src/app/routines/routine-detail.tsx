import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import type { CronJob, SessionInfo } from '@/hermes'
import { useI18n } from '@/i18n'

import { jobIsScriptOnly } from '../cron/cron-job-model'
import { PageBreadcrumb } from '../redesign/page-breadcrumb'
import { PageHeader } from '../redesign/page-header'
import { PageCard } from '../redesign/page-section'

import { openRoutineChat } from './routine-chat'
import { $otherMachines } from './routine-machines'
import {
  deliveryTargets,
  nextRunIsExternal,
  routinePaused,
  routineSpent,
  routineStatus,
  routineTitle
} from './routine-model'
import { RoutineBanner, StatusChip, useAgentLabel, useOwnerLabel } from './routine-parts'
import { RoutineRuns } from './routine-runs'
import { capitalized, describeSchedule, formatMoment } from './routine-schedule'
import type { RoutineSource } from './routine-source'
import { useRoutinesCopy } from './routines-copy'
import { openRoutineSheet, refOf } from './routines-store'
import type { RoutineActions } from './use-routine-actions'

/** Where results go, in words: each channel's name, the agent's own chat, or "kept in Runs only". */
export function useDeliveryLabel(): (job: CronJob) => string {
  const { t } = useI18n()
  const copy = useRoutinesCopy()
  const agentLabel = useAgentLabel()

  return job => {
    const targets = deliveryTargets(job.deliver)

    if (!targets.length) {
      return copy.keptInRuns
    }

    return targets
      .map(target => {
        if (target === 'bot-chat' || target.startsWith('bot-chat:')) {
          return copy.agentChat(agentLabel(target.slice('bot-chat:'.length) || job.profile || '', job.connection_id))
        }

        return t.cron.deliveryLabels[target] ?? target
      })
      .join(' · ')
  }
}

interface RoutineDetailProps {
  job: CronJob
  source: RoutineSource
  actions: RoutineActions
  /** Below wide the breadcrumb's first crumb goes back to the list. */
  onBack?: () => void
  onOpenSession?: (sessionId: string, session?: SessionInfo) => void
}

/** One routine on the stage (rev 1383:21029): breadcrumb, its name and status with Run now, Pause or
 *  Resume and Edit; the failed-run banner; one card with its instruction beside when it runs and where
 *  results go; and its run history. */
export function RoutineDetail({ actions, job, onBack, onOpenSession, source }: RoutineDetailProps) {
  const { t } = useI18n()
  const title = routineTitle(job)
  const live = actions.isLive(job)

  return (
    <div className="routines-detail">
      <PageHeader
        actions={<RoutineHeaderActions actions={actions} connectionId={source.connectionId} job={job} />}
        badge={<StatusChip status={routineStatus(job, live)} />}
        breadcrumb={
          <PageBreadcrumb
            items={[
              onBack ? { label: t.cron.title, onClick: onBack } : { label: t.cron.title },
              { label: title }
            ]}
            label={t.cron.title}
          />
        }
        className="routines-detail-header"
        title={title}
      />
      <div className="routines-detail-body">
        <RoutineBanner busy={actions.isBusy(job) || live} job={job} onRetry={() => void actions.runNow(job)} />
        <RoutineSummary job={job} />
        <RoutineRuns job={job} live={live} onOpenSession={onOpenSession} source={source} />
      </div>
    </div>
  )
}

interface RoutineHeaderActionsProps {
  actions: RoutineActions
  connectionId: null | string
  job: CronJob
}

/** Run now (Run routine while paused; Stop while a run is live), Pause or Resume, Ask agent to edit and
 *  Edit, each with its tooltip on hover and on keyboard focus (rev 1406:23973). Ask agent to edit opens
 *  a chat with the routine's own agent on its machine, holding an unsent request that names this job's
 *  id, so a same-named routine of another agent is never the one changed. */
function RoutineHeaderActions({ actions, connectionId, job }: RoutineHeaderActionsProps) {
  const { t } = useI18n()
  const c = t.cron
  const copy = useRoutinesCopy()
  const busy = actions.isBusy(job)
  const paused = routinePaused(job)
  const stopping = actions.isStopping(job)
  const toggle = paused ? c.resume : c.pause

  return (
    <>
      {actions.isLive(job) ? (
        <Button disabled={stopping} onClick={() => void actions.stop(job)} variant="secondary">
          <Codicon name="debug-stop" />
          {stopping ? c.control.stopping : c.control.stop}
        </Button>
      ) : (
        <Tip label={copy.actions.runNowHint}>
          <Button disabled={busy} onClick={() => void actions.runNow(job)}>
            {paused ? copy.actions.runRoutine : copy.actions.runNow}
          </Button>
        </Tip>
      )}
      {/* A routine with no runs left has nothing to pause or resume: Run now starts it again. */}
      {!routineSpent(job) && (
        <Tip label={toggle}>
          <Button
            aria-label={toggle}
            disabled={busy}
            onClick={() => void actions.pauseResume(job)}
            size="icon"
            variant="secondary"
          >
            <Codicon name={paused ? 'play' : 'debug-pause'} />
          </Button>
        </Tip>
      )}
      <Tip label={copy.actions.askToEditHint}>
        <Button
          onClick={() =>
            openRoutineChat(connectionId, job.profile || 'default', copy.editInChatPrompt(routineTitle(job), job.id))
          }
          variant="secondary"
        >
          <Codicon name="comment-discussion" />
          {copy.actions.askToEdit}
        </Button>
      </Tip>
      <Tip label={c.edit}>
        <Button
          aria-label={c.edit}
          onClick={() => openRoutineSheet({ mode: 'edit', ref: refOf(job) })}
          size="icon"
          variant="secondary"
        >
          <Codicon name="edit" />
        </Button>
      </Tip>
    </>
  )
}

/** Past this many lines an instruction folds, with a way to read the rest. */
const INSTRUCTION_LINES = 8

/** The summary card: what it does on the left; how often, its last and next run and where results go
 *  on the right (one column on compact). Times read in the app's own words ("Yesterday, 7:00 AM"). */
function RoutineSummary({ job }: { job: CronJob }) {
  const { locale, t } = useI18n()
  const copy = useRoutinesCopy()
  const deliveryLabel = useDeliveryLabel()
  const ownerLabel = useOwnerLabel()
  const severalMachines = useStore($otherMachines).length > 0
  const [expanded, setExpanded] = useState(false)
  const words = { copy, dayName: (day: string) => t.cron.days[day] ?? day, locale }
  const instruction = jobIsScriptOnly(job) && !job.prompt ? copy.scriptRoutine : (job.prompt ?? '')
  const long = instruction.split('\n').length > INSTRUCTION_LINES || instruction.length > INSTRUCTION_LINES * 80

  const next = routinePaused(job)
    ? copy.status.paused
    : job.next_run_at
      ? capitalized(formatMoment(job.next_run_at, locale), locale)
      : copy.notScheduled

  const facts: [string, string, string?][] = [
    ...(severalMachines ? [[copy.agent, ownerLabel(job)] as [string, string]] : []),
    [copy.frequency, describeSchedule(job.schedule, words, job.next_run_at)],
    [copy.lastRan, job.last_run_at ? capitalized(formatMoment(job.last_run_at, locale), locale) : copy.notRunYet],
    [copy.nextRunLabel, next, nextRunIsExternal(job) ? copy.externalSchedulerHint : undefined],
    [copy.sendResultsTo, deliveryLabel(job)]
  ]

  return (
    <PageCard aria-label={routineTitle(job)} as="section" className="routines-summary">
      <div className="routines-summary-instruction">
        <h2>{copy.instruction}</h2>
        <p data-folded={long && !expanded ? '' : undefined}>{instruction}</p>
        {long && (
          <Button aria-expanded={expanded} onClick={() => setExpanded(!expanded)} size="inline" variant="textStrong">
            {expanded ? t.common.collapse : t.common.expand}
          </Button>
        )}
      </div>
      <dl className="routines-summary-facts">
        {facts.map(([label, value, note], index) => (
          <div key={index}>
            <dt>{label}</dt>
            <dd>
              {value}
              {note && <p className="routines-field-note">{note}</p>}
            </dd>
          </div>
        ))}
      </dl>
    </PageCard>
  )
}
