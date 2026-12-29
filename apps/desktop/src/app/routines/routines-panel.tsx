import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import { Tip } from '@/components/ui/tooltip'
import type { CronJob } from '@/hermes'
import { useI18n } from '@/i18n'

import { PageCard, PageSection } from '../redesign/page-section'

import { dismissRoutineFailure } from './routine-dismissal'
import {
  filterRoutines,
  groupRoutines,
  ROUTINE_GROUPS,
  routineFailureDismissible,
  routineStatus,
  routineTitle
} from './routine-model'
import { AgentTag, StatusChip, useAgentLabel } from './routine-parts'
import { describeSchedule } from './routine-schedule'
import type { RoutineSource } from './routine-source'
import { useRoutinesCopy } from './routines-copy'
import { refOf, routineKey, sameRoutine, selectRoutine } from './routines-store'
import type { RoutineActions } from './use-routine-actions'

/** A short list is scanned, not searched; the field appears once it outgrows a glance (as on Agents). */
const SEARCH_FROM = 9

interface RoutineGroupsProps {
  source: RoutineSource
  actions: RoutineActions
  shown: CronJob | null
}

/** Full-page Routines sections (Figma 265-04 / 2663:15525): grouped section heads with right-aligned
 *  counts over rounded settings-surface cards, hairline-divided 56px rows with schedule subtitles,
 *  attention status pills, uppercase agent tags, and trailing chevrons. */
export function RoutineGroups({ actions, shown, source }: RoutineGroupsProps) {
  const { locale, t } = useI18n()
  const copy = useRoutinesCopy()
  const agentLabel = useAgentLabel()
  const [query, setQuery] = useState('')
  const groups = groupRoutines(filterRoutines(source.jobs, query, agentLabel))
  const searching = source.jobs.length >= SEARCH_FROM
  const words = { copy, dayName: (day: string) => t.cron.days[day] ?? day, locale }

  if (source.loading) {
    return (
      <div aria-hidden className="routines-sections">
        <PageCard className="routines-panel-skeleton">
          {Array.from({ length: 4 }, (_, index) => (
            <Skeleton className="h-4 w-56 max-w-full" key={index} />
          ))}
        </PageCard>
      </div>
    )
  }

  return (
    <div className="routines-sections">
      {searching && (
        <SearchField
          aria-label={copy.search}
          containerClassName="routines-list-search"
          escapeClears
          onChange={setQuery}
          placeholder={copy.search}
          value={query}
          variant="box"
        />
      )}
      {searching && query && ROUTINE_GROUPS.every(group => !groups[group].length) && (
        <p className="routines-panel-empty">{copy.noMatchesDescription}</p>
      )}
      {ROUTINE_GROUPS.map(group =>
        groups[group].length ? (
          <PageSection className="routines-section" key={group} meta={groups[group].length} title={copy.groups[group]}>
            <PageCard className="routines-surface-card">
              {groups[group].map(job => {
                const status = routineStatus(job, actions.isLive(job))
                const schedule = describeSchedule(job.schedule, words, job.next_run_at)
                const showChip =
                  status === 'failed' || status === 'overdue' || status === 'delivery' || status === 'running'

                return (
                  <div className="routines-row-item" key={routineKey(job)}>
                    <button
                      aria-current={sameRoutine(job, shown && refOf(shown)) ? 'page' : undefined}
                      className="routines-row portal-row-bleed-hover"
                      onClick={() => selectRoutine(refOf(job))}
                      type="button"
                    >
                      <span className="routines-row-copy">
                        <span className="routines-row-title">{routineTitle(job)}</span>
                        {schedule && <span className="routines-row-schedule">{schedule}</span>}
                      </span>
                      <span className="routines-row-meta">
                        {showChip ? (
                          <StatusChip status={status} />
                        ) : (
                          <span className="sr-only">{copy.status[status]}</span>
                        )}
                        <AgentTag label={agentLabel(job.profile ?? '')} />
                        <Codicon aria-hidden className="routines-row-chevron" name="chevron-right" />
                      </span>
                    </button>
                    {routineFailureDismissible(job) && !actions.isLive(job) && (
                      <Tip label={copy.actions.dismissHint}>
                        <Button
                          aria-label={`${copy.actions.dismiss}: ${routineTitle(job)}`}
                          onClick={() => dismissRoutineFailure(job)}
                          size="icon-sm"
                          variant="ghost"
                        >
                          <Codicon name="close" />
                        </Button>
                      </Tip>
                    )}
                  </div>
                )
              })}
            </PageCard>
          </PageSection>
        ) : null
      )}
    </div>
  )
}
