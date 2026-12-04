import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { Codicon } from '@/components/ui/codicon'
import { SearchField } from '@/components/ui/search-field'
import { Skeleton } from '@/components/ui/skeleton'
import type { CronJob } from '@/hermes'
import { useI18n } from '@/i18n'

import { RoutineFilterMenu } from './routine-filter-menu'
import { $routineFilters, resetRoutineFilters } from './routine-filters'
import {
  applyRoutineFilters,
  filterRoutines,
  groupRoutines,
  ROUTINE_GROUPS,
  routineFiltersActive,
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
  const filters = useStore($routineFilters)
  // Search first, then the filters, so the count of what a filter hides is of what search matched.
  const searched = filterRoutines(source.jobs, query, agentLabel)
  const shownJobs = applyRoutineFilters(searched, filters)
  const groups = groupRoutines(shownJobs)
  const hidden = searched.length - shownJobs.length
  const filtering = routineFiltersActive(filters)
  const searching = source.jobs.length >= SEARCH_FROM
  const words = { copy, dayName: (day: string) => t.cron.days[day] ?? day, locale }

  if (source.loading) {
    return (
      <div aria-hidden className="routines-sections">
        <div className="routines-surface routines-panel-skeleton">
          {Array.from({ length: 4 }, (_, index) => (
            <Skeleton className="h-4 w-56 max-w-full" key={index} />
          ))}
        </div>
      </div>
    )
  }

  return (
    <div className="routines-sections">
      {/* A short list is scanned, so it has no controls until it needs them; a saved filter keeps its
          menu on a short list too, or a routine it hides could never be brought back. */}
      {(searching || filtering) && (
        <div className="routines-controls">
          {searching ? (
            <SearchField
              aria-label={copy.search}
              containerClassName="routines-list-search"
              escapeClears
              onChange={setQuery}
              placeholder={copy.search}
              value={query}
              variant="box"
            />
          ) : (
            <span className="routines-list-search" />
          )}
          <RoutineFilterMenu />
        </div>
      )}
      {filtering && hidden > 0 && (
        <p className="routines-filter-note" role="status">
          <span>{copy.filters.hidden(hidden)}</span>
          <button className="routines-filter-reset" onClick={resetRoutineFilters} type="button">
            {copy.filters.showAll}
          </button>
        </p>
      )}
      {(query || filtering) && ROUTINE_GROUPS.every(group => !groups[group].length) && (
        <p className="routines-panel-empty">{copy.noMatchesDescription}</p>
      )}
      {ROUTINE_GROUPS.map(group =>
        groups[group].length ? (
          <section className="routines-section" key={group}>
            <div className="routines-section-head">
              <h2>{copy.groups[group]}</h2>
              <span className="routines-section-count">{groups[group].length}</span>
            </div>
            <div className="routines-surface">
              {groups[group].map(job => {
                const status = routineStatus(job, actions.isLive(job))
                const schedule = describeSchedule(job.schedule, words, job.next_run_at)

                const showChip =
                  status === 'failed' || status === 'overdue' || status === 'delivery' || status === 'running'

                return (
                  <button
                    aria-current={sameRoutine(job, shown && refOf(shown)) ? 'page' : undefined}
                    className="routines-row"
                    key={routineKey(job)}
                    onClick={() => selectRoutine(refOf(job))}
                    type="button"
                  >
                    <span className="routines-row-copy">
                      <span className="routines-row-title">{routineTitle(job)}</span>
                      {schedule && <span className="routines-row-schedule">{schedule}</span>}
                    </span>
                    <span className="routines-row-meta">
                      {showChip ? <StatusChip status={status} /> : <span className="sr-only">{copy.status[status]}</span>}
                      <AgentTag label={agentLabel(job.profile ?? '')} />
                      <Codicon aria-hidden className="routines-row-chevron" name="chevron-right" />
                    </span>
                  </button>
                )
              })}
            </div>
          </section>
        ) : null
      )}
    </div>
  )
}
