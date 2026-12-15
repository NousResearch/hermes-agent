import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Skeleton } from '@/components/ui/skeleton'
import {
  CRON_RUN_OUTCOMES,
  type CronJob,
  type CronRunOutcome,
  type CronRunRow,
  getCronJobRuns,
  type SessionInfo
} from '@/hermes'
import { useI18n } from '@/i18n'
import { $changeEventsAvailable, $cronChangeTick } from '@/store/live-sync'

import { isCronRunRow, openCronRun, reconcileCronRunVerdicts } from '../cron/open-cron-run'
import { PageCard, PageSection } from '../redesign/page-section'
import { StatusLabel } from '../redesign/status-label'

import { plainRunError } from './routine-error'
import { outputRunStatus, RUN_TONE, type RunChip, runChip, runDurationSeconds } from './routine-model'
import { RUN_LABEL_TONE, useAgentLabel } from './routine-parts'
import { capitalized, formatDuration, formatMoment } from './routine-schedule'
import type { RoutineSource } from './routine-source'
import { useRoutinesCopy } from './routines-copy'

// Runs come from the scheduler's tick: events re-read at once on backends that send them, so the poll
// is a slow backstop there; while a run is live it polls fast (the classic page's cadences).
const RUNS_POLL_MS = 8000
const RUNS_BACKSTOP_MS = 60_000
const LIVE_POLL_MS = 1500

/** The run history loads a batch at a time as it scrolls into view. The endpoint pages by `limit`
 *  alone (newest first, at most 100), so each batch re-reads the newest N, N growing by a batch. */
export const RUNS_BATCH = 20
export const RUNS_CAP = 100

interface RoutineRunsProps {
  job: CronJob
  live: boolean
  source: RoutineSource
  onOpenSession?: (sessionId: string, session?: SessionInfo) => void
}

/** What changes when the routine makes a new attempt or one settles. */
function runAttemptKey(job: CronJob): string {
  const execution = job.latest_execution

  return [execution?.id, execution?.status, job.last_run_at, job.last_status].map(part => part ?? '').join('|')
}

/** Run history (rev 1383:21029): When · Duration · Outcome, newest first, each run opening as a chat
 *  (`openCronRun`); its View / View error shows on hover, on keyboard focus, and always on touch. */
export function RoutineRuns({ job, live, onOpenSession, source }: RoutineRunsProps) {
  const copy = useRoutinesCopy()
  const changeEvents = useStore($changeEventsAvailable)
  const cronChangeTick = useStore($cronChangeTick)
  const scope = source.scopeFor(job)
  const [limit, setLimit] = useState(RUNS_BATCH)
  const [outcome, setOutcome] = useState<CronRunOutcome | ''>('')

  const runs = useQuery({
    // The routine row is the authority that an attempt happened: a run the scheduler refuses up front
    // records a failed attempt without a cron.changed event, so a new attempt is a new read. A bigger
    // batch keeps the shorter list on screen while it loads; another routine's never stands in.
    queryKey: [
      'routine-runs',
      source.connectionId ?? '',
      job.profile ?? '',
      job.id,
      runAttemptKey(job),
      limit,
      outcome
    ],
    placeholderData: (previous, previousQuery) => (previousQuery?.queryKey[3] === job.id ? previous : undefined),
    queryFn: async () => {
      // Unfiltered reads keep the call shape every other caller and test relies on.
      const result = await (outcome
        ? getCronJobRuns(job.id, limit, scope, outcome)
        : getCronJobRuns(job.id, limit, scope))
      // A fresh read re-evaluates every run already opened (#88443).
      reconcileCronRunVerdicts(result)

      return result
    },
    refetchInterval: live ? LIVE_POLL_MS : changeEvents ? RUNS_BACKSTOP_MS : RUNS_POLL_MS
  })

  const { refetch } = runs

  // A fired run moves jobs.json bookkeeping (cron.changed): re-read now.
  useEffect(() => {
    if (cronChangeTick > 0) {
      void refetch()
    }
  }, [cronChangeTick, refetch])

  const list = runs.data ?? []
  const starting = !outcome && live && !list.some(run => runChip(run, job) === 'running')
  // A full batch may have more behind it; a short one is the whole history.
  const more = list.length >= limit && limit < RUNS_CAP
  const loadingMore = runs.isFetching && runs.isPlaceholderData

  return (
    <PageSection
      action={<OutcomeFilter onChange={value => setOutcome(value)} value={outcome} />}
      aria-labelledby="routine-runs-title"
      className="routines-runs"
      headingId="routine-runs-title"
      title={copy.runs}
    >
      {runs.isPending ? (
        <RunsSkeleton />
      ) : list.length === 0 && !starting ? (
        <PageCard>
          <p className="routines-runs-empty">{outcome ? copy.runFilter.noMatch : copy.noRuns}</p>
        </PageCard>
      ) : (
        <PageCard className="routines-runs-table-card" data-card="table">
          <table className="routines-runs-table">
            <thead>
              <tr>
                <th scope="col">{copy.runColumns.when}</th>
                <th scope="col">{copy.runColumns.duration}</th>
                <th scope="col">{copy.runColumns.outcome}</th>
                <td />
              </tr>
            </thead>
            <tbody>
              {starting && <StartingRow />}
              {list.map(run => (
                <RunRow job={job} key={run.id} onOpenSession={onOpenSession} run={run} />
              ))}
            </tbody>
          </table>
        </PageCard>
      )}
      {more && (
        <MoreRuns loading={loadingMore} onReach={() => setLimit(current => Math.min(current + RUNS_BATCH, RUNS_CAP))} />
      )}
      {!more && list.length >= RUNS_CAP && <p className="routines-runs-note">{copy.newestRuns(RUNS_CAP)}</p>}
    </PageSection>
  )
}

const ALL_RUNS = 'all'

/** The outcome filter's label per facet: execution facets reuse their chip's words. */
const FILTER_CHIP: Record<string, RunChip> = {
  cancelled: 'stopped',
  failed: 'failed',
  interrupted: 'interrupted',
  missed: 'missed',
  succeeded: 'succeeded'
}

/** Filters run history on the server, so a match far behind newer runs is found in one read. */
function OutcomeFilter({
  onChange,
  value
}: {
  onChange: (value: CronRunOutcome | '') => void
  value: CronRunOutcome | ''
}) {
  const copy = useRoutinesCopy()

  const label = (option: CronRunOutcome) =>
    option === 'delivery_failed'
      ? copy.runFilter.deliveryFailed
      : option === 'silent'
        ? copy.runFilter.silent
        : copy.runChips[FILTER_CHIP[option]]

  return (
    <Select
      onValueChange={next => onChange(next === ALL_RUNS ? '' : (next as CronRunOutcome))}
      value={value || ALL_RUNS}
    >
      <SelectTrigger aria-label={copy.runFilter.label} className="routines-runs-filter" size="sm">
        <SelectValue />
      </SelectTrigger>
      <SelectContent>
        <SelectItem value={ALL_RUNS}>{copy.runFilter.all}</SelectItem>
        {CRON_RUN_OUTCOMES.map(option => (
          <SelectItem key={option} value={option}>
            {label(option)}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}

/** The end of the loaded history: reaching it (scrolled into view) loads the next batch. */
function MoreRuns({ loading, onReach }: { loading: boolean; onReach: () => void }) {
  const copy = useRoutinesCopy()
  const ref = useRef<HTMLParagraphElement>(null)
  const reach = useRef(onReach)
  reach.current = onReach

  useEffect(() => {
    const element = ref.current

    if (!element || loading) {
      return
    }

    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        reach.current()
      }
    })

    observer.observe(element)

    return () => observer.disconnect()
  }, [loading])

  return (
    <p aria-live="polite" className="routines-runs-note" data-runs-more="" ref={ref}>
      {loading ? copy.loadingMoreRuns : ' '}
    </p>
  )
}

function StartingRow() {
  const copy = useRoutinesCopy()

  return (
    <tr>
      <td>{copy.startingRun}</td>
      <td />
      <td>
        <StatusLabel tone={RUN_LABEL_TONE[RUN_TONE.running]}>{copy.runChips.running}</StatusLabel>
      </td>
      <td />
    </tr>
  )
}

/** Outcomes that read as a problem: their reason shows in place when no chat backs the run. */
const FAILED_CHIPS: ReadonlySet<RunChip> = new Set(['failed', 'delivery', 'missed', 'interrupted'])

/** A run's result, shown for runs that finished their work (a failed send still did); a failure has its reason. */
function shownResult(run: CronRunRow, chip: null | RunChip): CronRunRow['result'] {
  return chip === 'delivery' || chip === null || !FAILED_CHIPS.has(chip) ? run.result : undefined
}

interface RunRowProps {
  job: CronJob
  run: CronRunRow
  onOpenSession?: (sessionId: string, session?: SessionInfo) => void
}

function RunRow({ job, onOpenSession, run }: RunRowProps) {
  const { locale } = useI18n()
  const copy = useRoutinesCopy()
  const agentLabel = useAgentLabel()
  const [showError, setShowError] = useState(false)
  const [showResult, setShowResult] = useState(false)
  const chip = runChip(run, job)
  const seconds = runDurationSeconds(run)
  const when = capitalized(formatMoment((run.started_at || run.last_active) * 1000, locale), locale)
  const opens = isCronRunRow(run) && Boolean(onOpenSession)
  const failed = chip !== null && FAILED_CHIPS.has(chip)
  // A run with no chat behind it says what went wrong in place.
  const reason =
    failed && !opens
      ? plainRunError(outputRunStatus(run)?.reason ?? run.preview ?? '', copy, agentLabel(job.profile ?? ''))
      : ''

  // What the run produced, readable here without opening its chat; never its tool calls.
  const result = shownResult(run, chip)

  const resultToggle = result ? (
    <Button aria-expanded={showResult} onClick={() => setShowResult(!showResult)} size="sm" variant="ghost">
      {copy.runResult.show}
    </Button>
  ) : null

  const detail = opens ? (
    <Button onClick={() => onOpenSession && openCronRun(run, onOpenSession)} size="sm" variant="secondary">
      {failed ? copy.actions.viewError : copy.actions.view}
    </Button>
  ) : reason ? (
    <Button aria-expanded={showError} onClick={() => setShowError(!showError)} size="sm" variant="secondary">
      {copy.actions.viewError}
    </Button>
  ) : null

  const action = (
    <>
      {resultToggle}
      {detail}
    </>
  )

  return (
    <>
      <tr className="routines-runs-row">
        <td>{when}</td>
        <td className="routines-runs-muted">{seconds === null ? '—' : formatDuration(seconds, locale)}</td>
        <td>
          {chip ? (
            <StatusLabel tone={RUN_LABEL_TONE[RUN_TONE[chip]]}>{copy.runChips[chip]}</StatusLabel>
          ) : (
            <span className="routines-runs-muted">—</span>
          )}
        </td>
        <td className="routines-runs-action">{action}</td>
      </tr>
      {showError && reason && (
        <tr className="routines-runs-reason">
          <td colSpan={4}>{reason}</td>
        </tr>
      )}
      {showResult && result && <RunResultRow delivery={chip === 'delivery'} result={result} />}
    </>
  )
}

/** A run's result in place: its final answer, or why there is none; a failed send says so first. */
function RunResultRow({ delivery, result }: { delivery: boolean; result: NonNullable<CronRunRow['result']> }) {
  const copy = useRoutinesCopy()
  const output = result.state === 'output'
  const text = output ? result.excerpt : result.state === 'silent' ? copy.runResult.noChange : copy.runResult.noOutput

  return (
    <tr className="routines-runs-reason" data-run-result={result.state}>
      <td colSpan={4}>
        {delivery && (
          <span className="routines-runs-facets">
            {copy.runResult.ran} · {copy.runChips.delivery}
          </span>
        )}
        <span className={output ? undefined : 'routines-runs-muted'}>{text}</span>
      </td>
    </tr>
  )
}

/** The loaded table's geometry while the first read is out. */
function RunsSkeleton() {
  return (
    <PageCard aria-hidden className="routines-runs-skeleton">
      {Array.from({ length: 3 }, (_, index) => (
        <div className="routines-runs-skeleton-row" key={index}>
          <Skeleton className="h-3 w-32 max-w-full" />
          <Skeleton className="h-3 w-12 max-w-full" />
          <Skeleton className="h-3 w-16 max-w-full" />
        </div>
      ))}
    </PageCard>
  )
}
