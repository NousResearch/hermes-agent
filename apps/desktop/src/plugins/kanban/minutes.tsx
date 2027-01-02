import { Button, cn, Codicon, useQuery, useValue } from '@hermes/plugin-sdk'

import { $boardSlug, fetchWorkerMinutes, minutesKey, type ProgressView, routedToScope, useKanbanScope } from './api'
import { MINUTE_FACTS, MINUTE_FILES, type WorkerMinute } from './types'
import { type KanbanText, Section, useKanban } from './ui'

/** Older gateways omit the run hint. Never poll them, or an empty/collapsed lane. */
export function useWorkerMinutes(runs: number[], view: ProgressView, paused = false) {
  const scope = useKanbanScope()
  const slug = useValue($boardSlug)
  const ids = runs.toSorted((a, b) => a - b)
  const { data, isError } = useQuery({
    enabled: query => !paused && ids.length > 0 && slug === $boardSlug.get() && routedToScope(query),
    gcTime: view === 'board' ? 15_000 : 0,
    queryFn: () => fetchWorkerMinutes(ids, view),
    // Closing a run needs one last read even if the drawer stays open.
    queryKey: minutesKey(scope, slug, ids, view),
    refetchInterval: view === 'finished' ? false : 15_000,
    retry: false,
    staleTime: 15_000
  })

  return isError ? undefined : data
}

export function useTaskMinutes(run: null | number | undefined, running: boolean) {
  const results = useWorkerMinutes(run ? [run] : [], running ? 'running' : 'finished')
  return run ? results?.[run] : undefined
}

function resultTone(facts: WorkerMinute['facts']) {
  if (
    facts.failed ||
    facts.errors ||
    facts.buildFailed ||
    facts.lintFailed ||
    facts.blocked ||
    facts.subtasksFailed ||
    facts.consoleErrors ||
    facts.consoleWarnings
  ) {
    return 'warning'
  }
  if (facts.passed || facts.built || facts.subtasksDone || facts.cardDone || facts.consoleErrors === 0) {
    return 'success'
  }
  return 'neutral'
}

interface MinuteRowProps {
  compact?: boolean
  k: KanbanText
  minute: WorkerMinute
}

export function MinuteRow({ compact = false, k, minute }: MinuteRowProps) {
  const { facts } = minute
  const files = compact ? undefined : minute.files
  const time = new Date(minute.at * 1000)
  const tone = resultTone(facts)
  const failed = tone === 'warning'
  const passed = tone === 'success'
  const edits = files?.changed || files?.created || files?.deleted
  const summary = MINUTE_FACTS.filter(key => facts[key] !== undefined)
    .filter(
      key =>
        !(key === 'changed' && edits) && !(key === 'read' && files?.read) && !(key === 'searched' && files?.matches)
    )
    .slice(0, compact ? 2 : undefined)
    .map(key => {
      const text = k.minute[key](facts[key]!, (key === 'consoleErrors' ? facts.consoleWarnings : facts.total) ?? 0)
      if (key === 'diffFiles' && (facts.added || facts.removed)) {
        return text + ' (+' + (facts.added ?? 0) + ' −' + (facts.removed ?? 0) + ')'
      }

      return key === 'matches' && facts.atLeast ? '≥ ' + text : text
    })
    .join(compact ? '\n' : ' · ')

  return (
    <div
      className={cn(
        'flex items-baseline gap-2 leading-snug text-(--ui-text-secondary)',
        compact ? 'text-[0.6875rem]' : 'py-1.5 text-[0.75rem]'
      )}
    >
      <time
        className="shrink-0 tabular-nums text-(--ui-text-tertiary)"
        dateTime={time.toISOString()}
        title={time.toLocaleString()}
      >
        {time.toLocaleTimeString(undefined, { hour: '2-digit', minute: '2-digit' })}
      </time>
      <span
        className={cn(
          'self-start pt-px',
          failed ? 'text-ds-warning' : passed ? 'text-ds-success' : 'text-(--ui-text-tertiary)'
        )}
      >
        <Codicon name={failed ? 'warning' : passed ? 'pass' : facts.changed ? 'edit' : 'history'} size="0.8rem" />
      </span>
      <div className="flex min-w-0 flex-1 flex-col gap-0.5">
        {summary && (
          <span className={cn(compact && 'line-clamp-3 whitespace-pre-line', !!failed && 'text-ds-warning')}>
            {summary}
          </span>
        )}
        {files &&
          MINUTE_FILES.map(action => {
            const names = files[action]
            return names?.length ? (
              <span className="min-w-0 wrap-anywhere" key={action}>
                <span className="text-(--ui-text-tertiary)">{k.minuteFiles[action]} </span>
                <span className="font-mono text-[0.6875rem]">{names.join(', ')}</span>
              </span>
            ) : null
          })}
      </div>
    </div>
  )
}

export function ProgressList({ minutes }: { minutes: WorkerMinute[] }) {
  const k = useKanban()
  return (
    <ul>
      {minutes.map(minute => (
        <li key={minute.at}>
          <MinuteRow k={k} minute={minute} />
        </li>
      ))}
    </ul>
  )
}

interface ProgressPreviewProps {
  expanded: boolean
  minutes?: WorkerMinute[]
  onExpand: () => void
}

export function ProgressPreview({ expanded, minutes, onExpand }: ProgressPreviewProps) {
  const k = useKanban()
  if (expanded || !minutes?.length) {
    return null
  }
  return (
    <Section
      action={
        minutes.length > 2 && (
          <Button onClick={onExpand} size="xs" variant="ghost">
            {k.showAllResults}
          </Button>
        )
      }
      label={k.recentResults}
    >
      <ProgressList minutes={minutes.slice(0, 2)} />
    </Section>
  )
}
