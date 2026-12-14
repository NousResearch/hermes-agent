import { compactNumber } from '@hermes/shared'
import { useQuery } from '@tanstack/react-query'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { type CronJob, getCronForecast, getCronUsage } from '@/hermes'
import { useI18n } from '@/i18n'

import { openRoutineChat } from './routine-chat'
import { type CheckProjection, formatCount, formatUsd, projectChecks, routineCheckKind } from './routine-cost'
import { type RoutineCostCopy, useRoutineCostCopy } from './routine-cost-copy'
import type { RoutineDraft } from './routine-draft'
import { composeSchedule } from './routine-schedule'
import type { RoutineSource } from './routine-source'

/** How long the schedule must sit still before it is read (a custom phrase is typed a key at a time). */
const SETTLE_MS = 300
/** The history a routine's pace is read from. */
export const PACE_DAYS = 30

function useSettled<T>(value: T): T {
  const [settled, setSettled] = useState(value)

  useEffect(() => {
    const timer = window.setTimeout(() => setSettled(value), SETTLE_MS)

    return () => window.clearTimeout(timer)
  }, [value])

  return settled
}

function limitOf(draft: RoutineDraft): null | number {
  const value = Number.parseInt(draft.runLimit, 10)

  return Number.isFinite(value) && value > 0 ? value : null
}

interface RoutineCostPreviewProps {
  draft: RoutineDraft
  job: CronJob | null
  source: RoutineSource
}

/** Under the schedule: the checks it makes over the next day (the scheduler's reading, capped by the
 *  run limit), what each check does, and for a routine that has run, the model calls and spend at its
 *  recent pace. A backend without the forecast route shows nothing rather than a guess. */
export function RoutineCostPreview({ draft, job, source }: RoutineCostPreviewProps) {
  const copy = useRoutineCostCopy()
  const { locale } = useI18n()
  const scope = job ? source.scopeFor(job) : source.createScope(draft.profile)
  const schedule = useSettled(draft.pick ? composeSchedule(draft.pick) : '')
  const repeat = limitOf(draft)
  const completed = job?.repeat?.completed ?? 0
  const kind = routineCheckKind(job)

  const forecast = useQuery({
    enabled: Boolean(schedule),
    queryFn: () => getCronForecast({ completed, repeat, schedule }, scope),
    queryKey: ['routine-forecast', source.connectionId ?? '', scope.profile ?? '', schedule, repeat, completed],
    retry: false,
    staleTime: 60_000
  })

  const history = useQuery({
    enabled: Boolean(job) && kind !== 'script',
    queryFn: async () => (await getCronUsage(PACE_DAYS, scope, job?.id))[0] ?? null,
    queryKey: ['routine-usage', source.connectionId ?? '', scope.profile ?? '', job?.id ?? '', PACE_DAYS],
    retry: false,
    staleTime: 60_000
  })

  if (!schedule || !forecast.data) {
    return null
  }

  const projection = projectChecks(forecast.data, kind, history.data)
  const lines = previewLines(projection, kind, copy, locale)

  return (
    <div aria-live="polite" className="routines-cost-preview" data-routine-cost="">
      {lines.map(line => (
        <p className="routines-field-note" key={line}>
          {line}
        </p>
      ))}
      {projection.frequent && (
        <Button
          data-routine-gate=""
          onClick={() => openRoutineChat(source, job?.profile ?? draft.profile, copy.gateInChatPrompt(draft.name || job?.name || '', job?.id ?? null))}
          size="sm"
          type="button"
          variant="secondary"
        >
          <Codicon name="comment-discussion" />
          {copy.gateInChat}
        </Button>
      )}
    </div>
  )
}

/** The preview's sentences, in reading order: checks, what a check does, the pace, then the advice. */
export function previewLines(
  projection: CheckProjection,
  kind: ReturnType<typeof routineCheckKind>,
  copy: RoutineCostCopy,
  locale: string
): string[] {
  const count = (value: number) => formatCount(value, locale)
  const usd = (value: number) => formatUsd(value, locale)
  const lines = [copy.checksNextDay(projection.checks, compactNumber(projection.checks))]

  if (projection.limited && projection.remaining !== null) {
    lines.push(copy.cappedByLimit(count(projection.remaining)))
  }

  if (projection.checks === 0) {
    return lines
  }

  lines.push(
    kind === 'script'
      ? copy.scriptOnly
      : kind === 'gated'
        ? copy.gatedChecks(count(projection.agentRuns.max))
        : copy.eachCheckRunsAgent
  )

  if (projection.cost === 'no-history') {
    lines.push(copy.noHistory)
  } else if (projection.cost === 'unknown') {
    lines.push(copy.costUnknown)
  } else if (projection.cost === 'included') {
    lines.push(copy.included)
  } else if (projection.cost === 'known' && projection.dayCostUsd && projection.modelCalls) {
    const perRun = projection.agentRuns.max ? projection.dayCostUsd.max / projection.agentRuns.max : 0
    const callsPerRun = projection.agentRuns.max ? projection.modelCalls.max / projection.agentRuns.max : 0
    lines.push(copy.pace(count(callsPerRun), usd(perRun)))
    const { max, min } = projection.dayCostUsd
    lines.push(min === max ? copy.dayCost(usd(max)) : copy.dayCostRange(usd(min), usd(max)))
  }

  if (projection.frequent) {
    lines.push(copy.frequentHint)
  }

  return lines
}
