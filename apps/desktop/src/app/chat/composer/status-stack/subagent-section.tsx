import { useState } from 'react'

import { SubagentRow } from '@/app/agents'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { OverflowTip } from '@/components/ui/tooltip'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { useI18n } from '@/i18n'
import { useSessionSlice } from '@/lib/use-session-slice'
import type { SubagentPopoverTask } from '@/store/session-subagent-summary'
import { $subagentsBySession, type SubagentProgress } from '@/store/subagents'

import { SubagentControls } from './subagent-controls'
import { SubagentTranscript } from './subagent-transcript'

interface SubagentSectionProps {
  sessionId: null | string
  /** Durable roster count for the STORED conversation, used while the live
   *  runtime slice is still empty after a session switch. */
  seedCount?: number
  /** Live roster tasks from `$sessionSubagentSummaryById` for the same gap. */
  seedTasks?: readonly SubagentPopoverTask[]
}

interface SeedRowModel {
  goal: string
  id: string
  startedAt: number
  status: 'queued' | 'running'
}

function seedRowModels(sessionId: null | string, seedCount: number, seedTasks: readonly SubagentPopoverTask[]): SeedRowModel[] {
  const models: SeedRowModel[] = seedTasks.slice(0, seedCount).map(task => ({
    goal: task.goal,
    id: `roster-subagent:${task.id}`,
    startedAt: task.startedAt,
    status: task.status === 'queued' ? 'queued' : 'running'
  }))

  for (let index = models.length; index < seedCount; index += 1) {
    models.push({
      goal: '',
      id: `roster-subagent:${sessionId ?? 'stored'}:${index}`,
      startedAt: 0,
      status: 'running'
    })
  }

  return models
}

interface SeededSubagentSectionProps {
  durableId: null | string
  runtimeBelongsToRoute: boolean
  seeded: boolean
  sessionId: null | string
  summary?: { activeCount: number; tasks: readonly SubagentPopoverTask[] }
}

/** The shelf's subagent group for the routed chat: live rows when the runtime
 *  is bound, otherwise the stored summary's roster rows paint at 0ms. */
export function SeededSubagentSection({
  durableId,
  runtimeBelongsToRoute,
  seeded,
  sessionId,
  summary
}: SeededSubagentSectionProps) {
  return (
    <SubagentSection
      key={(runtimeBelongsToRoute ? sessionId : null) ?? durableId ?? 'subagents'}
      seedCount={seeded ? (summary?.activeCount ?? 0) : 0}
      seedTasks={seeded ? (summary?.tasks ?? []) : []}
      sessionId={runtimeBelongsToRoute ? sessionId : null}
    />
  )
}

/** A composer-local roster: never borrow the global Agents panel's scope. */
export function SubagentSection({ seedCount = 0, seedTasks = [], sessionId }: SubagentSectionProps) {
  const { t } = useI18n()
  const items = useSessionSlice($subagentsBySession, sessionId)
  const live = items.filter(item => item.status === 'running' || item.status === 'queued')
  const seeds = live.length === 0 && seedCount > 0 ? seedRowModels(sessionId, seedCount, seedTasks) : []
  const [nowMs, setNowMs] = useState(Date.now)
  const [selected, setSelected] = useState<string | null>(null)
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const hasLive = live.length > 0
  const count = hasLive ? live.length : seedCount

  // Seeds are display-only stand-ins; only the live slice needs its timer.
  useViewedInterval(() => setNowMs(Date.now()), 1000, hasLive)

  if (count === 0) {
    return null
  }

  const row = (item: SubagentProgress) => (
    <StatusRow
      expanded={selected === item.id}
      key={item.id}
      leading={
        <GlyphSpinner
          ariaLabel={item.status === 'queued' ? t.agents.queued : t.agents.running}
          className="text-(--ui-purple)"
          spinner="braille"
        />
      }
      onActivate={() => setSelected(selected === item.id ? null : item.id)}
      trailing={
        <ActivityTimerText
          className="shrink-0 text-[0.65rem]"
          seconds={Math.max(0, Math.floor((nowMs - item.startedAt) / 1000))}
        />
      }
      trailingVisible
    >
      <span className="min-w-0 flex-1">
        <OverflowTip label={item.goal}>
          <span className="block truncate text-xs text-(--ui-text-primary)">{item.goal}</span>
        </OverflowTip>
        <span className="block truncate text-[0.68rem] text-(--ui-text-tertiary)">
          {item.stream.at(-1)?.text || (item.status === 'queued' ? t.agents.queued : t.agents.waitingActivity)}
        </span>
      </span>
    </StatusRow>
  )

  // No onActivate: a seed has no live control surface or transcript to open,
  // and opening one would query a runtime id this stack does not own yet.
  const seedRow = (seed: SeedRowModel) => {
    const label = seed.goal || t.statusStack.subagent

    return (
      <StatusRow
        key={seed.id}
        leading={
          <GlyphSpinner
            ariaLabel={seed.status === 'queued' ? t.agents.queued : t.agents.running}
            className="text-(--ui-purple)"
            spinner="braille"
          />
        }
        trailing={
          seed.startedAt > 0 ? (
            <ActivityTimerText
              className="shrink-0 text-[0.65rem]"
              seconds={Math.max(0, Math.floor((nowMs - seed.startedAt) / 1000))}
            />
          ) : undefined
        }
        trailingVisible
      >
        <span className="min-w-0 flex-1">
          <OverflowTip label={label}>
            <span className="block truncate text-xs text-(--ui-text-primary)">{label}</span>
          </OverflowTip>
          <span className="block truncate text-[0.68rem] text-(--ui-text-tertiary)">
            {seed.status === 'queued' ? t.agents.queued : t.agents.waitingActivity}
          </span>
        </span>
      </StatusRow>
    )
  }

  const detail = live.find(item => item.id === selected)

  return (
    <div className="composer-no-drag min-w-0" data-slot="composer-subagents">
      <StatusSection
        collapsedIndicator={
          <GlyphSpinner
            ariaLabel={live.some(item => item.status === 'running') || seeds.length > 0 ? t.agents.running : t.agents.queued}
            className="text-(--ui-purple)"
            spinner="braille"
          />
        }
        icon={<Codicon className="text-(--ui-purple)" name="agent" size="0.8rem" />}
        label={t.statusStack.subagents(count)}
      >
        <div className="max-h-[25vh] overflow-y-auto overscroll-y-auto">
          {hasLive ? live.map(row) : seeds.map(seedRow)}
        </div>
        {detail && sessionId && (
          <div
            className="status-subagent-detail max-h-[25vh] overflow-y-auto overscroll-y-auto pr-3 py-2"
            data-slot="composer-subagent-detail"
          >
            <SubagentControls
              key={`${sessionId}:${detail.id}`}
              sessionId={sessionId}
              setText={text => setDrafts(previous => ({ ...previous, [detail.id]: text }))}
              subagentId={detail.id}
              text={drafts[detail.id] ?? ''}
            />
            <SubagentRow node={{ ...detail, children: [] }} nowMs={nowMs} />
            <SubagentTranscript key={`tail:${sessionId}:${detail.id}`} sessionId={sessionId} subagentId={detail.id} />
          </div>
        )}
      </StatusSection>
    </div>
  )
}
