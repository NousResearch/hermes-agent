import { useStore } from '@nanostores/react'
import { type ReactNode, useState } from 'react'

import { SubagentRow } from '@/app/agents'
import { stopPendingText } from '@/components/assistant-ui/tool/delegate-model'
import { StopReceiptBlock } from '@/components/assistant-ui/tool/stop-receipt'
import { ActivityTimerText } from '@/components/chat/activity-timer-text'
import { StatusRow } from '@/components/chat/status-row'
import { StatusSection } from '@/components/chat/status-section'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { OverflowTip } from '@/components/ui/tooltip'
import { useViewedInterval } from '@/hooks/use-viewed-interval'
import { useI18n } from '@/i18n'
import { useSessionSlice } from '@/lib/use-session-slice'
import { $interfaceMode } from '@/store/interface-mode'
import type { SubagentPopoverTask } from '@/store/session-subagent-summary'
import { $subagentsBySession, isSubagentStillRunning, type SubagentProgress } from '@/store/subagents'

import { SubagentControls } from './subagent-controls'
import { SubagentTranscript } from './subagent-transcript'
import { useSessionWorktrees } from './use-session-worktrees'

interface SubagentSectionProps {
  defaultCollapsed?: boolean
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

function seedRowModels(
  sessionId: null | string,
  seedCount: number,
  seedTasks: readonly SubagentPopoverTask[]
): SeedRowModel[] {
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
  defaultCollapsed?: boolean
  durableId: null | string
  runtimeBelongsToRoute: boolean
  seeded: boolean
  sessionId: null | string
  summary?: { activeCount: number; tasks: readonly SubagentPopoverTask[] }
}

/** The shelf's subagent group for the routed chat: live rows when the runtime
 *  is bound, otherwise the stored summary's roster rows paint at 0ms. */
export function SeededSubagentSection({
  defaultCollapsed,
  durableId,
  runtimeBelongsToRoute,
  seeded,
  sessionId,
  summary
}: SeededSubagentSectionProps) {
  return (
    <SubagentSection
      defaultCollapsed={defaultCollapsed}
      key={(runtimeBelongsToRoute ? sessionId : null) ?? durableId ?? 'subagents'}
      seedCount={seeded ? (summary?.activeCount ?? 0) : 0}
      seedTasks={seeded ? (summary?.tasks ?? []) : []}
      sessionId={runtimeBelongsToRoute ? sessionId : null}
    />
  )
}

function ElapsedSince({ startedAt }: { startedAt: number }) {
  const [nowMs, setNowMs] = useState(Date.now)
  useViewedInterval(() => setNowMs(Date.now()), 1000, true)

  return (
    <ActivityTimerText
      className="shrink-0 text-[0.65rem]"
      seconds={Math.max(0, Math.floor((nowMs - startedAt) / 1000))}
    />
  )
}

/** The stopping / overdue label reads the clock itself: an unchanged roster never re-renders the section. */
function StopPendingLine({ stopRequestedAt }: { stopRequestedAt: number }) {
  const { t } = useI18n()
  const [nowMs, setNowMs] = useState(Date.now)
  useViewedInterval(() => setNowMs(Date.now()), 1000, true)

  return <>{stopPendingText(stopRequestedAt, nowMs, t.agents)}</>
}

function LiveSubagentDetailRow({ detail }: { detail: SubagentProgress }) {
  const [nowMs, setNowMs] = useState(Date.now)
  useViewedInterval(() => setNowMs(Date.now()), 1000, true)

  return <SubagentRow node={{ ...detail, children: [] }} nowMs={nowMs} />
}

/** A composer-local roster: never borrow the global Agents panel's scope. */
export function SubagentSection({ defaultCollapsed, seedCount = 0, seedTasks = [], sessionId }: SubagentSectionProps) {
  const { t } = useI18n()
  const items = useSessionSlice($subagentsBySession, sessionId)
  // The branch each child works on, from the conversation's checkout record (`session.worktrees`).
  // Polled here too: the coding row (and its chip) is hidden while the chat's own folder is no checkout.
  const worktrees = useSessionWorktrees(sessionId)
  const live = items.filter(isSubagentStillRunning)
  const seeds = live.length === 0 && seedCount > 0 ? seedRowModels(sessionId, seedCount, seedTasks) : []
  const [selected, setSelected] = useState<string | null>(null)
  const [drafts, setDrafts] = useState<Record<string, string>>({})
  const hasLive = live.length > 0
  const count = hasLive ? live.length : seedCount
  // Simple mode hides the transcript's delegate card, so a settled stopped child's receipt (and the way to its
  // recorded calls) stays here, beside the siblings still running.
  const simple = useStore($interfaceMode) === 'simple'
  const stopped = simple ? items.filter(item => !isSubagentStillRunning(item) && item.stopReceipt) : []

  if (count === 0 && stopped.length === 0) {
    return null
  }

  const branchOf = (id: string) => worktrees.findLast(row => row.subagent_id === id && row.branch)?.branch

  const presentRow = (model: {
    branch?: string
    expanded?: boolean
    goal: string
    id: string
    line: ReactNode
    onActivate?: () => void
    startedAt?: number
    status: 'queued' | 'running'
  }) => (
    <StatusRow
      expanded={model.expanded}
      key={model.id}
      leading={
        <GlyphSpinner
          ariaLabel={model.status === 'queued' ? t.agents.queued : t.agents.running}
          className="text-(--ui-purple)"
          spinner="braille"
        />
      }
      onActivate={model.onActivate}
      trailing={
        model.branch === undefined && model.startedAt === undefined ? undefined : (
          <>
            {model.branch && (
              <span
                className="max-w-32 shrink truncate text-[0.65rem] text-(--ui-text-tertiary)"
                data-slot="composer-subagent-branch"
              >
                {model.branch}
              </span>
            )}
            {model.startedAt !== undefined && <ElapsedSince startedAt={model.startedAt} />}
          </>
        )
      }
      trailingVisible
    >
      <span className="min-w-0 flex-1">
        <OverflowTip label={model.goal}>
          <span className="block truncate text-xs text-(--ui-text-primary)">{model.goal}</span>
        </OverflowTip>
        <span className="block truncate text-[0.68rem] text-(--ui-text-tertiary)">{model.line}</span>
      </span>
    </StatusRow>
  )

  const row = (item: SubagentProgress) =>
    presentRow({
      branch: branchOf(item.id) ?? undefined,
      expanded: selected === item.id,
      goal: item.goal,
      id: item.id,
      // A stop the worker has not honoured yet outranks its last activity: that activity is what it is stuck in.
      line: item.stopRequestedAt ? (
        <StopPendingLine stopRequestedAt={item.stopRequestedAt} />
      ) : (
        item.stream.at(-1)?.text || (item.status === 'queued' ? t.agents.queued : t.agents.waitingActivity)
      ),
      onActivate: () => setSelected(selected === item.id ? null : item.id),
      startedAt: item.startedAt,
      status: item.status === 'queued' ? 'queued' : 'running'
    })

  // No onActivate: a seed has no live control surface or transcript to open,
  // and opening one would query a runtime id this stack does not own yet.
  const seedRow = (seed: SeedRowModel) =>
    presentRow({
      goal: seed.goal || t.statusStack.subagent,
      id: seed.id,
      line: seed.status === 'queued' ? t.agents.queued : t.agents.waitingActivity,
      startedAt: seed.startedAt > 0 ? seed.startedAt : undefined,
      status: seed.status
    })

  const detail = live.find(item => item.id === selected)

  return (
    <div className="composer-no-drag min-w-0" data-slot="composer-subagents">
      <StatusSection
        collapsedIndicator={
          <GlyphSpinner
            ariaLabel={
              live.some(item => item.status === 'running') || seeds.length > 0 ? t.agents.running : t.agents.queued
            }
            className="text-(--ui-purple)"
            spinner="braille"
          />
        }
        defaultCollapsed={defaultCollapsed}
        icon={<Codicon className="text-(--ui-purple)" name="agent" size="0.8rem" />}
        label={t.statusStack.subagents(count)}
      >
        <div className="max-h-[25vh] overflow-y-auto overscroll-y-auto">
          {hasLive ? live.map(row) : seeds.map(seedRow)}
          {stopped.map(item => (
            <div className="px-2 py-1" data-slot="composer-subagent-stopped" key={item.id}>
              <OverflowTip label={item.goal}>
                <span className="block truncate text-xs text-(--ui-text-primary)">{item.goal}</span>
              </OverflowTip>
              <StopReceiptBlock child={item} />
            </div>
          ))}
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
            <LiveSubagentDetailRow detail={detail} />
            <SubagentTranscript key={`tail:${sessionId}:${detail.id}`} sessionId={sessionId} subagentId={detail.id} />
          </div>
        )}
      </StatusSection>
    </div>
  )
}
