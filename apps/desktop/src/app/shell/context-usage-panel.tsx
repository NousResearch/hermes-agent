import { compactNumber, gaugeTitle, type ModelOptionsResult } from '@hermes/shared'
import { useContext, useMemo } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { useWakingClock } from '@/hooks/use-waking-clock'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import {
  nextAllowanceResetMs,
  type RouteAllowance,
  routeAllowance,
  STALE_NOTE_TICK_MS,
  staleAllowanceNote
} from '@/lib/route-allowance'
import { formatPercentUsed, formatResetsIn } from '@/lib/usage-percent'
import { cn } from '@/lib/utils'
import type { ContextBreakdown, ContextUsageCategory, UsageStats } from '@/types/hermes'

import type { CompactConversationAction } from './hooks/use-compact-conversation'
import type { MemorySnapshotState } from './hooks/use-memory-snapshot'
import { MemorySnapshotSection } from './memory-snapshot-section'
import { StatusbarMenuCloseContext } from './statusbar-controls'

interface ContextUsagePanelProps {
  breakdown: ContextBreakdown | null
  /** Omitted by surfaces that cannot act on the session: numbers only. */
  compact?: CompactConversationAction
  loading: boolean
  /** The chat's memory receipt; omitted by surfaces that cannot open a chat. */
  memory?: { onStartFresh: (sessionId: string) => void; state: MemorySnapshotState }
  /** The focused chat's cached model catalog; its route's plan allowance is drawn from it. */
  routeCatalog?: ModelOptionsResult | null
  usage: UsageStats
}

/** Presentational: the breakdown is fetched by the statusbar (see
 *  `useContextBreakdown`) because the gauge's own label needs it, so the
 *  popover opens with its numbers already in hand. `usage` is the gauge's
 *  merged figure — measured occupancy when the backend has it, the estimate
 *  otherwise — so the header and the bar can never disagree. */
export function ContextUsagePanel({ breakdown, compact, loading, memory, routeCatalog, usage }: ContextUsagePanelProps) {
  const { allowance, nowMs } = useLiveRouteAllowance(routeCatalog)
  const { t } = useI18n()
  const copy = t.shell.statusbar.contextUsagePanel
  const contextMax = usage.context_max ?? 0
  const contextUsed = usage.context_used ?? 0
  const contextPercent = Math.max(0, Math.min(100, Math.round(usage.context_percent ?? 0)))

  const categories = useMemo(
    () =>
      (breakdown?.categories ?? []).map(category => ({
        ...category,
        label: copy.categories[category.id as keyof typeof copy.categories] ?? category.label
      })),
    [breakdown?.categories, copy]
  )

  const segmentTotal = categories.reduce((sum, category) => sum + category.tokens, 0) || contextUsed || 1

  return (
    <div className="flex w-72 flex-col gap-3 p-3 text-[0.75rem]" data-slot="context-usage-panel">
      <div className="flex items-baseline justify-between gap-2">
        <p className="font-medium text-foreground">{copy.title}</p>

        <span className="text-[0.6875rem] text-muted-foreground">
          {copy.tokenSummary(
            `${usage.context_estimated ? '~' : ''}${compactNumber(contextUsed)}`,
            compactNumber(contextMax)
          )}
        </span>
      </div>

      <p className="flex items-center justify-between gap-2 text-[0.6875rem] text-foreground">
        <span>
          {usage.context_estimated ? '~' : ''}
          {copy.percentFull(contextPercent)}
        </span>

        {usage.compressions !== undefined && (
          <span
            className="inline-flex items-center gap-1 text-muted-foreground"
            data-testid="context-panel-compressions"
          >
            <Codicon aria-hidden="true" name="layers" size="0.6875rem" />
            {t.shell.statusbar.compressions(usage.compressions)}
          </span>
        )}
      </p>

      <ContextUsageBar categories={categories} segmentTotal={segmentTotal} />

      <ul className="flex flex-col gap-1.5">
        {categories.map(category => (
          <li className="flex items-center justify-between gap-2" key={category.id}>
            <span className="flex min-w-0 items-center gap-2">
              <span className="size-2 shrink-0 rounded-[2px]" style={{ background: category.color }} />

              <span className="truncate text-muted-foreground">{category.label}</span>
            </span>

            <span className="shrink-0 tabular-nums text-foreground">~{compactNumber(category.tokens)}</span>
          </li>
        ))}
      </ul>

      {loading && !categories.length && <p className="text-[0.6875rem] text-muted-foreground">{copy.loading}</p>}

      {!loading && !categories.length && <p className="text-[0.6875rem] text-muted-foreground">{copy.empty}</p>}

      {compact && <CompactConversationRow compact={compact} />}

      {memory && <MemorySnapshotSection onStartFresh={memory.onStartFresh} state={memory.state} />}

      {allowance && <PlanAllowanceSection allowance={allowance} nowMs={nowMs} />}
    </div>
  )
}

/** The route's allowance as of NOW: read on every render (the panel mounts when the popover opens),
 *  again the moment the earliest shown window resets or a past reading expires while it stays open
 *  (so neither lingers just because the catalog did not change), and every STALE_NOTE_TICK_MS while
 *  a past reading is shown so its age and next try stay current. */
function useLiveRouteAllowance(
  catalog: ModelOptionsResult | null | undefined
): { allowance: RouteAllowance | undefined; nowMs: number } {
  const nowMs = useWakingClock(now => {
    const allowance = routeAllowance(catalog, now)
    const change = nextAllowanceResetMs(allowance)

    return allowance?.state === 'stale' ? Math.min(change ?? Infinity, now + STALE_NOTE_TICK_MS) : change
  }, catalog)

  return { allowance: routeAllowance(catalog, nowMs), nowMs }
}

/** The focused route's plan allowance beside its context: two different meters (this chat's
 *  tokens vs. a share of the subscription every chat draws on), so each keeps its own unit and
 *  the hint says which one a fresh chat resets. */
function PlanAllowanceSection({ allowance, nowMs }: { allowance: RouteAllowance; nowMs: number }) {
  const { t } = useI18n()
  const copy = t.shell.statusbar.contextUsagePanel.allowance

  const words = {
    day: t.modelPicker.today,
    month: t.modelPicker.month,
    top_tier: t.modelPicker.topTier,
    week: t.modelPicker.week
  }

  return (
    <div className="flex flex-col gap-1.5 border-t border-(--ui-stroke-tertiary) pt-2" data-slot="context-allowance">
      <p className="flex items-baseline justify-between gap-2">
        <span className="font-medium text-foreground">{copy.title}</span>
        <span className="truncate text-[0.6875rem] text-muted-foreground">{allowance.provider}</span>
      </p>

      {allowance.state === 'unavailable' ? (
        <p className="text-[0.6875rem] text-muted-foreground" data-testid="context-allowance-unavailable">
          {copy.unavailable}
        </p>
      ) : (
        <ul className="flex flex-col gap-1">
          {allowance.windows.map(window => {
            const resets = formatResetsIn(window.resetsAtMs)

            return (
              <li className="flex items-center justify-between gap-2" key={window.id}>
                <span className="truncate text-muted-foreground">{gaugeTitle({ label: window.id, title: window.title }, words)}</span>

                <span
                  className={cn(
                    'shrink-0 tabular-nums text-foreground',
                    allowance.state === 'stale' && 'text-muted-foreground'
                  )}
                >
                  {copy.used(formatPercentUsed(window.usedFraction))}
                  {resets && <span className="text-muted-foreground"> · {copy.resetsIn(resets)}</span>}
                </span>
              </li>
            )
          })}
        </ul>
      )}

      {allowance.state === 'stale' && <StaleAllowanceNote allowance={allowance} nowMs={nowMs} />}

      <p className="text-[0.6875rem] text-muted-foreground">{copy.freshChat}</p>
    </div>
  )
}

/** Why the numbers above are a past reading: when they were read, and whether the usage endpoint
 *  throttled the refresh or it failed, with the next allowed try. Not an exhausted plan. */
function StaleAllowanceNote({
  allowance,
  nowMs
}: {
  allowance: Extract<RouteAllowance, { state: 'stale' }>
  nowMs: number
}) {
  const { locale, t } = useI18n()

  return (
    <p className="text-[0.6875rem] text-muted-foreground" data-slot="context-allowance-stale">
      {staleAllowanceNote(t.shell.statusbar.contextUsagePanel.allowance, allowance, nowMs, locale)}
    </p>
  )
}

function CompactConversationRow({ compact }: { compact: CompactConversationAction }) {
  const { t } = useI18n()
  const closeMenu = useContext(StatusbarMenuCloseContext)
  const copy = t.shell.statusbar.contextUsagePanel.compact

  return (
    <div className="flex flex-col gap-1.5 border-t border-(--ui-stroke-tertiary) pt-2" data-slot="context-compact">
      <p className="text-[0.6875rem] text-muted-foreground">{compact.busy ? copy.busyHint : copy.hint}</p>

      {compact.pending ? (
        <p
          className="inline-flex items-center gap-1.5 text-[0.6875rem] text-muted-foreground"
          data-testid="context-compact-pending"
        >
          <Loader2 className="size-3 animate-spin" />
          {copy.working}
        </p>
      ) : (
        // Close the dropdown first: left open under the shared confirmation, its
        // modal layer keeps trapping pointer events and the meter cannot reopen.
        <Button
          className="w-full justify-start"
          disabled={compact.busy || compact.unavailable}
          onClick={() => {
            closeMenu()
            compact.onRequest()
          }}
          size="xs"
          type="button"
          variant="ghost"
        >
          <Codicon name="archive" size="0.75rem" />
          {copy.action}
        </Button>
      )}
    </div>
  )
}

/** The statusbar meter's trailing `[bar] N%`, plus a quiet `layers N` once the
 *  live session has compacted — the same glyph the sidebar puts on rows that
 *  came from a compression, so the two read as one idea. Zero stays out of the
 *  meter (every fresh session would carry noise); the panel shows it. */
export function ContextMeterDetail({ bar, compressions }: { bar: string; compressions?: number }) {
  if (!compressions) {
    return bar
  }

  return (
    <span className="inline-flex items-center gap-1.5">
      {bar}
      <span className="inline-flex items-center gap-0.5 tabular-nums" data-testid="context-meter-compressions">
        <Codicon aria-hidden="true" name="layers" size="0.6875rem" />
        {compressions}
      </span>
    </span>
  )
}

function ContextUsageBar({
  categories,
  segmentTotal
}: {
  categories: readonly ContextUsageCategory[]
  segmentTotal: number
}) {
  return (
    <div
      className={cn(
        'flex h-1.5 overflow-hidden rounded-full',
        categories.length ? 'bg-(--ui-stroke-tertiary)' : 'dither bg-(--ui-bg-elevated)'
      )}
      data-slot="context-usage-bar"
    >
      {categories.map(category => (
        <span
          className="h-full min-w-px"
          key={category.id}
          style={{
            background: category.color,
            width: `${(category.tokens / segmentTotal) * 100}%`
          }}
        />
      ))}
    </div>
  )
}
