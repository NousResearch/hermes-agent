import { useStore } from '@nanostores/react'
import { type ReactNode, useCallback, useEffect, useMemo, useSyncExternalStore } from 'react'
import { useNavigate } from 'react-router'

import { blurComposerInput } from '@/app/chat/composer/focus'
import { useComposerSurfaceId } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { AGENTS_ROUTE } from '@/app/routes'
import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import { BillingBanner } from '@/components/billing-banner'
import { composerDockCard } from '@/components/chat/composer-dock'
import { StatusSection } from '@/components/chat/status-section'
import { FreeTierNoticeStrip, useFreeTierNoticeOwner } from '@/components/free-tier/notice-strip'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { SharedMetricsConsentStrip } from '@/components/shared-metrics/consent-strip'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useContributions } from '@/contrib'
import { ContribBoundary, ContribRender } from '@/contrib/react/boundary'
import type { Contribution } from '@/contrib/types'
import { type Translations, useI18n } from '@/i18n'
import {
  COMPOSER_STATUS_AREA,
  type ComposerStatusContribution,
  type ComposerStatusProps
} from '@/lib/composer-status-area'
import { todoTree } from '@/lib/todos'
import { useSessionSlice, useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $billingBlock } from '@/store/billing-block'
import {
  $statusItemsBySession,
  type ComposerStatusItem,
  dismissBackgroundProcess,
  groupStatusItems,
  refreshBackgroundProcesses,
  type StatusGroup,
  stopBackgroundProcess
} from '@/store/composer-status'
import { $freeTierRoute, $freeTierStatus, freeTierStripPending } from '@/store/free-tier'
import { $interfaceMode, shownInMode, type Tiered } from '@/store/interface-mode'
import { $previewStatusBySession, dismissPreviewArtifact } from '@/store/preview-status'
import { $sessionControlBySession, refreshSessionControl } from '@/store/session-control'
import { $sharedMetricsConsent, sharedMetricsOfferPending } from '@/store/shared-metrics'
import { $threadScrolledUpBySession } from '@/store/thread-scroll'
import { $retainedTodosBySession } from '@/store/todos'
import { openSessionInNewWindow } from '@/store/windows'

import { PreviewStatusRow } from './preview-row'
import { SessionControlSections } from './session-control'
import { useSessionValue } from './session-control-utils'
import { StatusItemRow } from './status-row'
import { SubagentSection } from './subagent-section'
import { useSubagentSnapshot } from './use-subagent-snapshot'

// Slow safety-net poll for silent exits (processes without notify_on_complete
// emit no event when they die). Only armed while a running row is on screen.
const BACKGROUND_POLL_MS = 5_000

// A localhost/loopback preview is only meaningful while its dev server is up, so
// we tie it to a live background process rather than persisting dismissals or
// letting dead URLs pile up. File previews (a real on-disk artifact) stand alone.
const isLocalhostPreview = (target: string): boolean => /\b(?:localhost|127\.0\.0\.1|0\.0\.0\.0)\b/i.test(target)

// Real codicons per group (no sparkles): a checklist for todos, the agent glyph
// for subagents, a background process glyph for background tasks.
const GROUP_ICON: Record<StatusGroup['type'], string> = {
  goal: 'target',
  todo: 'checklist',
  subagent: 'agent',
  background: 'server-process'
}

// Goals and todos are the plan the user is following; subagents and background
// processes are how Hermes is executing it. Simple mode shows the plan only.
const GROUP_TIER: Record<StatusGroup['type'], Tiered> = {
  goal: {},
  todo: {},
  subagent: { tier: 'advanced' },
  background: { tier: 'advanced' }
}

const groupLabel = (group: StatusGroup, s: Translations['statusStack']) => {
  if (group.type === 'goal') {
    const status = group.items[0]?.goalStatus

    return status === 'paused'
      ? s.goalPaused
      : status === 'waiting'
        ? s.goalWaiting
        : status === 'done'
          ? s.goalDone
          : s.goalActive
  }

  if (group.type === 'todo') {
    return s.todos(group.items.filter(i => i.todoStatus === 'completed').length, group.items.length)
  }

  return group.type === 'subagent' ? s.subagents(group.items.length) : s.background(group.items.length)
}

const hasRunningTodo = (group: StatusGroup) =>
  group.type === 'todo' && group.items.some(item => item.todoStatus === 'in_progress' && item.state === 'running')

// Plugin sections. One hook call regardless of
// how many plugins contribute: every store is subscribed together and the
// snapshot is the joined labels, a primitive React can compare cheaply.
const SEP = '\u0000'
const statusData = (c: Contribution) => c.data as ComposerStatusContribution | undefined

function safeLabel(c: Contribution, session: ComposerStatusProps): string {
  try {
    const v = statusData(c)?.store?.getSnapshot?.(session)

    return typeof v === 'string' ? v.replaceAll(SEP, ' ') : ''
  } catch {
    return ''
  }
}

function usePluginStatusSections(
  session: ComposerStatusProps
): { contribution: Contribution; label: string }[] {
  const contributions = useContributions(COMPOSER_STATUS_AREA)

  const subscribe = useCallback(
    (onChange: () => void) => {
      const offs = contributions.map(c => {
        try {
          return statusData(c)?.store?.subscribe?.(onChange)
        } catch {
          return undefined
        }
      })

      return () => offs.forEach(off => typeof off === 'function' && off())
    },
    [contributions]
  )

  const { sessionId, storedSessionId } = session

  const getSnapshot = useCallback(
    () => contributions.map(c => safeLabel(c, { sessionId, storedSessionId })).join(SEP),
    [contributions, sessionId, storedSessionId]
  )

  const joined = useSyncExternalStore(subscribe, getSnapshot, getSnapshot)

  return useMemo(() => {
    const labels = joined.split(SEP)

    return contributions
      .map((contribution, i) => ({ contribution, label: labels[i] ?? '' }))
      .filter(entry => entry.label && typeof statusData(entry.contribution)?.render === 'function')
  }, [contributions, joined])
}

function PluginStatusBody({
  id,
  render,
  sessionId,
  storedSessionId
}: ComposerStatusProps & { id: string; render: ComposerStatusContribution['render'] }) {
  const renderRows = useMemo(
    () => () => render({ sessionId, storedSessionId }),
    [render, sessionId, storedSessionId]
  )

  return (
    <ContribBoundary id={id}>
      <ContribRender render={renderRows} />
    </ContribBoundary>
  )
}

interface ComposerStatusStackProps {
  onSubmit?: (value: string, options?: SubmitTextOptions) => Promise<boolean> | boolean
  /** The queue, built by the composer (it owns the queue's callbacks). */
  queue: ReactNode
  sessionId: null | string
}

/**
 * The status "sink" above the composer: one card (the queue's chrome) holding
 * every session-scoped status — subagents, background tasks, queue — grouped by
 * type and separated by light dividers. Collapses to nothing when empty.
 */
export function ComposerStatusStack({ onSubmit, queue, sessionId }: ComposerStatusStackProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const storedSessionId = useStore(useSessionView().$storedId)
  const interfaceMode = useStore($interfaceMode)
  const shown = useMemo(() => shownInMode(interfaceMode), [interfaceMode])
  // Hydrate always (delegate cards and session dots read the same store after
  // a reload); keep POLLING only while the subagent group is on the shelf.
  useSubagentSnapshot(sessionId, shown(GROUP_TIER.subagent))
  // Subscribe to THIS session's slice only. Both maps churn on other
  // sessions' activity (subagent ticks, background polls, preview updates in
  // any tile); a whole-map `useStore` re-rendered every mounted stack — one
  // per open tile — on all of it. The per-key arrays are referentially stable
  // across unrelated writes, so the slice hook bails out unless OUR session's
  // items actually changed.
  const items = useSessionSlice($statusItemsBySession, sessionId)
  const retainedTodos = useSessionSlice($retainedTodosBySession, sessionId)
  const busy = useStore(useSessionView().$busy)
  const previews = useSessionSlice($previewStatusBySession, sessionId)
  const controlEntry = useSessionValue($sessionControlBySession, sessionId)

  // The current surface owns the durable id; never resolve through the focused tile.
  const pluginSession = useMemo<ComposerStatusProps>(
    () => ({ sessionId, storedSessionId: storedSessionId ?? sessionId }),
    [sessionId, storedSessionId]
  )

  const pluginSections = usePluginStatusSections(pluginSession)

  const surfaceId = useComposerSurfaceId()
  const scrollSessionId = sessionId ?? surfaceId

  const scrolledUp = useStoreSelector($threadScrolledUpBySession, map =>
    Boolean(scrollSessionId && map[scrollSessionId])
  )

  const billing = useStore($billingBlock)
  const freeTierStatus = useStore($freeTierStatus)
  const freeTierRoute = useStore($freeTierRoute)
  // One claimed owner across every mounted composer, so a split view shows the
  // notice once — and a non-owning stack adds no empty row to its card.
  const ownsFreeTierNotice = useFreeTierNoticeOwner()
  const freeTierNotice = ownsFreeTierNotice && freeTierStripPending(freeTierStatus, freeTierRoute)
  // Same single owner, one offer at a time: the metrics question waits for the free-tier notice.
  const sharedMetricsConsent = useStore($sharedMetricsConsent)
  const sharedMetricsOffer = ownsFreeTierNotice && !freeTierNotice && sharedMetricsOfferPending(sharedMetricsConsent)

  const isStructuredSupported = controlEntry?.capability === 'supported'

  // Every group, before the shelf decides what to SHOW: whether a dev server is
  // running is a fact about the session (it keeps its localhost preview chip
  // alive) even when Simple keeps the background group itself off screen.
  const allGroups = useMemo(() => groupStatusItems(items), [items])

  const hasRunningBackground = allGroups.some(g => g.type === 'background' && g.items.some(i => i.state === 'running'))

  const groups = useMemo(
    () => allGroups.filter(group => shown(GROUP_TIER[group.type]) && (group.type !== 'goal' || !isStructuredSupported)),
    [allGroups, isStructuredSupported, shown]
  )

  // Seed from the registry on session open; event-driven refreshes (terminal /
  // process tool completions) live in use-message-stream. This must NOT reset
  // the gone-polling latch: a mount/remount is not proof of a fresh runtime
  // binding (a boot-restored tile can remount repeatedly while still bound to
  // a dead runtime id), so clearing it here re-arms an endless 4001 storm
  // against that id. The latch is reset at the actual rebind seams instead —
  // gateway reconnect and runtime re-mint (see resetBackgroundPollingGuard
  // call sites in use-gateway-boot.ts and store/gateway.ts).
  useEffect(() => {
    if (sessionId) {
      void refreshBackgroundProcesses(sessionId)
      void refreshSessionControl(sessionId)
    }
  }, [sessionId])

  // Drop localhost previews once no dev server is left running — that's what made
  // dead `localhost:5174` chips stick around. On-disk file previews are kept.
  const visiblePreviews = previews.filter(item => hasRunningBackground || !isLocalhostPreview(item.target))

  // Keep-alive keeps every ever-active tab mounted, so without this gate each
  // background tile's safety-net poll fires every 5s — N sessions means N
  // gateway round-trips plus shared-map churn forever. Hidden tabs skip the
  // poll (event-driven refreshes in use-message-stream still land through the
  // store) and resume it on reveal via `paneVisible` in the dep array.
  const paneVisible = usePaneVisible()

  useEffect(() => {
    if (!sessionId || !hasRunningBackground || !paneVisible) {
      return
    }

    const timer = setInterval(() => {
      if (document.visibilityState === 'visible') {
        void refreshBackgroundProcesses(sessionId)
      }
    }, BACKGROUND_POLL_MS)

    return () => clearInterval(timer)
  }, [hasRunningBackground, sessionId, paneVisible])

  const openAgents = () => navigate(AGENTS_ROUTE)

  const openSubagent = (item: ComposerStatusItem) =>
    item.sessionId
      ? void openSessionInNewWindow(item.sessionId, { watch: true, parentSessionId: storedSessionId ?? sessionId })
      : openAgents()

  const previewRows =
    visiblePreviews.length > 0 && sessionId
      ? visiblePreviews.map(item => (
          <PreviewStatusRow
            item={item}
            key={item.id}
            onDismiss={id => dismissPreviewArtifact(sessionId, id, storedSessionId ?? sessionId)}
          />
        ))
      : []

  const sections: { key: string; node: ReactNode }[] = []

  // Billing wall sits at the very top of the stack — it's the most important
  // thing above the composer when the account is out of credits. Rendered here
  // (not as a composer-disable) so slash commands stay usable.
  if (billing && sessionId && billing.sessionId === sessionId) {
    sections.push({ key: 'billing', node: <BillingBanner sessionId={sessionId} /> })
  }

  // Below the billing wall (a blocker outranks an offer), above everything the
  // session itself is doing. The strip retires itself the moment any of its
  // actions acks the notice.
  if (freeTierNotice) {
    sections.push({ key: 'free-tier', node: <FreeTierNoticeStrip /> })
  }

  if (sharedMetricsOffer) {
    sections.push({ key: 'shared-metrics', node: <SharedMetricsConsentStrip /> })
  }

  const hasControlContent = Boolean(
    controlEntry &&
    (controlEntry.error ||
      controlEntry.snapshot?.goal ||
      controlEntry.snapshot?.loop ||
      controlEntry.snapshot?.heartbeat)
  )

  if (sessionId && controlEntry && hasControlContent) {
    sections.push({
      key: 'session-control',
      node: <SessionControlSections entry={controlEntry} onSubmit={onSubmit} sessionId={sessionId} />
    })
  }

  for (const group of groups) {
    if (group.type === 'subagent' && sessionId) {
      sections.push({ key: group.type, node: <SubagentSection key={sessionId} sessionId={sessionId} /> })

      continue
    }

    sections.push({
      key: group.type,
      node: (
        <StatusSection
          accessory={
            group.type === 'subagent' ? (
              <Tip label={<TipKeybindLabel actionId="nav.agents" text={t.statusStack.agents} />}>
                <Button
                  className="text-muted-foreground/75 hover:text-foreground/90"
                  onClick={openAgents}
                  size="micro"
                  type="button"
                  variant="text"
                >
                  {t.statusStack.agents}
                </Button>
              </Tip>
            ) : undefined
          }
          collapsedIndicator={
            hasRunningTodo(group) ? (
              <GlyphSpinner
                ariaLabel={t.statusStack.running}
                className="text-[0.8rem] leading-none text-muted-foreground/80"
                spinner="braille"
              />
            ) : undefined
          }
          defaultCollapsed={group.type !== 'todo'}
          icon={<Codicon className="text-muted-foreground/70" name={GROUP_ICON[group.type]} size="0.8rem" />}
          label={groupLabel(group, t.statusStack)}
        >
          {group.items.map(item => (
            <StatusItemRow
              item={item}
              key={item.id}
              onDismiss={sessionId ? id => dismissBackgroundProcess(sessionId, id) : undefined}
              onOpen={() => openSubagent(item)}
              onStop={sessionId ? id => void stopBackgroundProcess(sessionId, id) : undefined}
            />
          ))}
        </StatusSection>
      )
    })
  }

  // Plugin work sits after the agent's own
  // groups (background processes) and before the review-only todo snapshot.
  for (const { contribution, label } of pluginSections) {
    const data = statusData(contribution)!

    sections.push({
      key: `plugin:${contribution.id}`,
      node: (
        <StatusSection
          defaultCollapsed={data.defaultCollapsed ?? true}
          icon={<Codicon className="text-muted-foreground/70" name={data.icon || 'extensions'} size="0.8rem" />}
          label={label}
        >
          <PluginStatusBody id={contribution.id} render={data.render} {...pluginSession} />
        </StatusSection>
      )
    })
  }

  // A settled snapshot is reviewable but never re-enters the live progress
  // feed. Only show this disclosure once the live Todo section has retired.
  if (!busy && retainedTodos.length > 0 && !groups.some(group => group.type === 'todo')) {
    const done = retainedTodos.filter(todo => todo.status === 'completed').length
    sections.push({
      key: 'retained-todo',
      node: (
        <StatusSection
          defaultCollapsed
          icon={<Codicon className="text-muted-foreground/70" name="checklist" size="0.8rem" />}
          label={t.statusStack.previousTodos(done, retainedTodos.length)}
        >
          {todoTree(retainedTodos).map(([todo, depth]) => (
            <StatusItemRow
              historical
              item={{
                depth,
                id: `retained-todo:${todo.id}`,
                state: 'done',
                title: todo.content,
                todoStatus: todo.status,
                type: 'todo'
              }}
              key={todo.id}
            />
          ))}
        </StatusSection>
      )
    })
  }

  if (queue) {
    sections.push({ key: 'queue', node: queue })
  }

  // Artifact links stay visible at the bottom, nearest the composer, even when
  // the queue or background group expands.
  if (previewRows.length > 0) {
    sections.push({ key: 'preview', node: <div className="status-artifacts">{previewRows}</div> })
  }

  // Micro actions are the TOP-MOST thing in the whole overlay lane — above the
  // status card, above the billing wall, above everything. They're the only
  // rows up here you press instead of read, so nothing may ever stack on top
  // of them. Rendered outside the card (below) so the pills float.
  const visible = sections.length > 0

  // No height to publish: the stack is an in-flow child of the composer dock,
  // so the dock's own measurement (--composer-measured-height) already covers
  // it and the thread clears both with one number.

  if (!visible) {
    return null
  }

  return (
    <div
      // In flow in the dock column, directly above the composer. The dock is
      // bottom-anchored, so this grows upward over the thread without needing
      // to be positioned — and it shares the dock's left edge for free.
      className="flex max-h-[40vh] min-h-0 flex-col overflow-hidden"
      data-slot="composer-status-stack"
      onPointerDownCapture={() => blurComposerInput()}
    >
      {/* The card paints the shared --composer-fill (rest / scrolled / focused
          all match the composer surface by construction); on scroll we only
          ghost the CONTENT — element opacity on the card would kill the blur.
          Rounded top, square bottom; the bottom border is TRANSPARENT — the
          composer surface's visible top border (which sits at a higher z) is the
          single shared seam, so the two read as one fused capsule. */}
      {sections.length > 0 && (
        <div
          className={cn(
            composerDockCard('top'),
            // Inset (mx-2) so the stack reads slightly narrower than the composer
            // surface below it — the original look.
            'mx-2 flex min-h-0 max-h-[inherit] shrink flex-col overflow-hidden rounded-b-none border-b border-b-transparent'
          )}
        >
          <div className="min-h-0 overflow-y-auto overscroll-y-contain" data-slot="status-stack-scroll">
            <div
              className={cn(
                'transition-opacity duration-200 ease-out',
                scrolledUp
                  ? 'opacity-30 group-hover/composer-dock:opacity-100 group-focus-within/composer-dock:opacity-100'
                  : 'opacity-100'
              )}
              data-slot="status-stack-content"
            >
              {sections.map(section => (
                <div data-slot="status-stack-section" key={section.key}>
                  {section.node}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
