import { useStore } from '@nanostores/react'
import { AnimatePresence, motion, type Transition } from 'motion/react'
import { type ReactNode, useEffect, useMemo, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { blurComposerInput } from '@/app/chat/composer/focus'
import { useComposerSurfaceId } from '@/app/chat/composer/scope'
import { useSessionView } from '@/app/chat/session-view'
import { AGENTS_ROUTE } from '@/app/routes'
import type { SubmitTextOptions } from '@/app/session/hooks/use-prompt-actions/utils'
import { BillingBanner } from '@/components/billing-banner'
import { composerDockCard } from '@/components/chat/composer-dock'
import { StatusSection } from '@/components/chat/status-section'
import { FreeTierNoticeStrip, useFreeTierNoticeOwner } from '@/components/free-tier/notice-strip'
import { SharedMetricsConsentStrip, useSharedMetricsStripShown } from '@/components/shared-metrics/consent-strip'
import { Codicon } from '@/components/ui/codicon'
import { GlyphSpinner } from '@/components/ui/glyph-spinner'
import { type Translations, useI18n } from '@/i18n'
import { todoTree } from '@/lib/todos'
import { useSessionSlice, useStoreSelector } from '@/lib/use-session-slice'
import { cn } from '@/lib/utils'
import { $billingBlock } from '@/store/billing-block'
import {
  type ComposerStatusItem,
  dismissBackgroundProcess,
  groupStatusItems,
  type StatusGroup,
  stopBackgroundProcess
} from '@/store/composer-status'
import { $freeTierRoute, $freeTierStatus, freeTierStripPending } from '@/store/free-tier'
import { $interfaceMode, shownInMode, type Tiered } from '@/store/interface-mode'
import { $previewStatusBySession, dismissPreviewArtifact } from '@/store/preview-status'
import { $sessionControlBySession, refreshSessionControl } from '@/store/session-control'
import { $sessionSubagentSummaryById } from '@/store/session-subagent-summary'
import { usePortalShell } from '@/store/shell-variant'
import { $threadScrolledUpBySession } from '@/store/thread-scroll'
import { $retainedTodosBySession } from '@/store/todos'
import { openSessionInNewWindow } from '@/store/windows'

import { useAnimationsDisabled } from '../portal/portal-placeholder'

import { buildVisibleGroups, durableStatusTarget, useDurableStatusItems } from './durable-status'
import { GoalBriefingsSection, useGoalBriefings } from './goal-briefings-section'
import { PreviewStatusRow } from './preview-row'
import { goalsWithOtherChats } from './related-chats'
import { RelatedChatsLoadFailed, RelatedChatsSection, useRelatedGoals } from './related-chats-section'
import { SessionControlSections } from './session-control'
import { useSessionValue } from './session-control-utils'
import { StatusItemRow } from './status-row'
import { SeededSubagentSection } from './subagent-section'
import { insertTasksLine, useSimpleTasks } from './tasks-running-line'
import { useBackgroundProcessSync } from './use-background-process-sync'
import { useSubagentSnapshot } from './use-subagent-snapshot'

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

/** The redesign's tray motion (HADESK-465): it grows up out of the composer in 340ms and folds
 *  back in 260ms, the fade always the shorter of the two, on a curve with no overshoot. */
const TRAY_MOTION = {
  collapse: { ease: [0.4, 0, 0.2, 1], height: 0.26, opacity: 0.16 },
  reveal: { ease: [0.25, 0.8, 0.25, 1], height: 0.34, opacity: 0.2 }
} as const

/** Instant when motion is off: Classic, the OS reduced-motion setting, or the app's animation pause. */
function trayTransition(phase: keyof typeof TRAY_MOTION, animate: boolean): Transition {
  if (!animate) {
    return { duration: 0 }
  }

  const { ease, height, opacity } = TRAY_MOTION[phase]

  return { height: { duration: height, ease: [...ease] }, opacity: { duration: opacity, ease: 'easeOut' } }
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
  const location = useLocation()
  const view = useSessionView()
  const storedSessionId = useStore(view.$storedId)
  const statusTarget = durableStatusTarget(view.kind, location.pathname, storedSessionId, sessionId)
  const durableId = statusTarget.durableId
  const interfaceMode = useStore($interfaceMode)
  const shown = useMemo(() => shownInMode(interfaceMode), [interfaceMode])
  // Subscribe to THIS session's slice only; both maps churn on other
  // sessions' activity, and the durable stored-id projection covers the
  // rebind gap where the route names a chat whose runtime is not bound yet.
  const { actionSessionId, items, seededSubagents } = useDurableStatusItems(sessionId, statusTarget)
  const subagentSummary = useStoreSelector($sessionSubagentSummaryById, map => (durableId ? map[durableId] : undefined))
  const retainedTodos = useSessionSlice($retainedTodosBySession, sessionId)
  const busy = useStore(view.$busy)
  const previews = useSessionSlice($previewStatusBySession, sessionId)
  const controlEntry = useSessionValue($sessionControlBySession, sessionId)
  const related = useRelatedGoals(storedSessionId)
  const briefings = useGoalBriefings(storedSessionId)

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
  const sharedMetricsOffer = useSharedMetricsStripShown(ownsFreeTierNotice && !freeTierNotice)

  const isStructuredSupported = controlEntry?.capability === 'supported'

  // Every group, before the shelf decides what to SHOW: whether a dev server is
  // running is a fact about the session (it keeps its localhost preview chip
  // alive) even when Simple keeps the background group itself off screen.
  const allGroups = useMemo(() => groupStatusItems(items), [items])

  const groupShown = useMemo(() => (type: StatusGroup['type']) => shown(GROUP_TIER[type]), [shown])

  const tasks = useSimpleTasks({
    actionSessionId,
    allGroups,
    durableId,
    groupShown,
    seededSubagents,
    sessionId,
    subagentSummary
  })

  const hasRunningBackground = tasks.runningBackground > 0

  const groups = useMemo(
    () =>
      buildVisibleGroups(allGroups, {
        seededSubagents,
        shown: tasks.showGroup,
        structuredSupported: isStructuredSupported,
        subagentSummary
      }),
    [allGroups, isStructuredSupported, seededSubagents, subagentSummary, tasks.showGroup]
  )

  // Hydrate always (delegate cards and session dots read the same store after
  // a reload); keep POLLING only while live subagents exist for this session.
  useSubagentSnapshot(sessionId, tasks.pollSubagents, storedSessionId)

  useBackgroundProcessSync(sessionId, hasRunningBackground, storedSessionId)

  useEffect(() => {
    if (sessionId) {
      void refreshSessionControl(sessionId)
    }
  }, [sessionId])

  // Drop localhost previews once no dev server is left running — that's what made
  // dead `localhost:5174` chips stick around. On-disk file previews are kept.
  const visiblePreviews = previews.filter(item => hasRunningBackground || !isLocalhostPreview(item.target))

  const onDismissStatus = actionSessionId ? (id: string) => dismissBackgroundProcess(actionSessionId, id) : undefined
  const onStopStatus = actionSessionId ? (id: string) => void stopBackgroundProcess(actionSessionId, id) : undefined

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
      node: <SessionControlSections entry={controlEntry} onSubmit={onSubmit} sessionBusy={busy} sessionId={sessionId} />
    })
  }

  sections.push(...relatedChatSections(storedSessionId, related))
  sections.push(...goalBriefingSections(storedSessionId, briefings))

  for (const group of groups) {
    if (group.type === 'subagent') {
      sections.push({
        key: group.type,
        node: (
          <SeededSubagentSection
            defaultCollapsed={!tasks.expanded}
            durableId={durableId}
            runtimeBelongsToRoute={Boolean(actionSessionId)}
            seeded={seededSubagents}
            sessionId={sessionId}
            summary={subagentSummary}
          />
        )
      })

      continue
    }

    sections.push({
      key: group.type,
      node: (
        <StatusSection
          collapsedIndicator={
            hasRunningTodo(group) ? (
              <GlyphSpinner
                ariaLabel={t.statusStack.running}
                className="text-[0.8rem] leading-none text-muted-foreground/80"
                spinner="braille"
              />
            ) : undefined
          }
          defaultCollapsed={tasks.groupCollapsed(group.type)}
          icon={<Codicon className="text-muted-foreground/70" name={GROUP_ICON[group.type]} size="0.8rem" />}
          label={groupLabel(group, t.statusStack)}
        >
          {group.items.map(item => (
            <StatusItemRow
              interactive={Boolean(actionSessionId)}
              item={item}
              key={item.id}
              onDismiss={onDismissStatus}
              onOpen={() => openSubagent(item)}
              onStop={onStopStatus}
            />
          ))}
        </StatusSection>
      )
    })
  }

  insertTasksLine(sections, tasks)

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

  // No height to publish: the stack is an in-flow child of the composer dock,
  // so the dock's own measurement (--composer-measured-height) already covers
  // it and the thread clears both with one number.
  return (
    <StatusTray outputs={previewRows.length > 0} scrolledUp={scrolledUp} sections={sections} sessionId={sessionId} />
  )
}

interface StatusTrayProps {
  /** Whether an agent output is among the rows: only that earns the grow and fold. */
  outputs: boolean
  scrolledUp: boolean
  sections: { key: string; node: ReactNode }[]
  sessionId: null | string
}

/**
 * A tray that empties without motion must leave in the same render, not linger a frame while
 * `AnimatePresence` plays a zero-length exit: bumping the epoch remounts the presence with the tray
 * already gone. A tray whose last present render animated keeps its epoch, so it folds.
 */
function useInstantExitEpoch(present: boolean, animate: boolean): number {
  const [seen, setSeen] = useState({ animated: animate, epoch: 0, present })

  if (present !== seen.present || (present && animate !== seen.animated)) {
    const instantExit = !present && !seen.animated
    setSeen({ animated: present ? animate : seen.animated, epoch: seen.epoch + (instantExit ? 1 : 0), present })
  }

  return seen.epoch
}

/**
 * In flow in the dock column, directly above the composer. The dock is bottom-anchored, so the tray
 * grows upward over the thread without needing to be positioned, and it shares the dock's left edge
 * for free. Collapses to nothing when every status is empty.
 *
 * Only an agent output animates: the queue flashes in for a frame on every send, and animating that
 * turned a blink into a ~400ms flicker. The exit reads `outputs` from the last render the tray was
 * present in, so dismissing the last output folds it. Keyed by session: a chat switch is
 * navigation, which never animates, so the tray of the chat you land on is simply there.
 */
function relatedChatSections(storedSessionId: null | string, related: ReturnType<typeof useRelatedGoals>) {
  const sections: { key: string; node: ReactNode }[] = []

  if (storedSessionId) {
    for (const goal of goalsWithOtherChats(related.goals)) {
      sections.push({
        key: `related-chats:${goal.id}`,
        node: <RelatedChatsSection goal={goal} storedSessionId={storedSessionId} />
      })
    }

    if (related.error) {
      sections.push({ key: 'related-chats-error', node: <RelatedChatsLoadFailed /> })
    }
  }

  return sections
}

function goalBriefingSections(storedSessionId: null | string, briefings: ReturnType<typeof useGoalBriefings>) {
  if (!storedSessionId) {
    return []
  }

  return briefings.goals.map(goal => ({
    key: `goal-briefings:${storedSessionId}:${goal.id}`,
    node: <GoalBriefingsSection goal={goal} onOpened={briefings.reload} storedSessionId={storedSessionId} />
  }))
}

function StatusTray({ outputs, scrolledUp, sections, sessionId }: StatusTrayProps) {
  const portal = usePortalShell()
  const motionOff = useAnimationsDisabled()
  const animate = portal && !motionOff && outputs
  const present = sections.length > 0
  const epoch = useInstantExitEpoch(present, animate)

  return (
    <AnimatePresence initial={false} key={`${sessionId ?? ''}:${epoch}`}>
      {present && (
        <motion.div
          animate={{ height: 'auto', opacity: 1, transition: trayTransition('reveal', animate) }}
          className="flex max-h-[40vh] min-h-0 flex-col overflow-hidden"
          data-slot="composer-status-stack"
          exit={{ height: 0, opacity: 0, transition: trayTransition('collapse', animate) }}
          initial={animate ? { height: 0, opacity: 0 } : false}
          key="tray"
          onPointerDownCapture={() => blurComposerInput()}
        >
          <StatusTrayCard scrolledUp={scrolledUp} sections={sections} />
        </motion.div>
      )}
    </AnimatePresence>
  )
}

/**
 * The card paints the shared --composer-fill (rest / scrolled / focused all
 * match the composer surface by construction); on scroll we only ghost the
 * CONTENT, since element opacity on the card would kill the blur. Rounded top,
 * square bottom; the bottom border is TRANSPARENT: the composer surface's
 * visible top border (which sits at a higher z) is the single shared seam, so
 * the two read as one fused capsule.
 */
function StatusTrayCard({
  scrolledUp,
  sections
}: {
  scrolledUp: boolean
  sections: { key: string; node: ReactNode }[]
}) {
  return (
    <div
      className={cn(
        composerDockCard('top'),
        // Inset (mx-2) so the stack reads slightly narrower than the composer
        // surface below it: the classic look. The redesign joins it edge to edge.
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
  )
}
