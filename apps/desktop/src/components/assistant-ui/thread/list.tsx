import { ThreadPrimitive, useAuiEvent, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import {
  type ComponentProps,
  type CSSProperties,
  type FC,
  memo,
  type ReactNode,
  type RefObject,
  startTransition,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState
} from 'react'
import {
  type Animation,
  type GetTargetScrollTop,
  type ScrollToBottom
} from 'use-stick-to-bottom'

import { useComposerSurfaceId } from '@/app/chat/composer/scope'
import { usePaneLifecycle, usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { type ImageFrames, ImageFramesContext } from '@/hooks/use-media-image'
import { useI18n } from '@/i18n'
import { isWebKitEngine } from '@/lib/platform'
import { messageHeightEntry, messagePaintWeight, turnHeightWeight } from '@/lib/render-weight'
import { cn } from '@/lib/utils'
import { usePortalShell } from '@/store/shell-variant'
import {
  COMPOSER_CLEARANCE_SLOT,
  getThreadScrollPosition,
  onThreadEditClose,
  onThreadEditOpen,
  planThreadScrollRestore,
  readThreadScrollResizeMetrics,
  saveThreadScrollPosition,
  shouldReapplyFrozenThreadScrollOffset,
  THREAD_SCROLL_BOTTOM,
  threadScrollEndTolerance,
  type ThreadScrollState,
  threadScrollStateFromMetrics,
  threadScrollStorageKey,
  threadScrollTargetTop
} from '@/store/thread-scroll'
import { isSecondaryWindow } from '@/store/windows'

import { MessageRenderBoundary } from '../message-render-boundary'
import { PendingApprovalStack } from '../tool/approval'

import { useFirstPaintFill } from './first-paint-fill'
import { spliceBranchForkMarker, useThreadBranchFork } from './fork-marker'
import { threadJumpAnimation } from './jump-scroll'
import { pinnedWindows, pinnedWindowVersion } from './pinned-window'
import { resolvePrependAnchorLanding, shouldAnchorBeforePrepend, useRestoreCommitTracker } from './prepend-anchor'
import { readingAnchorTop } from './reading-anchor'
import { responseMessageRole, ResponseMessages } from './response-group'
import { transcriptIdentitySignature, TranscriptRowKeys, TranscriptRowKeysContext } from './row-keys'
import { holdSessionSwitching } from './session-switching'
import { TranscriptOpening } from './transcript-opening'
import { resolveShowEarlierAction, useTranscriptWindow } from './transcript-window'
import { SettledTurnAuiGate } from './turn-aui-gate'
import { useMessagesBelow } from './use-messages-below'
import { usePrependMeasurementKeys } from './use-prepend-measurement-keys'
import { type ReaderHold, useReaderHold } from './use-reader-hold'
import { useScrollbackRelease } from './use-scrollback-release'
import { useStickyPromptClip } from './use-sticky-prompt-clip'
import {
  applyOrDeferPrependRestore,
  estimateGroupIntrinsicHeightPx,
  onceScrollbarThumbDragEnd,
  useThreadBackfill
} from './use-thread-backfill'
import { useThreadBottomFollow } from './use-thread-bottom-follow'
import { hasInlineEditor, isScrollbarThumbDragging, useThreadResizePin } from './use-thread-resize-pin'
import { useTimelineReveal } from './use-timeline-reveal'
import { useNewerPagePin, useTranscriptEdgePaging } from './use-transcript-edge-paging'
import { useTurnStartBackfill } from './use-turn-start-backfill'
import { useWheelScrollHoverRest } from './use-wheel-scroll-hover-rest'
import { TranscriptWindowRows } from './window-rows'
import { FoldToggleContext, WorkFoldAnchor } from './work-fold-anchor'

type ThreadMessageComponents = ComponentProps<typeof ThreadPrimitive.MessageByIndex>['components']

export type MessageGroup = { id: string; weight: number } & (
  | { index: number; kind: 'standalone' }
  | { ids: string[]; indices: number[]; kind: 'turn' }
)

// DOM is bounded by a render-cost budget, not a message/turn count. The
// currency is `messagePaintWeight`: what a turn actually MOUNTS, which is what
// the grouping decides rather than what the payload weighs. A settled run of
// twelve reads is one grey summary line, a thought is one collapsed
// disclosure, a hoisted `todo` is nothing — while a diff, an image card or a
// wall of markdown really does build DOM and is charged for it.
//
// Pricing by payload instead had the budget counting work that never mounts:
// one tool-heavy turn measured 84-281 units of tool JSON that painted as a
// dozen one-line summaries, so a session spent the whole page in two or three
// turns and offered "Show earlier" over a screen and a half of transcript.
//
// "Show earlier" prepends another page; whole turns stay intact so the sticky
// human bubble never loses its turn. This is the long-session perf lever WITHOUT
// a virtualizer — pure rendering, never touches scrollTop, so it can't fight
// use-stick-to-bottom (the single scroll owner).
//
// 600 units ≈ 10-20 agentic turns on measured real sessions (a tool-heavy turn
// prices at 30-90, a plain exchange at 5-10), and a whole session of ordinary
// work now fits one page instead of paging three times to reach its start.
// What the DOM can hold is bounded above by the store window regardless
// (TRANSCRIPT_WINDOW_BUDGET), so this cannot admit more than one window's
// content.
const RENDER_BUDGET = 600
// Every mounted transcript list registers here (see the mount effect). The
// budget above is sized for ONE full-height pane; a grid split shows several
// panes at once, each a fraction of the screen — yet each was still mounting
// the full budget. Four visible panes meant 4x the mounted message fibers,
// and every streaming flush pays selector re-runs and React commit traversal
// over ALL of them — measured as the 4-zone collapse in the long-session
// matrix (worst-second 8fps while 1-2 zones held 50+). Sharing the budget
// keeps "screens of scrollback" constant instead of "turns per pane": a pane
// gets its proportional share of the page (MIN_VISIBLE_GROUPS still floors the
// turn count regardless of weight).
// Panes that already backfilled keep their mounted content when the count
// changes — the share only caps where NEW backfills stop.
const $mountedTranscriptPanes = atom(0)
// Never offer "Show earlier" over fewer turns than this, however heavy they
// are. A weight-only cut on a session of enormous turns put the button two
// turns from the bottom, where it reads as broken rather than as paging — the
// user has not been given enough transcript to have gone looking for more. The
// store window caps what the DOM can reach at all, so a floor here stays
// bounded.
const MIN_VISIBLE_GROUPS = 8
// Synchronous remount commit. A parked tab mounts this many paint-units before
// the first frame; applyTarget then forces layout of exactly those rows, and
// that layout is the tab-switch frame. At 20 every one of 24 switches measured
// 520–688ms. At 8 the max was 451ms and the longest task did not regress. At 4
// the max was 365ms, but the following BACKFILL_STEP commit became the longest
// task (974ms). 8 is also the smallest budget that still mounts two ordinary
// turns (about 4 units each): the walk includes the newest turn even when it
// alone outweighs the budget, so the first screen is never empty, and a second
// light turn that lands in the same commit stays on screen.
const FIRST_PAINT_BUDGET = 8
// A hot-hidden transcript is retained for instant tab return, but keeping its
// full scrollback mounted defeats the bounded pane cache. Preserve only the
// live tail while hidden; revealing it resumes stepped backfill.
export const HIDDEN_TRANSCRIPT_RENDER_BUDGET = 40
// The trim is deferred this long: a flip back unmounts nothing, and the switch commit tears nothing down.
export const HIDDEN_TRANSCRIPT_CLAMP_DELAY_MS = 2000

export const transcriptPaneBudget = (mountedPanes: number, hidden: boolean): number =>
  hidden ? HIDDEN_TRANSCRIPT_RENDER_BUDGET : Math.ceil(RENDER_BUDGET / Math.max(1, mountedPanes))

// Units the backfill adds per committed step once the deferred first paint is
// in (see the backfill effect). A 60-unit step produced ~10 visible prepend
// frames after the first-paint retune (#83681). 290 fills a 600-unit page in
// two interruptible commits — still well under the measured 780ms single-jump
// freeze.
const BACKFILL_STEP = 290

// Next render budget for one backfill commit. Anything still under the
// synchronous paint climbs only up to it — a +BACKFILL_STEP jump off a smaller
// commit is the long task the 4-unit trial hit. From the paint upward, steps
// are BACKFILL_STEP and never shrink a budget "Show earlier" already raised.
export const nextTranscriptBackfillBudget = (renderBudget: number, paneBudget: number): number => {
  if (renderBudget >= paneBudget) {
    return renderBudget
  }

  const step = renderBudget < FIRST_PAINT_BUDGET ? FIRST_PAINT_BUDGET - renderBudget : BACKFILL_STEP

  return Math.min(paneBudget, renderBudget + step)
}

// Auto-spent budget pages while a parked reading offset waits for the tree
// to cover it (see the grow effect). The real bound is the transcript
// itself; this only stops a truncated-window fetch that never lands from
// re-arming forever.
const PARKED_OFFSET_MAX_PAGES = 96

/** Keys that mean "take the viewport back" mid-jump. */
const SMOOTH_JUMP_TAKEOVER_KEYS: Record<string, true> = {
  ' ': true,
  ArrowUp: true,
  Home: true,
  PageUp: true,
  Spacebar: true
}

export const transcriptBackfillFrameCount = (
  firstPaint = FIRST_PAINT_BUDGET,
  step = BACKFILL_STEP,
  budget = RENDER_BUDGET
): number => Math.ceil(Math.max(0, budget - firstPaint) / step)

// Browsers may quantize a requested scrollTop to a nearby device-pixel
// boundary. use-stick-to-bottom otherwise compares the lower actual value to
// the integer target forever, re-requesting the same instant scroll every
// frame. Treat a subpixel remainder as achieved; larger gaps still follow new
// streamed content normally.
const SCROLL_TARGET_EPSILON_PX = 0.5

// True while the user holds a non-collapsed text selection inside the
// transcript. use-stick-to-bottom only pauses for a selection while the mouse
// button is still down — a selection that persists after mouse-up must also
// pin the viewport, or streaming growth yanks it out from under the user
// (#115464). A collapsed caret (or a selection outside the transcript, e.g.
// in the composer) never pins.
export function hasTranscriptTextSelection(scrollElement?: Element | null): boolean {
  if (typeof document === 'undefined') {
    return false
  }

  const selection = document.getSelection()

  // Check DOM range collapse before `selection.isCollapsed`: in Blink,
  // `DOMSelection.isCollapsed` triggers a synchronous style/layout update on a
  // dirty transcript even when the caret is collapsed in the composer.
  if (
    !selection ||
    selection.rangeCount === 0 ||
    (selection.rangeCount === 1 && selection.getRangeAt(0).collapsed) ||
    selection.isCollapsed
  ) {
    return false
  }

  if (!scrollElement) {
    return true
  }

  const { anchorNode, focusNode } = selection

  return Boolean((anchorNode && scrollElement.contains(anchorNode)) || (focusNode && scrollElement.contains(focusNode)))
}

export const resolveThreadScrollTarget: GetTargetScrollTop = (targetScrollTop, { scrollElement }) => {
  if (hasTranscriptTextSelection(scrollElement)) {
    return scrollElement.scrollTop
  }

  const currentScrollTop = scrollElement.scrollTop
  const remaining = targetScrollTop - currentScrollTop

  return remaining >= 0 && remaining <= SCROLL_TARGET_EPSILON_PX ? currentScrollTop : targetScrollTop
}

/** Near-bottom slack for a run-start snap. Wider than the subpixel epsilon
 *  use-stick-to-bottom uses for resize follow — a follow-up sent a line or two
 *  off the bottom should still track, but a reader in history must not yank. */
export const RUN_START_SNAP_THRESHOLD_PX = 64

export function shouldSnapOnRunStart(remainingPx: number, thresholdPx = RUN_START_SNAP_THRESHOLD_PX): boolean {
  return remainingPx < thresholdPx
}

// True when the pin-to-bottom settle should re-arm. A same-session refresh
// (transcript briefly emptied and repopulated under the same key) must keep
// the reader's position; only a session switch or a cold-load arrival re-pins.
export function shouldRePinOnTranscriptReload(opts: { sessionSwitched: boolean; settledNonEmpty: boolean }): boolean {
  return opts.sessionSwitched || !opts.settledNonEmpty
}

export { subscribeToThreadForeground } from './use-thread-bottom-follow'

interface ThreadMessageListProps {
  clampToComposer: boolean
  components: ThreadMessageComponents
  emptyPlaceholder?: ReactNode
  loadingIndicator?: ReactNode
  sessionId?: string | null
  sessionKey?: string | null
  /** A routed session is still loading into this surface (the thread spinner
   *  is up). Holds `data-session-switching` for that phase. */
  sessionLoading?: boolean
  scrollProfile?: string
}

// Group each user message with the assistant turn(s) that follow it so the
// human bubble can `position: sticky` against the scroller across its whole
// turn (see StickyHumanMessageContainer in thread.tsx).
export function buildGroups(signature: string): MessageGroup[] {
  if (!signature) {
    return []
  }

  const messages = signature.split('\n').map(row => {
    const [index, id, role, weight] = row.split(':')

    return { id, index: Number(index), role, weight: Number(weight) || 1 }
  })

  const groups: MessageGroup[] = []

  for (let i = 0; i < messages.length; i++) {
    const message = messages[i]

    if (message.role !== 'user') {
      groups.push({ id: message.id, index: message.index, kind: 'standalone', weight: message.weight })

      continue
    }

    const indices = [message.index]
    const ids = [message.id]
    let weight = message.weight

    while (i + 1 < messages.length && messages[i + 1].role !== 'user') {
      weight += messages[++i].weight
      indices.push(messages[i].index)
      ids.push(messages[i].id)
    }

    groups.push({ id: message.id, ids, indices, kind: 'turn', weight })
  }

  return groups
}

// Walk turns newest-first, summing their render weights until the budget is met;
// everything before the first kept turn is hidden. `minVisible` turns are kept
// regardless of weight (the exempt newest turn counts as one of them). With
// `exemptNewest` the newest turn is kept AND left out of the sum, so a turn
// whose weight is still changing cannot move the cut. Returns the index of that
// first visible group.
export function firstVisibleGroupIndex(
  groups: readonly MessageGroup[],
  budget: number,
  minVisible = 0,
  exemptNewest = false
): number {
  const budgetedEnd = exemptNewest ? Math.max(0, groups.length - 1) : groups.length
  let firstVisible = budgetedEnd

  for (let i = budgetedEnd - 1, weight = 0; i >= 0; i--) {
    weight += groups[i].weight
    firstVisible = i

    if (weight >= budget) {
      break
    }
  }

  return Math.min(firstVisible, Math.max(0, groups.length - minVisible))
}

// content-visibility:auto skips off-screen turns for perf, but with
// contain-intrinsic-size:auto the browser only remembers a turn's size AFTER
// it has rendered. A turn that finishes streaming near the bottom may have had
// its (smaller) mid-stream size remembered; when it scrolls just off the top
// edge and gets skipped, it snaps back to that stale height, shifting content
// down. With overflow-anchor:none (the viewport can't self-correct) the
// stick-to-bottom lock drifts and the view creeps up over older turns — the
// "long session eventually shows old responses" glitch.
//
// Keep the newest turns always-rendered so a turn is only ever virtualized
// once its layout has settled at its final size (remembered == real → skipping
// it changes no height). Off-screen OLDER turns still skip, so the dialog/popover
// recalc win on long transcripts is preserved.
//
// The tail is budgeted in render-cost units, not turns, because that is what the
// cost actually scales with — the same currency as RENDER_BUDGET /
// FIRST_PAINT_BUDGET.
// A turn-count tail silently defeats itself on agent transcripts: one tool-heavy
// turn is 50-200 units, so a 6-TURN tail exempted the entire visible transcript
// and nothing virtualized at all. Measured on a 5-tile window (7/3/5/3/2 groups
// per tile): zero content-visibility containers were active, and every Radix
// overlay open paid the full ~610ms whole-document recalc that #66470 fixed.
//
// 40 units ≈ the 1-2 turns a viewport shows after scroll-to-bottom, doubled so
// a turn that grows mid-stream doesn't fall out of the tail as it settles.
// This is the virtualization exemption, not the synchronous remount budget.
export const LIVE_TAIL_PARTS = 40
// Floor: always exempt at least this many turns regardless of weight, so a
// transcript of very heavy turns still keeps the streaming one unvirtualized.
export const LIVE_TAIL_MIN_GROUPS = 2
// Ceiling: never exempt more than this many turns, however light they are. On a
// long transcript of tiny turns a weight-only budget would walk back further
// than the old turn-count tail did and virtualize LESS — this keeps the new
// policy a strict improvement on every shape.
export const LIVE_TAIL_MAX_GROUPS = 6

/**
 * Index of the newest group that still virtualizes — everything at or after it
 * is the live tail and stays rendered. Walks newest-first accumulating weight,
 * so the tail covers a viewport's worth of content rather than a fixed number
 * of turns, clamped to [MIN, MAX] turns. Computed once per render, not per row.
 */
export function liveTailStart(
  groups: readonly MessageGroup[],
  tailWeight = LIVE_TAIL_PARTS,
  minGroups = LIVE_TAIL_MIN_GROUPS,
  maxGroups = LIVE_TAIL_MAX_GROUPS
): number {
  let weight = 0
  let start = groups.length

  for (let i = groups.length - 1; i >= 0; i--) {
    weight += groups[i]?.weight ?? 1
    start = i

    if (weight > tailWeight) {
      break
    }
  }

  // Clamp the tail to [minGroups, maxGroups] turns: the floor keeps the live
  // turn rendered when turns are huge, the ceiling stops a tail of tiny turns
  // from sprawling past what the old turn-count policy rendered.
  const floor = Math.max(0, groups.length - minGroups)
  const ceiling = Math.max(0, groups.length - maxGroups)

  return Math.min(floor, Math.max(ceiling, start))
}

/** A group's React key: its first message's row key, as the rows render it. */
function groupRowKey(group: MessageGroup, rowKeys: readonly string[]): string {
  return rowKeys[group.kind === 'turn' ? group.indices[0] : group.index] ?? group.id
}

function TranscriptRows({
  children,
  ledger,
  onFoldToggle
}: {
  children: ReactNode
  ledger: TranscriptRowKeys
  onFoldToggle: (opening: boolean) => void
}) {
  const [frames] = useState<ImageFrames>(() => new Map())

  return (
    <TranscriptRowKeysContext value={ledger}>
      <FoldToggleContext value={onFoldToggle}>
        <ImageFramesContext value={frames}>{children}</ImageFramesContext>
      </FoldToggleContext>
    </TranscriptRowKeysContext>
  )
}

interface TurnRowProps {
  beforeFork?: boolean
  components: ThreadMessageComponents
  estimatedHeightPx: number
  group: MessageGroup
  resetKey: string
  rowKey: string
  virtualized: boolean
}

// One turn (or standalone message) of the transcript. memo() is the point:
// the rows array below is REBUILT whenever the DOM budget's cut advances
// (hiddenCount changes its slice), and without per-row bail-out that rebuild
// re-rendered every mounted turn — markdown, code cards, tool blocks — in one
// synchronous frame, a 100-800ms stall once a second on a streaming long
// session. With memo, a rebuild re-renders only rows whose props changed:
// the dropped head row unmounts, the virtualization boundary rows flip their
// flag, and everything else bails on identical group/resetKey identity.
//
// content-visibility:auto (virtualized rows) — off-screen turns skip style
// recalc, layout, and paint. On a long transcript this is what keeps
// UNRELATED UI fast: any dialog/popover mount (Radix Presence reads
// getComputedStyle) forces a whole-document style recalc, measured
// ~650-730ms per open on a 1300-message session and ~100-200ms with this
// on. contain-intrinsic-size keeps a placeholder height for never-rendered
// turns (auto: remembered real size once rendered), so scrollbar/anchoring
// stay stable. It sits on EVERY row, not only virtualized ones: the browser
// records a remembered size only while the declaration is present, so a row
// that gained it together with content-visibility (leaving the live tail
// off screen) dropped to the 37.5rem placeholder, and the height change
// clamped scrollTop into a scroll-up that stopped the follow. Sticky human
// bubbles are unaffected — their turn is rendered whenever any part of it
// intersects the viewport.
//
// The live tail (newest turns) is exempt: virtualizing a turn whose final
// size hasn't been remembered yet snaps it to a stale height when it scrolls
// off, drifting stick-to-bottom up over old turns. See liveTailStart.
// WebKit never skips: only Chromium moves scrollTop to make up for a remembered
// height that went stale, so a small scroll up threw a Safari reader far away.
const TurnRow = memo(function TurnRow({ beforeFork, components, estimatedHeightPx, group, resetKey, rowKey, virtualized }: TurnRowProps) {
  const singleId = group.kind === 'turn' ? null : group.id
  const standaloneIds = useMemo(() => (singleId === null ? null : [singleId]), [singleId])
  const gateIds = group.kind === 'turn' ? group.ids : standaloneIds!
  const intrinsicStyle = useMemo<CSSProperties>(
    () => ({ containIntrinsicSize: `auto ${estimatedHeightPx}px` }),
    [estimatedHeightPx]
  )
  return (
    <div
      className={cn(
        'flex min-w-0 flex-col gap-(--conversation-turn-gap) pb-(--conversation-turn-gap)',
        virtualized && !isWebKitEngine() && '[content-visibility:auto]'
      )}
      data-before-fork={beforeFork || undefined}
      data-row-key={rowKey}
      data-slot="aui_message-group"
      style={intrinsicStyle}
    >
      <MessageRenderBoundary resetKey={resetKey}>
        <SettledTurnAuiGate ids={gateIds}>
          {group.kind === 'turn' ? (
            <div
              className="composer-human-ai-pair-container relative flex min-w-0 flex-col gap-(--conversation-turn-gap)"
              data-slot="aui_turn-pair"
            >
              <ResponseMessages components={components} ids={group.ids} />
            </div>
          ) : (
            // Keep the outer row, but never reuse a lookup bound to a retired live id (#167358).
            <ThreadPrimitive.Unstable_MessageById components={components} key={group.id} messageId={group.id} />
          )}
        </SettledTurnAuiGate>
      </MessageRenderBoundary>
    </div>
  )
})

// Secondary windows hide the titlebar chrome, so the scroller runs to
// the window's top edge and streamed text slides up under the OS
// traffic lights. Content padding alone scrolls away with the text — a
// fixed opaque strip (the titlebar's drag region) masks anything behind
// it and keeps the window draggable, matching the main window's header.
// NB: CSS calc() requires whitespace around the +/- operator. This string is
// assigned verbatim to the --sticky-human-top inline style below (it does not
// go through Tailwind, which would auto-space it), so the spaces are load-
// bearing — without them the declaration is invalid, gets dropped, and the
// sticky user bubble falls back to its ~4px default and slides under the OS
// traffic lights.
const SECONDARY_TITLEBAR_GAP = 'calc(var(--titlebar-height) + 0.75rem)'

function viewportStyle(clampToComposer: boolean, secondaryWindow: boolean): CSSProperties {
  return {
    height: clampToComposer ? 'var(--thread-viewport-height)' : '100%',
    ...(secondaryWindow ? { '--sticky-human-top': SECONDARY_TITLEBAR_GAP } : {})
  }
}

function SecondaryTitlebarStrip() {
  return (
    <div
      aria-hidden="true"
      className="absolute inset-x-0 top-0 z-10 h-(--titlebar-height) bg-background [-webkit-app-region:drag]"
    />
  )
}

function TranscriptEdgeButton({
  label,
  marginClass,
  onClick,
  visible
}: {
  label: string
  marginClass: string
  onClick: () => void
  visible: boolean
}) {
  if (!visible) {
    return null
  }

  return (
    <button
      className={cn(
        'mx-auto rounded-full border border-border/65 bg-(--composer-fill) px-3 py-1 text-xs text-muted-foreground hover:text-foreground',
        marginClass
      )}
      onClick={onClick}
      type="button"
    >
      {label}
    </button>
  )
}

function ThreadComposerClearance({
  clearanceRef,
  visible
}: {
  clearanceRef: RefObject<HTMLDivElement | null>
  visible: boolean
}) {
  if (!visible) {
    return null
  }

  return (
    <div
      aria-hidden="true"
      className="shrink-0"
      data-slot={COMPOSER_CLEARANCE_SLOT}
      ref={clearanceRef}
      style={{ height: 'calc(var(--thread-last-message-clearance) + var(--chat-overlay-clearance, 0px))' }}
    />
  )
}

function useThreadSessionScrollId(sessionId: string | null): string | null {
  const surfaceId = useComposerSurfaceId()

  return sessionId ?? surfaceId
}

function useThreadJumpStarter({
  hold,
  jumpRestoreRef,
  scrollToBottomUnlessSelecting
}: {
  hold: ReaderHold
  jumpRestoreRef: React.MutableRefObject<((animation: Animation) => unknown) | null>
  scrollToBottomUnlessSelecting: (...args: Parameters<ScrollToBottom>) => unknown
}) {
  // Non-zero while a smooth jump owns the viewport. Used to suppress the
  // restore ResizeObserver pin and to distinguish the spring's own scroll
  // frames from a user takeover. Cleared when the jump promise settles.
  const smoothJumpRef = useRef(0)

  const startJump = useCallback(
    (animation: Animation) => {
      const instant = animation === 'instant'
      const token = instant ? 0 : smoothJumpRef.current + 1

      if (!instant) {
        smoothJumpRef.current = token
      }

      hold.set(false)
      const result = jumpRestoreRef.current
        ? jumpRestoreRef.current(animation)
        : scrollToBottomUnlessSelecting({ animation })

      if (instant) {
        return
      }

      if (!(result instanceof Promise)) {
        if (smoothJumpRef.current === token) {
          smoothJumpRef.current = 0
        }

        return
      }

      void result.finally(() => {
        if (smoothJumpRef.current === token) {
          smoothJumpRef.current = 0
        }
      })
    },
    [hold, jumpRestoreRef, scrollToBottomUnlessSelecting]
  )

  return { smoothJumpRef, startJump }
}

function useThreadJumpToLatest({
  isHistorical,
  returnToLatest,
  startJump,
  stopScroll
}: {
  isHistorical: boolean
  returnToLatest?: () => void
  startJump: (animation: Animation) => void
  stopScroll: () => void
}): () => void {
  const pendingAnimationRef = useRef<Animation | null>(null)
  const takePendingAnimation = useCallback(() => {
    const animation = pendingAnimationRef.current
    pendingAnimationRef.current = null

    return animation
  }, [])

  const requestJump = useCallback(() => {
    const animation = threadJumpAnimation()

    if (isHistorical) {
      // returnToLatest only queues a React selection change. Running the spring
      // in this tick would measure the historical page, whose scrollTop the
      // jump returns unchanged. Clear the old bottom lock first so the library
      // does not instantly follow the incoming page, then finish on commit.
      pendingAnimationRef.current = animation
      stopScroll()
      returnToLatest?.()

      return
    }

    startJump(animation)
  }, [isHistorical, returnToLatest, startJump, stopScroll])

  // Layout effect, not effect: arm the spring in the same commit that mounts
  // the live tail, before its ResizeObserver and before paint.
  useLayoutEffect(() => {
    if (isHistorical || pendingAnimationRef.current == null) {
      return
    }

    const animation = takePendingAnimation()

    if (animation != null) {
      startJump(animation)
    }
  }, [isHistorical, startJump, takePendingAnimation])

  return requestJump
}

function useThreadEditHold(scrollRef: React.RefObject<HTMLElement | null>, stopScroll: () => void) {
  const endEditHold = useCallback(() => {
    scrollRef.current?.removeAttribute('data-editing')
  }, [scrollRef])

  // Inline edit grows a sticky bubble. Escape before focus/layout so the
  // resize-follow can't snap scrollTop; native anchoring holds the viewport.
  const beginEditHold = useCallback(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    endEditHold()
    stopScroll()
    el.setAttribute('data-editing', 'true')
  }, [endEditHold, scrollRef, stopScroll])

  useEffect(() => onThreadEditOpen(beginEditHold), [beginEditHold])
  useEffect(() => onThreadEditClose(endEditHold), [endEditHold])
  useEffect(() => () => endEditHold(), [endEditHold])
}

// Cut the budget during RENDER, not in the post-commit layout effect. An
// effect-time cut is too late: React would first build the whole tree with
// the full budget (up to 600 cost units of markdown + syntax highlighting),
// commit it, and only then re-render at the small budget. The render-phase
// state adjustment restarts this component immediately — before any child
// renders — so the heavy commit never happens.
//
// Two triggers, because the transcript swap arrives differently per path:
// a WARM switch publishes sessionKey + messages in one commit (the key
// branch), while a COLD switch changes sessionKey with an empty transcript
// and the prefetched messages land hundreds of ms later under the SAME key
// (the empty→non-empty branch).
function useTranscriptRenderBudget({
  hasGroups,
  paneBudget,
  paneHidden,
  pinnedBudget,
  sessionKey
}: {
  hasGroups: boolean
  paneBudget: number
  paneHidden: boolean
  pinnedBudget?: number | null
  sessionKey: string | null | undefined
}) {
  const [renderBudget, setRenderBudget] = useState(FIRST_PAINT_BUDGET)
  const [budgetSessionKey, setBudgetSessionKey] = useState(sessionKey)
  const [hadGroups, setHadGroups] = useState(hasGroups)

  if (budgetSessionKey !== sessionKey) {
    setBudgetSessionKey(sessionKey)
    setHadGroups(hasGroups)
    // A pinned revisit resumes the budget it had (the pin's window is already
    // mounted), so the switch skips the first-paint cut and the backfill commits.
    setRenderBudget(pinnedBudget ?? FIRST_PAINT_BUDGET)
  } else if (hadGroups !== hasGroups) {
    setHadGroups(hasGroups)

    if (hasGroups) {
      setRenderBudget(FIRST_PAINT_BUDGET)
    }
  }

  // One deferred trim per hide; a reveal cancels it. Nothing grows a hidden budget.
  useEffect(() => {
    if (!paneHidden) {
      return
    }

    const trim = () => startTransition(() => setRenderBudget(budget => Math.min(budget, paneBudget)))
    const timer = window.setTimeout(trim, HIDDEN_TRANSCRIPT_CLAMP_DELAY_MS)

    return () => window.clearTimeout(timer)
  }, [paneBudget, paneHidden])

  return [renderBudget, setRenderBudget] as const
}

// Bind persistence to this transcript, not whichever Bot most recently
// changed the global profile. Visibility changes do not transfer ownership.
function useThreadScrollStorageKey(sessionKey: string | null | undefined, scrollProfile: string | undefined): string {
  const [scrollOwner, setScrollOwner] = useState(() => ({
    sessionKey,
    profile: scrollProfile,
    storageKey: threadScrollStorageKey(scrollProfile)
  }))

  if (scrollOwner.sessionKey !== sessionKey || scrollOwner.profile !== scrollProfile) {
    setScrollOwner({ sessionKey, profile: scrollProfile, storageKey: threadScrollStorageKey(scrollProfile) })
  }

  return scrollOwner.storageKey
}

function useThreadScrollFlush(
  sessionKey: string | null | undefined,
  scrollStorageKey: string,
  loadSettledRef: RefObject<boolean>,
  restoredContentKeyRef: RefObject<string | null | undefined>,
  liveScrollStateRef: RefObject<ThreadScrollState>
): void {
  // Persist the live position on app close, so a reading position survives a
  // quit without a session switch (the switch cleanup only runs on
  // committed switches). Guarded by the same restored-content gate AND the
  // settled gate — a close mid-settle must not persist transient clamped
  // metrics.
  useEffect(() => {
    const storageKey = scrollStorageKey

    const flush = () => {
      if (sessionKey && loadSettledRef.current && restoredContentKeyRef.current === sessionKey) {
        saveThreadScrollPosition(sessionKey, liveScrollStateRef.current, storageKey)
      }
    }

    window.addEventListener('beforeunload', flush)

    return () => window.removeEventListener('beforeunload', flush)
  }, [liveScrollStateRef, loadSettledRef, restoredContentKeyRef, scrollStorageKey, sessionKey])
}

// Reading intent lasts until restore is cancelled by input or replaced by a jump.
// Both a live runStart event and the initial isRunning snapshot may arrive
// before history backfill, when the clamped viewport looks near the bottom.
function useReplyRestore() {
  const loadTargetRef = useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM)
  const applyRestoreRef = useRef<(() => void) | null>(null)
  const restoringReply = useCallback(() => {
    const target = loadTargetRef.current

    return Boolean(applyRestoreRef.current && target.kind === 'offset' && target.anchor)
  }, [])

  return { applyRestoreRef, loadTargetRef, restoringReply }
}

function useRunningRestore(
  isRunning: boolean,
  hasGroups: boolean,
  sessionKey: string | null | undefined,
  restoringReply: () => boolean,
  cancelRestoreRef: RefObject<(() => void) | null>
) {
  // A thread can mount with a run already active, without a runStart event.
  // That is not reader input. Keep an anchored restore alive until the reply
  // mounts: the first page may contain only the live tail, not the saved row.
  useEffect(() => {
    if (isRunning && !restoringReply()) {
      cancelRestoreRef.current?.()
    }
  }, [cancelRestoreRef, hasGroups, isRunning, restoringReply, sessionKey])
}

// A window request owns no position while in flight. Capture at application
// time, when the reader may be somewhere else. A session/visibility change
// invalidates the callback, including an old promise resolving after reveal.
function useWindowRequestReset(
  windowRequestRef: RefObject<object | null>,
  windowCommitRef: RefObject<string | null>,
  paneVisible: boolean,
  scrollStorageKey: unknown,
  sessionKey: unknown
) {
  useLayoutEffect(
    () => () => {
      windowRequestRef.current = null
      windowCommitRef.current = null
    },
    [paneVisible, scrollStorageKey, sessionKey, windowCommitRef, windowRequestRef]
  )
}

function useThreadLoadingMask(scrollRef: RefObject<HTMLElement | null>, paneVisible: boolean, sessionLoading: boolean) {
  // The load phase of a switch: the route names a session whose transcript
  // has not arrived. The restore loop above takes over the marker when it does.
  useLayoutEffect(() => {
    if (!sessionLoading || !paneVisible) {
      return
    }

    return holdSessionSwitching(scrollRef.current)
  }, [paneVisible, scrollRef, sessionLoading])
}

// New run → snap to the latest turn only when already near the bottom.
function useThreadRunStartSnap(
  restoringReply: () => boolean,
  cancelRestoreRef: RefObject<(() => void) | null>,
  scrollRef: RefObject<HTMLElement | null>,
  scrollToBottomUnlessSelecting: (...args: Parameters<ScrollToBottom>) => unknown
): void {
  useAuiEvent('thread.runStart', () => {
    if (restoringReply()) {
      return
    }
    cancelRestoreRef.current?.()
    const el = scrollRef.current

    if (el && shouldSnapOnRunStart(el.scrollHeight - el.scrollTop - el.clientHeight)) {
      scrollToBottomUnlessSelecting('instant')
    }
  })
}

function isScrollbackReleaseBusy(
  loadSettledRef: RefObject<boolean>,
  restoreFromBottomRef: RefObject<unknown>,
  windowRequestRef: RefObject<unknown>,
  scrollRef: RefObject<HTMLElement | null>
): boolean {
  return (
    !loadSettledRef.current ||
    restoreFromBottomRef.current != null ||
    windowRequestRef.current != null ||
    hasTranscriptTextSelection(scrollRef.current)
  )
}

function useTranscriptPaneBudget() {
  useEffect(() => {
    $mountedTranscriptPanes.set($mountedTranscriptPanes.get() + 1)

    return () => $mountedTranscriptPanes.set($mountedTranscriptPanes.get() - 1)
  }, [])

  const mountedPanes = useStore($mountedTranscriptPanes)
  const paneLifecycle = usePaneLifecycle()
  const paneVisible = usePaneVisible()
  // Hidden panes retain only a live-tail budget. Visible panes share the normal
  // screen budget; a reveal backfills older rows in bounded transition steps.
  const paneHidden = paneLifecycle === 'hot-hidden'

  return { paneBudget: transcriptPaneBudget(mountedPanes, paneHidden), paneHidden, paneVisible }
}

const ThreadMessageListInner: FC<ThreadMessageListProps> = ({
  clampToComposer,
  components,
  emptyPlaceholder,
  loadingIndicator,
  sessionId = null,
  scrollProfile,
  sessionKey,
  sessionLoading = false
}) => {
  // TWO signatures, deliberately split. The STRUCTURAL one (ids/roles/count)
  // changes only when messages are added/removed/swapped — it keys the error
  // boundaries and the row identity. The WEIGHT one (parts + character cost)
  // ticks while a streaming turn appends content — it feeds only the render
  // budget. Folding weights into the structural key handed every boundary a
  // new resetKey per appended part, which reconciled every turn's subtree on
  // every tick (measured: 540 wasted Block renders per explain() sample with
  // two threads streaming).
  const structuralSignature = useAuiState(s =>
    s.thread.messages.map((message, index) => `${index}:${message.id}:${responseMessageRole(message)}`).join('\n')
  )

  const weightSignature = useAuiState(s =>
    s.thread.messages.map(message => messagePaintWeight(message.content)).join(',')
  )
  const heightSignature = useAuiState(s =>
    s.thread.messages.map(message => messageHeightEntry(message.content)).join(',')
  )

  const { t } = useI18n()
  // Row structure is memoized on the STRUCTURAL signature only, so streaming
  // part-appends can't churn group identity (that would defeat the rows memo
  // below on every tick). Weights are folded in separately for the budget.
  const groups = useMemo(() => buildGroups(structuralSignature), [structuralSignature])
  const identitySignature = useAuiState(s => transcriptIdentitySignature(s.thread.messages))
  const [rowKeyLedger] = useState(() => new TranscriptRowKeys())
  const renderEmpty = groups.length === 0 && Boolean(emptyPlaceholder)

  const { olderAvailable, expandWindow, expandNewerWindow, isHistorical, newerAvailable, returnToLatest } =
    useTranscriptWindow()

  const { hold, onFoldToggle, reading, stick, isAtBottom, scrollToBottomUnlessSelecting } = useReaderHold(
    isHistorical, resolveThreadScrollTarget, hasTranscriptTextSelection
  )
  const { contentRef, scrollRef, stopScroll } = stick

  const { paneBudget, paneHidden, paneVisible } = useTranscriptPaneBudget()

  const hasGroups = groups.length > 0

  // The pin for this session (same content version) lets a revisit resume the
  // render budget it had; a miss falls back to the first-paint budget.
  const pinVersion = pinnedWindowVersion(structuralSignature)
  const sessionPin = pinnedWindows.get(sessionKey, pinVersion)
  const pinnedBudget = sessionPin ? Math.min(sessionPin.renderBudget, paneBudget) : null

  const [renderBudget, setRenderBudget] = useTranscriptRenderBudget({
    hasGroups,
    paneBudget,
    paneHidden,
    pinnedBudget,
    sessionKey
  })

  const {
    baselineKeys: prependBaselineKeys,
    captureBaseline: capturePrependBaseline,
    visibleRowKeysRef
  } = usePrependMeasurementKeys(sessionKey, renderBudget, structuralSignature)

  // Where to land after a prepend, in distance-from-bottom (survives the
  // height change). Shared by "Show earlier" and the budget backfill below.
  const restoreFromBottomRef = useRef<number | null>(null)
  // scrollHeight when the anchor was recorded. The restore effect below also
  // runs on commits that do not grow the content (the transcript arriving
  // under the first-paint budget; a "Show earlier" whose page comes from the
  // store a commit later); consuming the anchor there spends it as a no-op and
  // leaves the real prepend unanchored. Only a taller tree is the prepend.
  const anchorHeightRef = useRef<number | null>(null)
  // False from a session switch until the settle loop below parks the
  // transcript at its true bottom. While false, scrollTop is a way-point of a
  // load in progress, not a reading position anyone chose — never anchor to it.
  const loadSettledRef = useRef(false)
  // True while the switch settle loop is still writing scrollTop. Backfill
  // waits it out so the reveal frame only lays out the first paint.
  const settleActiveRef = useRef(false)
  // What the in-flight load is steering toward; decides whether a backfill
  // step may anchor while the load is still unsettled.
  const { applyRestoreRef, loadTargetRef, restoringReply } = useReplyRestore()
  const cancelRestoreRef = useRef<(() => void) | null>(null)
  // Pages auto-spent toward the current parked offset; reset at each park.
  const autoGrowPagesRef = useRef(0)
  // Bumped when the settle loop parks an offset, so the grow effect below
  // re-runs with fresh state even when no other dependency changed.
  const [restoreGrowTick, setRestoreGrowTick] = useState(0)
  const windowRequestRef = useRef<object | null>(null)
  const windowCommitRef = useRef<string | null>(null)
  const jumpRestoreRef = useRef<((animation: Animation) => unknown) | null>(null)
  const { smoothJumpRef, startJump } = useThreadJumpStarter({ hold, jumpRestoreRef, scrollToBottomUnlessSelecting })
  const requestToLatest = useThreadJumpToLatest({ isHistorical, returnToLatest, startJump, stopScroll })
  const isRunning = useAuiState(s => s.thread.isRunning)
  // Read by the resize-pin callback so a turn boundary doesn't rebuild its
  // scroll listener and ResizeObserver.
  const isRunningRef = useRef(isRunning)
  isRunningRef.current = isRunning
  const clearanceRef = useRef<HTMLDivElement>(null)
  // Session the settle loop last armed for, so a re-arm within the same load
  // is distinguishable from a switch to a different transcript.
  const settleKeyRef = useRef(sessionKey)

  // Record where the view should land once a prepend has grown the content,
  // measured from the BOTTOM so the added height doesn't invalidate it. A
  // bottom-pinned load anchors even before it settles: the settle loop hands
  // back at the FIRST-PAINT height, before the backfill transition commits, so
  // without an anchor that commit prepends thousands of px with nothing
  // re-pinning the view until use-stick-to-bottom's ResizeObserver catches up
  // frames later — the full-viewport lurch of #99920. An unsettled OFFSET load
  // never anchors: the settle loop is still applying the remembered offset,
  // and parks it itself on a clamped exit.
  const anchorBeforePrepend = useCallback(() => {
    const el = scrollRef.current

    if (!el || !shouldAnchorBeforePrepend(loadSettledRef.current, loadTargetRef.current)) {
      return
    }

    // Preserve bottom intent rather than a temporary gap before resize-follow.
    restoreFromBottomRef.current =
      liveScrollStateRef.current.kind === 'bottom' ? el.clientHeight : el.scrollHeight - el.scrollTop
    anchorHeightRef.current = el.scrollHeight

    if (liveScrollStateRef.current.kind !== 'bottom') {
      capturePrependBaseline()
    }
  }, [capturePrependBaseline, loadTargetRef, scrollRef])

  // Weights (part count + visible character cost) fold into the BUDGET only.
  // Group identity stays structural, so a streaming append re-runs this cheap
  // sum — not the row JSX. Settled content hits messagePaintWeight's WeakMap.
  const weightedGroups = useMemo(() => {
    const weights = weightSignature.split(',').map(w => Number(w) || 1)
    const heights = heightSignature.split(',')

    return groups.map(group => {
      const indices = group.kind === 'turn' ? group.indices : [group.index]

      return {
        ...group,
        heightWeight: turnHeightWeight(indices.map(index => heights[index])),
        weight: indices.reduce((sum, index) => sum + (weights[index] ?? 1), 0)
      }
    })
  }, [groups, heightSignature, weightSignature])

  // The turn floor and the newest-turn exemption apply to a real page only.
  // During the first-paint budget the point is a small synchronous commit;
  // forcing 8 turns into it — or a whole extra turn behind an unbudgeted
  // newest one — would put back exactly the freeze FIRST_PAINT_BUDGET exists
  // to avoid, and the rAF backfill a frame later fills them in anyway.
  //
  // On a real page the newest turn is exempt from the history budget so its
  // growing — then completed — weight never advances the cut boundary. A
  // moving cut unmounts older rows, shrinks scrollHeight, and the browser
  // clamp looks like a user scroll-up to use-stick-to-bottom.
  const weightedGroupsRef = useRef(weightedGroups)
  weightedGroupsRef.current = weightedGroups

  const fullPage = renderBudget >= paneBudget

  const rowKeys = useMemo(() => rowKeyLedger.resolve(identitySignature), [identitySignature, rowKeyLedger])

  const groupKeys = useMemo(() => groups.map(group => groupRowKey(group, rowKeys)), [groups, rowKeys])
  const budgetCut = firstVisibleGroupIndex(weightedGroups, renderBudget, fullPage ? MIN_VISIBLE_GROUPS : 0, fullPage)

  const { growBudget, hiddenCount, pinFirstMountedRow } = useNewerPagePin({
    budgetCut,
    groupKeys,
    groups: weightedGroups,
    holding: (reading || isHistorical) && !paneHidden,
    sessionKey
  })

  const hiddenCountRef = useRef(hiddenCount)
  hiddenCountRef.current = hiddenCount

  useLayoutEffect(() => {
    if (reading && !isHistorical && paneVisible) {
      pinFirstMountedRow()
    }
  }, [reading, isHistorical, paneVisible, pinFirstMountedRow])

  // Memoized for IDENTITY, not to save the slice: `rows` below keys off this
  // array, and an inline slice handed it a fresh array every render — so the
  // moment a transcript outgrew the render budget (hiddenCount > 0), every
  // streamed token rebuilt every visible row's JSX and re-rendered the whole
  // mounted transcript. Under the budget the raw `groups` identity made the
  // memo hold; heavy sessions lost it exactly when they could least afford to.
  const visibleGroups = useMemo(() => (hiddenCount > 0 ? groups.slice(hiddenCount) : groups), [groups, hiddenCount])
  const branch = useThreadBranchFork(sessionId, sessionKey, usePortalShell(), groups, hiddenCount, olderAvailable)

  useThreadBackfill({
    anchorBeforePrepend,
    hasGroups,
    hiddenCount,
    nextBudget: nextTranscriptBackfillBudget,
    paneBudget,
    renderBudget,
    scrollRef,
    setRenderBudget,
    settleActiveRef
  })

  // Where the always-rendered live tail begins. Derived from the WEIGHTED
  // groups (render cost, not turns) so the tail is a viewport's worth of content —
  // see liveTailStart. Computed once here rather than per row.
  const tailStart = useMemo(
    () => liveTailStart(hiddenCount > 0 ? weightedGroups.slice(hiddenCount) : weightedGroups),
    [weightedGroups, hiddenCount]
  )

  // Secondary windows (new-session scratch, subagent watch, cmd-click pop-out)
  // hide the titlebar tool cluster + session header, but the OS traffic lights
  // still sit in the top-left, so reserve the titlebar gap above the transcript.
  const secondaryWindow = isSecondaryWindow()

  const threadContentTopPad = secondaryWindow
    ? 'pt-[calc(var(--titlebar-height)+0.75rem)]'
    : 'pt-[calc(var(--titlebar-height)-0.5rem)]'

  const scrollSessionId = useThreadSessionScrollId(sessionId)
  const requestFromComposer = useCallback((source?: 'submit') => {
    if (source !== 'submit') {
      requestToLatest()
      return
    }

    // A local send resumes a brief look back. Never treat new output, a
    // background run, a restored position or a trip into history as a send.
    const el = scrollRef.current
    if (
      paneVisible && !isHistorical && el &&
      (hold.fold || (hold.readerScroll && shouldSnapOnRunStart(el.scrollHeight - el.clientHeight - el.scrollTop))) &&
      !hasTranscriptTextSelection(el) && !hasInlineEditor(el)
    ) {
      startJump('instant')
    }
  }, [hold, isHistorical, paneVisible, requestToLatest, scrollRef, startJump])
  useThreadBottomFollow({
    contentRef,
    isAtBottom,
    isHistorical,
    paneVisible,
    requestToLatest: requestFromComposer,
    scrollRef,
    scrollSessionId,
    scrollToBottomUnlessSelecting
  })
  useThreadEditHold(scrollRef, stopScroll)
  useThreadRunStartSnap(restoringReply, cancelRestoreRef, scrollRef, scrollToBottomUnlessSelecting)

  // Live scroll state of the CURRENT session, updated on every scroll event
  // AND on content height changes (ResizeObserver). The RO leg is what keeps
  // the recorded distance-from-bottom honest: async relayout (images,
  // highlight, the budget backfill) changes scrollHeight WITHOUT a scroll
  // event, so a scroll-only cache records a stale offset (the gap #70478's
  // review threads flagged). Both legs write stateFromMetrics(el).
  const scrollStorageKey = useThreadScrollStorageKey(sessionKey, scrollProfile)
  const restoredStorageKeyRef = useRef(scrollStorageKey)

  const liveScrollStateRef = useRef<ThreadScrollState>(THREAD_SCROLL_BOTTOM)
  // Key the restore loop has already applied to the current transcript — the
  // record gate: an instance records only the state it actually showed under
  // its own key (an empty-transcript instance still holds the PREVIOUS
  // session's live state and must not file it under the new key).
  const restoredContentKeyRef = useRef<string | null | undefined>(undefined)
  const restoreCommit = useRestoreCommitTracker(paneVisible, renderBudget, structuralSignature)

  const foldReader = useThreadResizePin({
    clearanceRef,
    hold,
    isHistorical,
    isRunningRef,
    isSelecting: hasTranscriptTextSelection,
    liveScrollStateRef,
    loadSettledRef,
    paneVisible,
    restoringReply,
    stick
  })

  useThreadScrollFlush(sessionKey, scrollStorageKey, loadSettledRef, restoredContentKeyRef, liveScrollStateRef)

  // Reset the cap and restore the remembered scroll state on mount + every
  // session switch (messages swap in place on a long-lived runtime, so
  // sessionKey is the only signal). Sessions the user left mid-read reapply
  // their visible reply or bottom distance; sticky sessions pin to the bottom.
  // The swap is multi-step and lays out over many frames; letting the library
  // follow re-pins every frame to a moving target — visible as ~10 scroll
  // jumps. Instead: quiet it, glue to the remembered target until the height
  // holds steady, then hand back (locked at the bottom, escaped at an offset).
  // Live streaming afterward uses the normal resize follow.
  //
  // `hasGroups` joins sessionKey as a dep because a COLD load changes the key
  // while the transcript is still empty and publishes messages hundreds of ms
  // later. Keyed on the switch alone the loop measured an EMPTY viewport, saw
  // a stable height in two frames, and handed back "settled" before the
  // transcript existed — so the turns painted at scrollTop 0 and only snapped
  // down once use-stick-to-bottom's ResizeObserver noticed, a full-viewport
  // lurch on every cold load. The empty→non-empty flip re-arms for the
  // transcript that actually arrived; being a boolean, it cannot re-fire on a
  // streaming append. The restore must re-run at first content too — that is
  // what `restoredContentKeyRef` gates: one restore per key AFTER its
  // transcript exists. The effect cleanup is the record point: it runs with
  // the OLD session's closure, synchronously in the commit that swaps
  // transcripts.
  useLayoutEffect(() => {
    const el = scrollRef.current

    if (!el) {
      return
    }

    // A kept-alive Bot pane can shrink its render budget or refresh messages
    // while hidden. Preserve its last visible position, not that background
    // layout, and re-arm the normal restore loop when the pane is revealed.
    // The outgoing visible effect's cleanup has already saved its position.
    if (!paneVisible) {
      loadSettledRef.current = false
      restoredContentKeyRef.current = null
      restoreFromBottomRef.current = null

      return
    }

    // Cleanup belongs to the subscription owner, not the newly active globals.
    const storageKey = scrollStorageKey
    const sessionSwitched = settleKeyRef.current !== sessionKey || restoredStorageKeyRef.current !== storageKey
    restoredStorageKeyRef.current = storageKey

    const plan = planThreadScrollRestore(
      sessionSwitched ? undefined : restoredContentKeyRef.current,
      sessionKey,
      hasGroups,
      loadSettledRef.current
    )

    restoredContentKeyRef.current = plan.gate

    // Record only states that were actually shown under this key: the gate
    // equals this closure's sessionKey exactly when this instance restored
    // content (cleanups run before the next instance's effect, so a later
    // cold-switch instance clearing the ref can't spoof it). An
    // empty-transcript instance still holds the PREVIOUS session's live state,
    // which must not be filed under this key. And only SETTLED states: mid-
    // settle the ref holds transient clamped metrics (the loop writing targets
    // into a still-arriving transcript), and persisting those would corrupt
    // the session's real reading position.
    const record = () => {
      if (sessionKey && loadSettledRef.current && restoredContentKeyRef.current === sessionKey) {
        saveThreadScrollPosition(sessionKey, liveScrollStateRef.current, storageKey)
      }
    }

    if (plan.cold) {
      // Cold switch: transcript not landed yet (or emptied for a reload). The
      // DOM collapse clamps scrollTop to garbage, so forget the restore gate —
      // when content (re)arrives, reapply from memory. The previous session's
      // real state was already recorded by its own cleanup just before this.
      // Whatever anchor exists was measured against the tree that just
      // collapsed (the OUTGOING transcript, or stale rows shown under this key
      // before the swap) and would re-pin the arriving one to garbage. The
      // re-arm below restores from the remembered position instead.
      loadSettledRef.current = false
      settleKeyRef.current = sessionKey
      restoreFromBottomRef.current = null

      return record
    }

    if (!plan.restore) {
      // Same key, already settled: the restore is done, keep recording only.
      return record
    }

    const remembered = sessionKey ? getThreadScrollPosition(sessionKey, storageKey) : undefined
    let target = remembered ?? THREAD_SCROLL_BOTTOM

    // The previous session's parting state must not leak into this one: from
    // here every scroll/RO event describes the restored session.
    hold.set(target.kind === 'offset')
    liveScrollStateRef.current = target
    loadTargetRef.current = target

    stopScroll()

    // Every scrollTop this effect writes is read back here, so the `scroll`
    // event it fires is recognised as ours below and cannot cancel the restore.
    let ownScrollTop: number | null = null

    /** Apply the restore target; returns the top it applied, or null when the hold kept it back. */
    const applyTarget = (node: HTMLElement, metrics?: { clientHeight: number; scrollHeight: number }) => {
      if ((hold.active && target.kind === 'bottom') || hasInlineEditor(node)) {
        return null
      }
      const box = metrics ?? { clientHeight: node.clientHeight, scrollHeight: node.scrollHeight }
      // Record the same clamped top the browser will report in its scroll
      // event. A temporarily unreachable reply can still land on resize.
      const desired = readingAnchorTop(node, target) ?? threadScrollTargetTop(target, box)
      const top = Math.max(0, Math.min(box.scrollHeight - box.clientHeight, desired))

      // One geometry read, then a write only when the viewport is actually off
      // target. Reading scrollTop back after the write forced a second layout
      // on every settle frame. Subpixel quantization stays inside the epsilon
      // the scroll handler already treats as "ours".
      if (Math.abs(node.scrollTop - top) > SCROLL_TARGET_EPSILON_PX) {
        node.scrollTop = top
      }

      ownScrollTop = top

      return top
    }

    // One geometry read for the initial glue, reused as the post-settle resize baseline. Reading
    // it again after holdSessionSwitching would lay out the styles that hold just invalidated, and
    // the baseline must describe the frame before the switch mask (HADESK-1008).
    const initialMetrics = readThreadScrollResizeMetrics(el, clearanceRef.current)
    const initialAppliedTop = applyTarget(el, initialMetrics)
    const initialScrollTop = initialAppliedTop ?? el.scrollTop
    restoreCommit.markApplied(initialMetrics.scrollHeight)

    applyRestoreRef.current = () => {
      applyTarget(el)
    }

    loadSettledRef.current = false
    // The rows are in and about to be glued to their target: theme CSS may
    // hide this phase (data-session-switching) so the jump never paints.
    const releaseSwitching = holdSessionSwitching(el)

    // An anchor captured for the OUTGOING transcript must not be applied to
    // this one — a switch owns the position outright. The empty→non-empty
    // re-arm is the SAME load, whose in-flight anchor is still correct.
    if (sessionSwitched) {
      settleKeyRef.current = sessionKey
      restoreFromBottomRef.current = null
    }

    let frame = 0
    let stableFrames = 0
    let lastHeight = -1

    settleActiveRef.current = true

    const settle = () => {
      const node = scrollRef.current

      if (!node) {
        settleActiveRef.current = false

        return
      }

      const clientHeight = node.clientHeight
      const height = node.scrollHeight

      // An offset deeper than the mounted tree cannot become stable by waiting:
      // the backfill that would cover it does not run while this loop still
      // owns the frame. Park it on this frame instead of burning the 15-frame
      // cap against a height that cannot change.
      const clamped = target.kind === 'offset' && target.fromBottom > Math.max(0, height - clientHeight)

      stableFrames = height === lastHeight && !clamped ? stableFrames + 1 : 0
      lastHeight = height
      const appliedTop = applyTarget(node, { clientHeight, scrollHeight: height })

      // A running bottom target never reaches a stable height: every streamed
      // token grows scrollHeight. Waiting for stability kept the paint mask
      // (data-session-switching) over a visibly streaming chat for the whole
      // frame cap (~270–500 ms) — HADESK-620. The initial apply already glued
      // the viewport to the bottom; release after that first frame and let
      // bottom-follow handle the growth.
      if (frame === 0 && target.kind === 'bottom' && isRunningRef.current) {
        releaseSwitching()
      }

      // One confirming frame is enough once backfill waits for settle. Two
      // extra equal-height frames were another full layout of the transcript.
      if (clamped || stableFrames >= 1 || ++frame > 15) {
        settleActiveRef.current = false

        if (target.kind === 'bottom') {
          // Lock stick-to-bottom before releasing the mask to avoid flushing style.
          if (appliedTop !== null) {
            void scrollToBottomUnlessSelecting('instant')
          }
          loadSettledRef.current = true
          releaseSwitching()
        } else if (clamped) {
          releaseSwitching()
          // Content hasn't finished arriving (the backfill transition is still
          // rendering). Park the offset in the anchor so the restore effect
          // re-applies it the moment the taller tree lands — otherwise the
          // view is stranded at the clamped position. Keep loadSettled false:
          // anchorBeforePrepend skips while unsettled, so the parked offset
          // can't be overwritten by a mid-load anchor measurement. The restore
          // effect flips settled once it consumes the parked value.
          restoreFromBottomRef.current = target.fromBottom + clientHeight
          anchorHeightRef.current = height
          // Wake paging even when the current render budget has stopped growing.
          autoGrowPagesRef.current = 0
          setRestoreGrowTick(tick => tick + 1)
        } else {
          releaseSwitching()
          loadSettledRef.current = true
        }

        return
      }

      rafId = requestAnimationFrame(settle)
    }

    let rafId = requestAnimationFrame(settle)

    // Quiet frames are not layout completion: deferred Markdown and intrinsic
    // row measurements can change height after the initial settle. Retain the
    // restored target through those resizes until input or a live run takes over.
    // Bottom needs the same protection: the library follows on the next frame,
    // but a switch in this frame would otherwise persist the temporary gap.
    const restoreResizeMetrics = () => readThreadScrollResizeMetrics(el, clearanceRef.current)

    let lastRestoreMetrics = initialMetrics

    const resizeObserver = new ResizeObserver(() => {
      const next = restoreResizeMetrics()
      const previous = lastRestoreMetrics
      lastRestoreMetrics = next

      // A smooth jump owns scrollTop through the library's spring. Pinning
      // here would teleport past the animation; the library's own resize
      // follow takes over once the jump settles.
      if (smoothJumpRef.current > 0) {
        return
      }

      // ResizeObserver runs before paint; waiting for the next settle rAF
      // exposes a frame at the old offset when deferred markdown grows.
      // Once settled, only a transcript-row height change may re-pin — for a
      // bottom target too: a composer-only resize (every keystroke) used to
      // yank a view the user had moved away from the bottom back down.
      if (!loadSettledRef.current || shouldReapplyFrozenThreadScrollOffset(target, true, previous, next)) {
        // Hand `next` to applyTarget so it does not re-read the box, and classify the state from
        // the same metrics. ThreadScrollStateFromMetrics(el) re-read clientHeight/scrollHeight
        // right after scrollTop was written — a third layout per resize (HADESK-1008).
        const appliedTop = applyTarget(el, next)
        liveScrollStateRef.current = threadScrollStateFromMetrics(
          { ...next, scrollTop: appliedTop ?? el.scrollTop },
          hold.active ? threadScrollEndTolerance() : undefined,
          target
        )
      }
    })

    if (contentRef.current) {
      resizeObserver.observe(contentRef.current)
    }

    let restoreActive = true

    const cancelRestore = () => {
      restoreActive = false
      applyRestoreRef.current = null
      resizeObserver.disconnect()
      cancelAnimationFrame(rafId)
      // The cancelled frame was the settle: without this, backfill keeps
      // waiting on it for 20 frames a step.
      settleActiveRef.current = false
      releaseSwitching()

      if (loadSettledRef.current) {
        return
      }

      // Input wins even at a clamped top, where no scroll event fires.
      stopScroll()
      loadSettledRef.current = true
      liveScrollStateRef.current = threadScrollStateFromMetrics(el, hold.active ? threadScrollEndTolerance() : undefined)
      restoreFromBottomRef.current = el.scrollHeight - el.scrollTop
    }

    cancelRestoreRef.current =
      target.kind === 'offset'
        ? cancelRestore
        : () => {
            restoreActive = false
            resizeObserver.disconnect()
            // Streaming / timeline reveal took the transcript over. The mask
            // existed to hide this restore; it must not outlive it.
            releaseSwitching()
          }

    const onWheel = (event: WheelEvent) => {
      resizeObserver.disconnect()

      // A wheel/trackpad scroll-up is explicit reading intent. Break the
      // bottom-follow synchronously, before a same-frame content resize can
      // ask use-stick-to-bottom to re-pin while its delayed scroll handler
      // still considers the thread locked.
      if (event.deltaY < 0) {
        stopScroll()
      }

      if (event.deltaY !== 0) {
        cancelRestore()
      }
    }

    // While the spring writes scrollTop, the browser reports each downward step
    // as a scroll event. That is our animation, not the user; cancelling restore
    // on frame 1 would drop resize protection for the rest of the jump. An
    // upward move is a genuine takeover (wheel/touch/key/scrollbar) and still
    // cancels — the library's own scroll handler stops the animation too.
    // Reuse the scrollTop captured before holdSessionSwitching so registering
    // the scroll listener does not force a style/layout flush after masking.
    let lastObservedScrollTop = initialScrollTop

    const onScroll = () => {
      const nextScrollTop = el.scrollTop
      const previousScrollTop = lastObservedScrollTop
      lastObservedScrollTop = nextScrollTop

      if (!restoreActive || ownScrollTop === null) {
        return
      }

      // The programmatic write already recorded its target. A quantized
      // scrollTop is still ours; recomputing the target first read
      // scrollHeight again and forced layout on every switch frame. A write
      // outside applyTarget (for example, bottom-follow growth)
      // still lands on the target, so that check stays as the fallback.
      if (
        Math.abs(nextScrollTop - ownScrollTop) <= SCROLL_TARGET_EPSILON_PX ||
        nextScrollTop === threadScrollTargetTop(target, el)
      ) {
        return
      }

      if (smoothJumpRef.current > 0 && nextScrollTop >= previousScrollTop) {
        return
      }

      cancelRestore()
    }

    const onPointerDown = () => {
      if (smoothJumpRef.current > 0) {
        stopScroll()
      }

      cancelRestore()
    }

    const onTouchStart = () => {
      if (smoothJumpRef.current === 0) {
        return
      }

      stopScroll()
      cancelRestore()
    }

    const onKeyDown = (event: KeyboardEvent) => {
      if (smoothJumpRef.current > 0 && SMOOTH_JUMP_TAKEOVER_KEYS[event.key]) {
        stopScroll()
      }

      cancelRestore()
    }

    jumpRestoreRef.current = (animation: Animation) => {
      cancelRestore()
      // A jump replaces reading intent, including an in-flight prepend anchor.
      // Re-arm resize protection: deferred markdown may grow after this click.
      target = THREAD_SCROLL_BOTTOM
      loadTargetRef.current = target
      restoreFromBottomRef.current = null
      liveScrollStateRef.current = target
      restoreActive = true

      const instant = animation === 'instant'

      // The library owns scrollTop for a smooth jump. A mid-jump commit must
      // not start a second spring competing with the one already running; the
      // armed jump's resize protection only re-pins after it settles.
      applyRestoreRef.current = () => {
        if (!instant && smoothJumpRef.current > 0) {
          return
        }

        applyTarget(el)
      }

      loadSettledRef.current = true

      if (instant) {
        applyTarget(el)
      }

      if (contentRef.current) {
        // Observe below starts from the CURRENT metrics: a stale pre-jump
        // measurement would make the first callback look like growth and snap.
        lastRestoreMetrics = restoreResizeMetrics()
        resizeObserver.observe(contentRef.current)
      }

      return scrollToBottomUnlessSelecting({ animation })
    }

    el.addEventListener('wheel', onWheel, { passive: true })
    el.addEventListener('scroll', onScroll, { passive: true })
    el.addEventListener('pointerdown', onPointerDown, { passive: true })
    el.addEventListener('touchstart', onTouchStart, { passive: true })
    el.addEventListener('keydown', onKeyDown)

    return () => {
      cancelRestoreRef.current = null
      applyRestoreRef.current = null
      resizeObserver.disconnect()
      jumpRestoreRef.current = null
      el.removeEventListener('wheel', onWheel)
      el.removeEventListener('scroll', onScroll)
      el.removeEventListener('pointerdown', onPointerDown)
      el.removeEventListener('touchstart', onTouchStart)
      el.removeEventListener('keydown', onKeyDown)
      cancelAnimationFrame(rafId)
      settleActiveRef.current = false
      releaseSwitching()
      record()
    }
  }, [
    applyRestoreRef,
    contentRef,
    hasGroups,
    hold,
    loadTargetRef,
    paneVisible,
    restoreCommit,
    scrollRef,
    scrollStorageKey,
    scrollToBottomUnlessSelecting,
    sessionKey,
    smoothJumpRef,
    stopScroll
  ])

  useFirstPaintFill(paneVisible && hiddenCount > 0 && structuralSignature, { initialScrollHeight: restoreCommit.readAppliedScrollHeight, loadSettledRef, loadTargetRef, paneBudget, renderBudget, scrollRef, setRenderBudget })
  useThreadLoadingMask(scrollRef, paneVisible, sessionLoading)
  useRunningRestore(isRunning, hasGroups, sessionKey, restoringReply, cancelRestoreRef)

  useWindowRequestReset(windowRequestRef, windowCommitRef, paneVisible, scrollStorageKey, sessionKey)

  const releaseParkedRestore = useCallback(() => {
    if (!loadSettledRef.current && restoreFromBottomRef.current != null) {
      cancelRestoreRef.current?.()
      restoreFromBottomRef.current = null
    }
  }, [])

  const growWindow = useCallback(async () => {
    if (!paneVisible || windowRequestRef.current || windowCommitRef.current != null) {
      return
    }

    const request = {}
    windowRequestRef.current = request
    let captured = false

    try {
      const applied = await expandWindow(() => {
        if (windowRequestRef.current !== request) {
          return
        }

        captured = true
        windowCommitRef.current = structuralSignature
        anchorBeforePrepend()
        setRenderBudget(budget => growBudget(budget, paneBudget))
      })

      if (windowRequestRef.current === request) {
        if (applied === false || !captured) {
          windowCommitRef.current = null
          releaseParkedRestore()
        } else {
          autoGrowPagesRef.current += 1
        }
      }
    } catch {
      // The existing Show earlier button remains the explicit retry path.
      if (windowRequestRef.current === request) {
        windowCommitRef.current = null
        releaseParkedRestore()
      }
    } finally {
      if (windowRequestRef.current === request) {
        windowRequestRef.current = null
        setRestoreGrowTick(tick => tick + 1)
      }
    }
  }, [
    anchorBeforePrepend,
    expandWindow,
    growBudget,
    paneBudget,
    paneVisible,
    releaseParkedRestore,
    setRenderBudget,
    structuralSignature
  ])

  useTurnStartBackfill({ expandWindow, groups, growWindow, isHistorical, paneVisible, olderAvailable, sessionKey, structure: structuralSignature, tick: restoreGrowTick, windowRequestRef })

  // Prepend an older page while preserving the on-screen position: the reader is scrolled up, so the
  // stick-to-bottom lock won't fight it. Spend the materialized DOM page before the session store (#55191).
  const showEarlier = useCallback(() => {
    const action = resolveShowEarlierAction(hiddenCount, olderAvailable)

    if (!action) {
      return
    }

    if (action === 'window') {
      void growWindow()
    } else {
      anchorBeforePrepend()
      setRenderBudget(budget => growBudget(budget, paneBudget))
    }
  }, [anchorBeforePrepend, growBudget, growWindow, hiddenCount, olderAvailable, paneBudget, setRenderBudget])

  const { showNewer } = useTranscriptEdgePaging({
    scrollRef,
    sessionKey,
    paneVisible,
    hiddenCount,
    olderAvailable,
    isAtBottom,
    isHistorical,
    newerAvailable,
    loadSettledRef,
    restoreFromBottomRef,
    cancelRestoreRef,
    stopScroll,
    showEarlier,
    expandNewerWindow,
    requestToLatest,
    onNewerRequested: pinFirstMountedRow
  })

  useTimelineReveal({
    viewport: scrollRef,
    groups: weightedGroups,
    hiddenCount,
    renderBudget,
    olderAvailable,
    expandWindow,
    sessionKey,
    revealBudget: budget => setRenderBudget(current => Math.max(current, budget)),
    prepare: () => {
      cancelRestoreRef.current?.()
      applyRestoreRef.current = null
      restoreFromBottomRef.current = null
      loadSettledRef.current = true
      stopScroll()
    }
  })

  useLayoutEffect(() => {
    const appliedInCommit = restoreCommit.takeApplied()
    const capturedAnchor = restoreFromBottomRef.current

    if (windowCommitRef.current === structuralSignature) {
      return
    }

    windowCommitRef.current = null

    const el = scrollRef.current
    const restoreFromBottom = resolvePrependAnchorLanding(capturedAnchor, liveScrollStateRef.current, el, { settled: loadSettledRef.current, target: loadTargetRef.current })

    if (!appliedInCommit && paneVisible && (restoreFromBottom == null || liveScrollStateRef.current.kind === 'bottom')) {
      applyRestoreRef.current?.()
    }

    if (
      el &&
      restoreFromBottom != null &&
      el.scrollHeight > (anchorHeightRef.current ?? 0) &&
      el.scrollHeight >= restoreFromBottom
    ) {
      return applyOrDeferPrependRestore({
        applyRestoreRef,
        capturedAnchor,
        el,
        loadSettledRef,
        restoreFromBottom,
        restoreFromBottomRef
      })
    }
    // renderBudget covers DOM pages; groups.length covers store-window expands.
  }, [applyRestoreRef, loadTargetRef, scrollRef, renderBudget, restoreCommit, structuralSignature, paneVisible])

  // Regrow toward a parked reading offset through the existing paging path.
  // Keep its target intact until reachable; exhaustion releases it at the
  // nearest available position rather than leaving restoration stuck forever.
  useLayoutEffect(() => {
    const el = scrollRef.current
    const restoreFromBottom = restoreFromBottomRef.current

    if (!el || restoreFromBottom == null || el.scrollHeight >= restoreFromBottom) {
      return
    }

    if (isScrollbarThumbDragging(el)) {
      return onceScrollbarThumbDragEnd(el, () => setRestoreGrowTick(tick => tick + 1))
    }

    // Wait for the stepped backfill to top out first: while it is still
    // climbing the tree may cover the offset on its own, and racing it would
    // only hoard pages. A hidden pane stays put entirely — its budget is
    // clamped to the live tail and the reveal re-runs this effect.
    if (renderBudget < paneBudget || !paneVisible) {
      return
    }

    const action = resolveShowEarlierAction(hiddenCount, olderAvailable)

    if (!action || autoGrowPagesRef.current >= PARKED_OFFSET_MAX_PAGES) {
      releaseParkedRestore()

      return
    }

    if (windowRequestRef.current) {
      return
    }

    if (action === 'window') {
      void growWindow()
    } else {
      autoGrowPagesRef.current += 1
      startTransition(() => setRenderBudget(budget => growBudget(budget, paneBudget)))
    }
  }, [
    restoreGrowTick,
    scrollRef,
    renderBudget,
    groups.length,
    hiddenCount,
    olderAvailable,
    paneBudget,
    growBudget,
    growWindow,
    paneVisible,
    releaseParkedRestore,
    setRenderBudget
  ])

  // The row array is memoized on the inputs the rows actually read. This
  // component re-renders on every isAtBottom flip — and use-stick-to-bottom
  // flips it from a ResizeObserver, so a sidebar DRAG re-renders this list per
  // frame. Without the memo, the inline .map() rebuilt every row's JSX each
  // time, and rebuilt children re-render their whole subtree even when nothing
  // changed (measured live: 865 wasted Block renders in one drag, walked to
  // "MessageRenderBoundary (children only)" by explain()). With it, React
  // bails out on element identity and a scroll flip re-renders nothing below.
  const rows = useMemo(() => {
    const keys: string[] = []

    const rendered = visibleGroups.map((group, indexInVisible) => {
      const key = groupRowKey(group, rowKeys)
      keys.push(key)
      const measuringPrepend = prependBaselineKeys !== null && !prependBaselineKeys.has(key)
      const heightWeight = weightedGroupsRef.current[hiddenCountRef.current + indexInVisible]?.heightWeight ?? group.weight

      return (
        <TurnRow
          components={components}
          estimatedHeightPx={estimateGroupIntrinsicHeightPx(heightWeight)}
          group={group}
          key={key}
          resetKey={structuralSignature}
          rowKey={key}
          virtualized={!measuringPrepend && indexInVisible < tailStart}
        />
      )
    })

    visibleRowKeysRef.current = keys

    return spliceBranchForkMarker(rendered, branch.fork, branch.visibleIndex)
  }, [branch.fork, branch.visibleIndex, components, prependBaselineKeys, rowKeys, structuralSignature, tailStart, visibleGroups, visibleRowKeysRef])
  const followingBottom = isAtBottom && !isHistorical
  const promptEdgeRef = useRef<HTMLDivElement>(null)
  const wheelShieldRef = useRef<HTMLDivElement>(null)
  const releaseBusy = () =>
    isScrollbarThumbDragging(scrollRef.current) ||
    isScrollbackReleaseBusy(loadSettledRef, restoreFromBottomRef, windowRequestRef, scrollRef)
  useScrollbackRelease({ followingBottom, isBusy: releaseBusy, paneBudget, paneVisible, renderBudget, setRenderBudget })
  useMessagesBelow({ contentRef, scrollRef, isAtBottom, paneVisible, rows, sessionKey, sessionId: scrollSessionId })
  useStickyPromptClip({ contentRef, edgeRef: promptEdgeRef, scrollRef, paneVisible, rows })
  useWheelScrollHoverRest({ shieldRef: wheelShieldRef, scrollRef, paneVisible })

  return (
    <div
      className="relative min-h-0 max-w-full overflow-hidden contain-[layout_paint]"
      style={viewportStyle(clampToComposer, secondaryWindow)}
    >
      <WorkFoldAnchor reader={foldReader} running={isRunning} session={sessionKey} />
      {secondaryWindow && <SecondaryTitlebarStrip />}
      <div
        className="size-full overflow-x-hidden overflow-y-auto overscroll-contain"
        data-following={followingBottom ? 'true' : 'false'}
        data-slot="aui_thread-viewport"
        ref={scrollRef as React.RefCallback<HTMLDivElement>}
      >
        <div
          className={cn(
            'relative mx-auto flex min-h-full w-full max-w-(--composer-width) min-w-0 flex-col px-6',
            renderEmpty ? 'py-8' : threadContentTopPad
          )}
          data-slot="aui_thread-content"
          ref={contentRef as React.RefCallback<HTMLDivElement>}
        >
          <TranscriptEdgeButton
            label={t.assistant.thread.showEarlier}
            marginClass="mb-(--conversation-turn-gap)"
            onClick={showEarlier}
            visible={!renderEmpty && (hiddenCount > 0 || olderAvailable)}
          />
          <TranscriptOpening callLines={!(hiddenCount > 0 || olderAvailable)} fork={branch.fork} renderEmpty={renderEmpty} />
          {renderEmpty ? (
            <div className="grid flex-1 grid-rows-[minmax(0,1fr)_auto] gap-(--conversation-turn-gap)">{emptyPlaceholder}</div>
          ) : (
            <TranscriptRows ledger={rowKeyLedger} onFoldToggle={onFoldToggle}>
              {branch.fork == null ? (
                <TranscriptWindowRows
                  pinVersion={pinVersion}
                  renderBudget={renderBudget}
                  rows={rows}
                  scrollRef={scrollRef}
                  sessionKey={sessionKey}
                />
              ) : (
                rows
              )}
            </TranscriptRows>
          )}
          <TranscriptEdgeButton
            label={t.assistant.thread.showNewer}
            marginClass="mt-(--conversation-turn-gap)"
            onClick={showNewer}
            visible={!renderEmpty && isHistorical && newerAvailable}
          />
          <PendingApprovalStack />
          {!renderEmpty && loadingIndicator}
          <ThreadComposerClearance clearanceRef={clearanceRef} visible={!renderEmpty && Boolean(clampToComposer)} />
          <div
            aria-hidden="true"
            className="pointer-events-none z-30 hidden"
            data-slot="aui_wheel-scroll-shield"
            ref={wheelShieldRef}
          />
        </div>
      </div>
      <div aria-hidden="true" className="hidden" data-slot="aui_sticky-prompt-edge" ref={promptEdgeRef} />
    </div>
  )
}

export const ThreadMessageList = memo(ThreadMessageListInner)
