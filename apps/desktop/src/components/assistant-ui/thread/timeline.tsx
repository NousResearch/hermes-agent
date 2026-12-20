import { useAui, useAuiState } from '@assistant-ui/react'
import { useStore } from '@nanostores/react'
import { type FC, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useSessionView } from '@/app/chat/session-view'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { hasNativeResizeObserver } from '@/lib/native-observer'
import { useStoreSelector } from '@/lib/use-session-slice'
import { $hideThreadTimeline } from '@/store/thread-timeline'

import { messageContentText } from './content'
import {
  deriveTimelineEntries,
  EARLIER_TIMELINE_ID,
  sameTimelineEntries,
  TIMELINE_REVEAL_EVENT,
  type TimelineEntry,
  type TimelineRevealRequest,
  type TimelineSourceMessage
} from './timeline-data'
import { createTimelinePositionReader } from './timeline-position'
import { TimelineRail } from './timeline-rail'
import { useTranscriptWindow } from './transcript-window'
import { useTimelineHistory } from './use-timeline-history'

const VIEWPORT = '[data-slot="aui_thread-viewport"]'

/** How long a wheel or touch scroll keeps the resting-hidden rail visible. */
const SCROLL_REVEAL_MS = 900

/** A kept-alive neighbor must never receive this rail's navigation. */
export const ownViewport = (root: HTMLElement | null): HTMLElement | null =>
  (root?.closest('[data-session-anchor]') ?? document).querySelector<HTMLElement>(VIEWPORT)

/** Hidden rails do not subscribe to streaming messages or measure layout. */
export const ThreadTimeline: FC = () => {
  const paneVisible = usePaneVisible()
  const hidden = useStore($hideThreadTimeline)

  return paneVisible && !hidden ? <ActiveThreadTimeline /> : null
}

const ActiveThreadTimeline: FC = () => {
  const view = useSessionView()
  const { t } = useI18n()
  const history = useTranscriptWindow()
  const historyIndex = useTimelineHistory()
  const { entries: indexedEntries, complete: indexComplete, failed: indexFailed, loadMore } = historyIndex
  const aui = useAui()
  const auiRef = useRef(aui)
  auiRef.current = aui

  // The store contains older prompts even when the runtime/DOM only paints a tail.
  // Read text only when user IDs change, never for assistant streaming deltas.
  const storeIds = useStoreSelector(view.$messages, messages =>
    messages
      .filter(m => m.role === 'user')
      .map(m => m.id)
      .join('\n')
  )

  const runtimeIds = useAuiState(s =>
    s.thread.messages
      .filter(m => m.role === 'user')
      .map(m => m.id)
      .join('\n')
  )

  const previous = useRef<TimelineEntry[]>([])

  const entries = useMemo(() => {
    const all = view.$messages.get()

    const rows: TimelineSourceMessage[] = all.length
      ? all
          .filter(m => m.role === 'user')
          .map(m => ({ id: m.id, rowId: m.rowId, role: m.role, text: messageContentText(m.parts) }))
      : auiRef.current
          .thread()
          .getState()
          .messages.filter(m => m.role === 'user')
          .map(m => ({ id: m.id, role: m.role, text: messageContentText(m.content) }))

    const next = deriveTimelineEntries(rows)

    if (sameTimelineEntries(previous.current, next)) {
      return previous.current
    }

    previous.current = next

    return next
    // The IDs are the change signal; the source messages are read only here.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [storeIds, runtimeIds, view])

  const railEntries = useMemo(() => {
    const indexed = indexedEntries ?? []

    const selected = history.isHistorical
      ? deriveTimelineEntries(
          (history.currentMessages ?? []).map(message => ({
            id: message.id,
            rowId: message.rowId,
            role: message.role,
            text: messageContentText(message.parts)
          }))
        )
      : []

    const loaded = new Map(
      [...entries, ...selected].filter(entry => entry.rowId !== undefined).map(entry => [entry.rowId, entry])
    )

    const seen = new Set(indexed.map(entry => entry.rowId))

    const merged = [
      ...indexed.map(entry => loaded.get(entry.rowId) ?? entry),
      ...entries.filter(entry => entry.rowId === undefined || !seen.has(entry.rowId))
    ]

    return (history.olderAvailable || indexedEntries) && !indexComplete
      ? [{ id: EARLIER_TIMELINE_ID, preview: t.assistant.thread.showEarlier }, ...merged]
      : merged
  }, [
    entries,
    indexedEntries,
    indexComplete,
    history.olderAvailable,
    history.currentMessages,
    history.isHistorical,
    t.assistant.thread.showEarlier
  ])

  const root = useRef<HTMLDivElement>(null)
  const jumpFrame = useRef(0)
  const pending = useRef<AbortController | null>(null)
  // The viewport the pending jump marked. An unmount clears `root` before the
  // cleanup runs, and ownViewport(null) would then name another pane's viewport.
  const marked = useRef<HTMLElement | null>(null)
  const [activeIndex, setActiveIndex] = useState(0)
  const [loadingId, setLoadingId] = useState<string | null>(null)

  const cancelJump = useCallback(() => {
    pending.current?.abort()
    pending.current = null
    cancelAnimationFrame(jumpFrame.current)
    delete marked.current?.dataset.timelineJumping
    marked.current = null
    setLoadingId(null)
  }, [])

  useEffect(() => cancelJump, [cancelJump, view])

  const jump = useCallback(
    async (id: string) => {
      cancelJump()

      if (id === EARLIER_TIMELINE_ID && indexedEntries && !indexComplete && !indexFailed) {
        await loadMore()

        return
      }

      const viewport = ownViewport(root.current)

      if (!viewport) {
        return
      }

      const controller = new AbortController()
      pending.current = controller
      marked.current = viewport
      viewport.dataset.timelineJumping = 'true'

      // A replaced jump resumes after its successor marked the viewport, and
      // cancelJump already cleared the marker for it: only the jump that still
      // owns `pending` may release it.
      const releaseMarker = () => {
        if (pending.current === controller) {
          delete viewport.dataset.timelineJumping
        }
      }

      setLoadingId(id)
      triggerHaptic('selection')

      try {
        // The list owns loading and render budgets. Request it on THIS viewport,
        // then wait for its commit rather than clicking a translated button label.
        const revealed = await new Promise<string | false>(resolve => {
          let settled = false

          const finish = (value: string | false) => {
            if (settled) {
              return
            }

            settled = true
            clearTimeout(timeout)
            resolve(value)
          }

          const timeout = window.setTimeout(() => finish(false), 15000)
          controller.signal.addEventListener('abort', () => finish(false), { once: true })

          const detail: TimelineRevealRequest = {
            id,
            rowId: railEntries.find(entry => entry.id === id)?.rowId,
            signal: controller.signal,
            complete: finish
          }

          viewport.dispatchEvent(new CustomEvent(TIMELINE_REVEAL_EVENT, { detail }))
        })

        if (!revealed || controller.signal.aborted) {
          releaseMarker()

          return
        }

        const node = viewport.querySelector<HTMLElement>(`[data-message-id="${CSS.escape(revealed)}"]`)

        if (!node) {
          releaseMarker()

          return
        }

        const start = viewport.scrollTop
        const turn = node.closest<HTMLElement>('[data-slot="aui_turn-pair"]') ?? node

        const destination = Math.max(
          0,
          start + turn.getBoundingClientRect().top - viewport.getBoundingClientRect().top - 8
        )

        const duration = matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 170
        const began = performance.now()

        const step = (now: number) => {
          if (controller.signal.aborted) {
            return
          }

          const progress = duration ? Math.min(1, (now - began) / duration) : 1
          viewport.scrollTop = start + (destination - start) * (1 - (1 - progress) ** 3)

          if (progress < 1) {
            jumpFrame.current = requestAnimationFrame(step)
          } else {
            // Keep the marker across one animation frame so the browser's async
            // `scroll` event for the final scrollTop write still sees it and
            // does not auto-page Show earlier on landing at scrollTop 0.
            jumpFrame.current = requestAnimationFrame(releaseMarker)
          }
        }

        jumpFrame.current = requestAnimationFrame(step)
      } finally {
        if (pending.current === controller) {
          setLoadingId(null)
        }
      }
    },
    [cancelJump, indexedEntries, indexComplete, indexFailed, loadMore, railEntries]
  )

  // One identity across renders, so a tick that did not change does not re-render (timeline-rail).
  const jumpTo = useCallback((id: string) => void jump(id), [jump])

  useEffect(() => {
    const viewport = ownViewport(root.current)

    if (!viewport) {
      return
    }

    let frame = 0
    const indexes = new Map(railEntries.map((entry, index) => [entry.id, index]))
    const position = createTimelinePositionReader(viewport, indexes)

    const compute = () => {
      if (frame) {
        cancelAnimationFrame(frame)
        frame = 0
      }

      if (viewport.dataset.following === 'true' && !history.isHistorical) {
        setActiveIndex(Math.max(0, railEntries.length - 1))

        return
      }

      setActiveIndex(position.read())
    }

    const schedule = () => {
      if (!frame) {
        frame = requestAnimationFrame(compute)
      }
    }

    const observer = new MutationObserver(records => {
      position.invalidate(records)
      schedule()
    })

    const nativeRO = hasNativeResizeObserver()
    const content = viewport.querySelector('[data-slot="aui_thread-content"]')
    // Inside native ResizeObserver, Blink has already finished layout for the
    // frame; computing directly avoids forcing a dirty-DOM rAF reflow on reveal.
    const resize = new ResizeObserver(nativeRO ? compute : schedule)

    if (content) {
      observer.observe(content, {
        childList: true,
        subtree: true,
        attributes: true,
        attributeFilter: ['data-message-id']
      })
      resize.observe(content)
    }

    resize.observe(viewport)
    viewport.addEventListener('scroll', schedule, { passive: true })
    viewport.addEventListener('wheel', cancelJump, { passive: true })

    if (!nativeRO) {
      schedule()
    }

    return () => {
      cancelAnimationFrame(frame)
      observer.disconnect()
      resize.disconnect()
      viewport.removeEventListener('scroll', schedule)
      viewport.removeEventListener('wheel', cancelJump)
    }
  }, [cancelJump, railEntries, history.isHistorical])

  // The user moving through the transcript shows the rail for a moment (the redesign keeps it out of
  // sight at rest; redesign.css). Wheel and touch only: a streaming reply's own follow-scroll is not
  // the user looking for a turn.
  useEffect(() => {
    const viewport = ownViewport(root.current)
    const rail = root.current

    if (!viewport || !rail) {
      return
    }

    let timer = 0

    const reveal = () => {
      rail.dataset.scrolling = ''
      window.clearTimeout(timer)
      timer = window.setTimeout(() => delete rail.dataset.scrolling, SCROLL_REVEAL_MS)
    }

    viewport.addEventListener('wheel', reveal, { passive: true })
    viewport.addEventListener('touchmove', reveal, { passive: true })

    return () => {
      window.clearTimeout(timer)
      delete rail.dataset.scrolling
      viewport.removeEventListener('wheel', reveal)
      viewport.removeEventListener('touchmove', reveal)
    }
  }, [railEntries.length])

  if (!railEntries.length) {
    return null
  }

  return (
    <div
      aria-label="Conversation timeline"
      data-slot="thread-timeline"
      data-suppress-pane-reveal=""
      ref={root}
      role="navigation"
      style={{
        position: 'absolute',
        right: 'var(--thread-timeline-inset, 0px)',
        top: '50%',
        transform: 'translateY(-50%)',
        zIndex: 40,
        pointerEvents: 'auto',
        height: `min(${railEntries.length * 0.4375}rem, 50%)`
      }}
    >
      <TimelineRail
        activeIndex={activeIndex}
        entries={railEntries}
        loadingId={loadingId}
        onJump={jumpTo}
      />
    </div>
  )
}
