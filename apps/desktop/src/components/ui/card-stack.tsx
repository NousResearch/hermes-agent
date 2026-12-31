import { animate, AnimatePresence, motion, useIsPresent, useMotionValue, useReducedMotion } from 'motion/react'
import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE } from '@/lib/renderer-loop-pause'
import { cn } from '@/lib/utils'

export type CardStackDirection = 'left' | 'right'

export interface CardStackAction {
  active: boolean
  busy: boolean
  /** Feedback and departure are shared; persistence stays with the consumer. */
  depart: (action: () => void | Promise<void>) => Promise<void>
}

interface CardStackProps<T> {
  items: readonly T[]
  getKey: (item: T) => string
  children: (item: T, action: CardStackAction) => ReactNode
  /** Surface only. All placements share the geometry and gesture controller. */
  surfaceClassName: string
  expanded?: boolean
  swipeDirections?: readonly CardStackDirection[]
  onSwipe?: (item: T, direction: CardStackDirection, action: CardStackAction) => void
  /** Set for cards that ask for consent. When the front card leaves without this window's answer, its
   *  replacement takes no input until it alone has been in view for `REPLACED_PAUSE_MS`, so a press
   *  meant for the old card never lands on the new one. Called with the new front key, if any, and the stack. */
  onReplaced?: (key: string | undefined, stack: HTMLElement | null) => void
  /** That pause is over: the card with this key takes input, or the stack stayed empty. */
  onReplacedLive?: (key: string | undefined, stack: HTMLElement | null) => void
  /** Whether a card that comes to an empty or newly mounted stack replaces one that left it before. */
  startsReplaced?: (item: T) => boolean
}

const REPLACED_PAUSE_MS = 500
// A stalled or hidden window paints nothing: one long frame is not time spent looking at the card.
const LONGEST_FRAME_MS = 100
// How often a card that is not in view is looked for again.
const LOOK_AGAIN_MS = 50

/** The window is on screen and nothing hides the card: not scrolled away, no dialog or menu over it. Its top
 *  half decides, where the request is written, so a card taller than its pane can still be answered. */
function inView(stack: Element | null, card: Element): boolean {
  if (document.hidden || document.documentElement.hasAttribute(RENDERER_ANIMATIONS_PAUSED_ATTRIBUTE)) {
    return false
  }

  const { height, left, top, width } = card.getBoundingClientRect()

  // The waiting card is inert, so a hit lands on the stack around it.
  return [Math.min(12, height / 2), height / 2].every(y =>
    stack?.contains(document.elementFromPoint(left + width / 2, top + y))
  )
}

// Measured from Cursor's shipped AgentTranscriptApprovalStack: one silhouette,
// 7px/96% promotion and a 14px upward clearance. Shared by every consumer.
const GAP = 7
const SCALE = 0.96
const EASE = [0.23, 1, 0.32, 1] as const
const PROMOTION = { duration: 0.22, ease: EASE }
const DEPARTURE = { duration: 0.18, ease: EASE }
const RETURN = { type: 'spring' as const, stiffness: 460, damping: 34, mass: 0.8 }
const NO_SWIPES: readonly CardStackDirection[] = []

export function CardStack<T>({
  items,
  getKey,
  children,
  surfaceClassName,
  expanded = false,
  swipeDirections = NO_SWIPES,
  onSwipe,
  onReplaced,
  onReplacedLive,
  startsReplaced
}: CardStackProps<T>) {
  const paneVisible = usePaneVisible()
  const host = useRef<HTMLDivElement>(null)
  const [height, setHeight] = useState(0)
  const [frontKey, setFrontKey] = useState<string | undefined>(() => items[0] && getKey(items[0]))
  // Keep the item being read when newer items arrive. Cursor's live projection
  // keeps its previous entry id until that entry leaves the pending list.
  const front = items.find(item => getKey(item) === frontKey) ?? items[0]
  const currentKey = front && getKey(front)
  useLayoutEffect(() => {
    setFrontKey(currentKey)
  }, [currentKey])

  // The front card that last took input (undefined: none since the stack was empty or mounted; '' while the
  // first one after that waits), and the one this window is answering.
  const [liveKey, setLiveKey] = useState<string>()
  const [answeredKey, setAnsweredKey] = useState<string>()

  const replaced =
    liveKey === undefined
      ? Boolean(front && startsReplaced?.(front))
      : liveKey !== currentKey && liveKey !== answeredKey

  const waiting = Boolean(onReplaced) && replaced

  useLayoutEffect(() => {
    if (!waiting) {
      setLiveKey(currentKey)
      setAnsweredKey(undefined)

      return
    }

    // Should this card leave unseen too, the wait goes on.
    setLiveKey(key => key ?? '')
    onReplaced?.(currentKey, host.current)

    // Behind another tab or page: the count starts when the pane is shown again.
    if (currentKey !== undefined && !paneVisible) {
      return
    }

    let seen = 0
    let last = performance.now()
    let timer: number | undefined

    const startAgain = () => {
      seen = 0
    }

    let frame = requestAnimationFrame(function look(now) {
      const cards = host.current?.querySelectorAll<HTMLElement>('[data-slot="card-stack-front"]') ?? []

      const alone =
        currentKey === undefined
          ? cards.length === 0
          : cards.length === 1 &&
            Number(getComputedStyle(cards[0]).opacity || 1) > 0.99 &&
            inView(host.current, cards[0])

      seen = alone ? seen + Math.min(now - last, LONGEST_FRAME_MS) : 0
      last = now

      if (seen >= REPLACED_PAUSE_MS) {
        setLiveKey(currentKey)
        onReplacedLive?.(currentKey, host.current)
      } else if (alone) {
        frame = requestAnimationFrame(look)
      } else {
        timer = window.setTimeout(() => {
          frame = requestAnimationFrame(look)
        }, LOOK_AGAIN_MS)
      }
    })

    // A hidden window paints no frame that could notice it was hidden.
    document.addEventListener('visibilitychange', startAgain)

    return () => {
      document.removeEventListener('visibilitychange', startAgain)
      window.clearTimeout(timer)
      cancelAnimationFrame(frame)
    }
  }, [currentKey, onReplaced, onReplacedLive, paneVisible, waiting])

  const shown = expanded ? items : front ? [front] : []
  const reduced = useReducedMotion()

  return (
    <div
      className={cn('relative isolate min-w-0 outline-none', expanded && 'flex flex-col gap-2')}
      data-expanded={expanded}
      data-slot="card-stack"
      data-stack-count={items.length}
      data-stack-waiting={waiting || undefined}
      ref={host}
      style={{
        paddingTop: !expanded && items.length ? 8 : 0,
        // An exiting card stays painted by AnimatePresence, but its footprint
        // must retire continuously too or the scroller clamps by a full card.
        minHeight: items.length ? height + (expanded ? 0 : 8) : 0,
        transition: !items.length && !reduced ? 'min-height 220ms ease-in-out' : undefined
      }}
      tabIndex={onReplaced && -1}
    >
      {!expanded && items.length > 1 && (
        <motion.div
          animate={{ opacity: 0.6 }}
          aria-hidden="true"
          className={cn('pointer-events-none absolute inset-x-0', surfaceClassName)}
          data-glass-opaque=""
          data-slot="card-stack-edge"
          initial={{ opacity: 0 }}
          style={{
            top: 8,
            height,
            transform: `translateY(-${GAP}px) scale(${SCALE})`,
            transformOrigin: 'top center',
            zIndex: 0
          }}
          transition={reduced ? { duration: 0 } : PROMOTION}
        />
      )}
      <AnimatePresence initial={false}>
        {shown.map((item, index) => (
          <StackCard
            expanded={expanded}
            index={index}
            itemKey={getKey(item)}
            key={getKey(item)}
            onAnswering={setAnsweredKey}
            onMeasure={setHeight}
            onSwipe={onSwipe ? (side, action) => onSwipe(item, side, action) : undefined}
            surfaceClassName={surfaceClassName}
            swipeDirections={swipeDirections}
            waiting={waiting}
          >
            {action => children(item, action)}
          </StackCard>
        ))}
      </AnimatePresence>
    </div>
  )
}

function StackCard({
  children,
  itemKey,
  index,
  onAnswering,
  onMeasure,
  expanded,
  surfaceClassName,
  swipeDirections,
  onSwipe,
  waiting
}: {
  children: (action: CardStackAction) => ReactNode
  itemKey: string
  index: number
  onAnswering: (key: string | undefined) => void
  onMeasure: (height: number) => void
  expanded: boolean
  surfaceClassName: string
  swipeDirections: readonly CardStackDirection[]
  onSwipe?: (direction: CardStackDirection, action: CardStackAction) => void
  waiting: boolean
}) {
  const present = useIsPresent()
  const reduced = useReducedMotion()
  const active = present && !waiting && (expanded || index === 0)
  const [busy, setBusy] = useState(false)
  const [dragging, setDragging] = useState(false)
  const locked = useRef(false)
  const node = useRef<HTMLDivElement>(null)
  const content = useRef<HTMLDivElement>(null)

  const pointer = useRef<{
    id: number
    x: number
    y: number
    lastX: number
    lastTime: number
    velocity: number
    moved: boolean
  } | null>(null)

  const x = useMotionValue(0)
  const y = useMotionValue(0)

  useLayoutEffect(() => {
    if (index !== 0 || !content.current) {
      return
    }

    const element = content.current
    const measure = () => onMeasure(element.offsetHeight + 2)
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(element)

    return () => observer.disconnect()
  }, [index, onMeasure])

  useEffect(
    () => () => {
      x.stop()
      y.stop()
    },
    [x, y]
  )

  const action: CardStackAction = {
    active,
    busy,
    async depart(commit) {
      if (locked.current || !active) {
        return
      }

      locked.current = true
      onAnswering(itemKey)
      setBusy(true)
      setDragging(false)

      try {
        // Immediate press feedback. Removal drives the shared keyed exit and
        // promotion together; a slow or failed reply never leaves a blank pile.
        animate(y, reduced ? 0 : 1, { duration: 0.08 })
        await commit()
      } catch (error) {
        locked.current = false
        onAnswering(undefined)
        setBusy(false)
        animate(x, 0, reduced ? { duration: 0 } : RETURN)
        animate(y, 0, { duration: reduced ? 0 : 0.12 })
        throw error
      }
    }
  }

  const resetDrag = () => {
    pointer.current = null
    setDragging(false)
    animate(x, 0, reduced ? { duration: 0 } : RETURN)
  }

  return (
    <motion.div
      animate={{ opacity: 1, y: 0, scale: 1 }}
      aria-hidden={!active || undefined}
      className={cn('min-w-0', expanded ? 'relative' : 'absolute inset-x-0')}
      data-slot="card-stack-front"
      data-stack-active={active}
      data-stack-busy={busy}
      data-stack-key={itemKey}
      exit={{ opacity: 0, y: reduced ? 0 : -14, transition: reduced ? { duration: 0 } : DEPARTURE }}
      inert={!active || busy}
      initial={reduced ? { opacity: 1 } : { opacity: 0.6, y: -GAP, scale: SCALE }}
      ref={node}
      style={{
        zIndex: present ? 1 : 2,
        top: !expanded ? 8 : undefined,
        transformOrigin: 'top center'
      }}
      transition={reduced ? { duration: 0 } : PROMOTION}
    >
      <motion.div
        className={cn(surfaceClassName, onSwipe && active && 'cursor-grab', dragging && 'cursor-grabbing')}
        data-glass-opaque=""
        data-slot="card-stack-surface"
        onLostPointerCapture={() => {
          if (pointer.current) {
            resetDrag()
          }
        }}
        onPointerCancel={resetDrag}
        onPointerDown={event => {
          if (
            !active ||
            locked.current ||
            !onSwipe ||
            event.button !== 0 ||
            (event.target as HTMLElement).closest('button,a,input,textarea,select,summary,pre,[contenteditable]')
          ) {
            return
          }

          pointer.current = {
            id: event.pointerId,
            x: event.clientX,
            y: event.clientY,
            lastX: event.clientX,
            lastTime: event.timeStamp,
            velocity: 0,
            moved: false
          }
        }}
        onPointerMove={event => {
          const start = pointer.current

          if (!start || start.id !== event.pointerId) {
            return
          }

          const delta = event.clientX - start.x

          if (!start.moved) {
            if (Math.abs(event.clientY - start.y) > Math.abs(delta) && Math.abs(event.clientY - start.y) > 6) {
              resetDrag()

              return
            }

            if (Math.abs(delta) < 6) {
              return
            }

            if (window.getSelection()?.toString()) {
              resetDrag()

              return
            }

            start.moved = true
            event.currentTarget.setPointerCapture(event.pointerId)
            setDragging(true)
          }

          const side = delta < 0 ? 'left' : 'right'
          const allowed = swipeDirections.includes(side)
          x.set(allowed ? delta : delta / (1.5 + Math.abs(delta) / 20))
          start.velocity = (event.clientX - start.lastX) / Math.max(1, event.timeStamp - start.lastTime)
          start.lastX = event.clientX
          start.lastTime = event.timeStamp
        }}
        onPointerUp={event => {
          const start = pointer.current

          if (!start || start.id !== event.pointerId) {
            return
          }

          const delta = event.clientX - start.x
          const side = delta < 0 ? 'left' : 'right'
          const threshold = Math.min(96, (node.current?.offsetWidth ?? 360) * 0.22)
          const fast = event.timeStamp - start.lastTime < 80 && Math.abs(start.velocity) > 0.5 && Math.abs(delta) > 18
          pointer.current = null
          setDragging(false)

          if (start.moved && swipeDirections.includes(side) && (Math.abs(delta) > threshold || fast)) {
            onSwipe?.(side, action)
          } else {
            animate(x, 0, reduced ? { duration: 0 } : RETURN)
          }
        }}
        style={{ x, y, touchAction: onSwipe ? 'pan-y' : undefined }}
      >
        <div ref={content}>{children(action)}</div>
      </motion.div>
    </motion.div>
  )
}
