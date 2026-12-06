import './timeline.css'

import { useVirtualizer } from '@tanstack/react-virtual'
import { memo, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { Tip } from '@/components/ui/tooltip'

import { timelineBarWidth, type TimelineEntry } from './timeline-data'

interface TimelineRailProps {
  activeIndex: number
  entries: TimelineEntry[]
  loadingId: string | null
  onJump: (id: string) => void
}

interface TimelineTickProps {
  busy: boolean
  current: boolean
  entry: TimelineEntry
  height: number
  index: number
  onFocusIndex: (index: number) => void
  onJump: (id: string) => void
  top: number
}

/**
 * One tick and its tooltip. memo() is the point: the active tick moves on every turn the transcript
 * scrolls past, and without a per-tick bail-out each move re-rendered every visible tick and its
 * four tooltip components (the rail's render was the largest app cost of a flick through a long
 * chat). With it a move re-renders the two ticks whose `current` flipped.
 */
const TimelineTick = memo(function TimelineTick({
  busy,
  current,
  entry,
  height,
  index,
  onFocusIndex,
  onJump,
  top
}: TimelineTickProps) {
  return (
    <Tip label={entry.preview} placement="right-rail" sideOffset={8} style={TIP_STYLE}>
      <button
        aria-busy={busy || undefined}
        aria-current={current ? 'location' : undefined}
        aria-label={entry.preview}
        className="thread-timeline-tick"
        data-timeline-id={entry.id}
        data-timeline-index={index}
        onClick={() => onJump(entry.id)}
        onFocus={() => onFocusIndex(index)}
        style={{ top, height }}
        type="button"
      >
        <span aria-hidden data-index={index} data-slot="timeline-bar" />
      </button>
    </Tip>
  )
})

const TIP_STYLE = { textAlign: 'right' } as const

/**
 * Whether the pointer is over the rail. `:hover` is the browser's hit test and does not call
 * `getBoundingClientRect`. A chat switch can scroll this scroller without a pointerleave, so a
 * stored clientY is not proof the pointer is still over the rail.
 */
const pointerOverRail = (element: HTMLElement): boolean => {
  try {
    return element.matches(':hover')
  } catch {
    return false
  }
}

// Tick pitch is the root font size times a constant. A chat switch remounts the
// rail; reading that font size forces style on the whole document. The size
// changes when the root font does, which also changes this scroller's height.
let cachedRailPitch = 0
let cachedRailBoxHeight = 0

const railPitch = (element: HTMLElement, boxHeight: number): number => {
  if (cachedRailPitch > 0 && Math.abs(boxHeight - cachedRailBoxHeight) < 1) {
    return cachedRailPitch
  }

  const rem = parseFloat(getComputedStyle(element.ownerDocument.documentElement).fontSize)

  if (!Number.isFinite(rem) || rem <= 0) {
    return cachedRailPitch
  }

  cachedRailBoxHeight = boxHeight
  cachedRailPitch = rem * 0.4375

  return cachedRailPitch
}

/** Only the visible slice owns DOM or tooltip instances. Pointer paint is local. */
export function TimelineRail({ activeIndex, entries, loadingId, onJump }: TimelineRailProps) {
  const root = useRef<HTMLDivElement>(null)
  // What the pointer paint reads, so its callbacks keep one identity while the active tick moves.
  const active = useRef(activeIndex)
  const hover = useRef<number | null>(null)
  const pointerY = useRef<number | null>(null)
  // Viewport top of the scroller. Its own scrollTop does not move this, so a switch must not
  // re-read it on every scroll event.
  const railTop = useRef<number | null>(null)
  // Last known scroller box. The keep-in-view effect used to read clientHeight
  // and scrollTop on every active tick, which laid out the transcript.
  const viewportHeight = useRef(cachedRailBoxHeight)
  const knownScrollTop = useRef(0)
  const suppressScrollRead = useRef(false)
  const frame = useRef(0)
  const focused = useRef(false)
  const pendingFocus = useRef<number | null>(null)
  const [pitch, setPitch] = useState(7)
  // Pitch the virtualizer's estimates were built with. Starts equal to the first render.
  const measuredPitch = useRef(pitch)

  const virtualizer = useVirtualizer({
    count: entries.length,
    estimateSize: () => pitch,
    getItemKey: index => entries[index].id,
    getScrollElement: () => root.current,
    initialRect: { height: 300, width: 48 },
    overscan: 4
  })

  const items = virtualizer.getVirtualItems()
  const visibleKey = `${items[0]?.index}:${items.at(-1)?.index}`

  useLayoutEffect(() => {
    const element = root.current

    if (!element) {
      return
    }

    const applyPitch = (boxHeight: number) => {
      const next = railPitch(element, boxHeight)

      if (next > 0) {
        setPitch(next)
      }
    }

    const observer = new ResizeObserver(entries => {
      railTop.current = null
      const boxHeight = entries[0]?.contentRect.height ?? 0

      if (boxHeight > 0) {
        viewportHeight.current = boxHeight
      }

      applyPitch(boxHeight)
    })

    observer.observe(element)

    if (cachedRailPitch > 0) {
      setPitch(cachedRailPitch)
    } else {
      applyPitch(element.clientHeight)
    }

    return () => observer.disconnect()
  }, [])

  // A chat tab switch remounts the rail at the same pitch the estimates already used. measure()
  // drops that cache and notifies, which is a layout pass the switch does not need. A real pitch
  // change still rebuilds, or ticks stay on the old step; a pointer resting on the rail may too.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- pitch cache for the virtualizer, not an atom mirror
  useEffect(() => {
    const element = root.current
    const over = element ? pointerOverRail(element) : false

    if (measuredPitch.current === pitch && !over) {
      return
    }

    measuredPitch.current = pitch
    virtualizer.measure()
  }, [pitch, virtualizer])

  const paint = useCallback(() => {
    frame.current = 0

    for (const bar of root.current?.querySelectorAll<HTMLElement>('[data-slot="timeline-bar"]') ?? []) {
      const width =
        pointerY.current === null
          ? '0.5rem'
          : `${Number(timelineBarWidth(Number(bar.dataset.index), active.current, hover.current).toFixed(4))}rem`

      if (bar.style.width !== width) {
        bar.style.width = width
      }
    }
  }, [])

  const schedule = useCallback(() => {
    if (!frame.current) {
      frame.current = requestAnimationFrame(paint)
    }
  }, [paint])

  useLayoutEffect(() => {
    active.current = activeIndex
    paint()

    if (pendingFocus.current !== null) {
      const button = root.current?.querySelector<HTMLButtonElement>(`[data-timeline-index="${pendingFocus.current}"]`)

      if (button) {
        button.focus({ preventScroll: true })
        pendingFocus.current = null
      }
    }

    return () => {
      cancelAnimationFrame(frame.current)
      frame.current = 0
    }
  }, [activeIndex, paint, visibleKey])

  // Keep the active tick in view. Every tick is `pitch` tall, so its place is arithmetic: the
  // virtualizer's own scrollToIndex re-measures the scroller for several frames after each call,
  // and the active tick can move on every frame of a fast scroll.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- scroller scroll cache, not an atom mirror
  useEffect(() => {
    const scroller = root.current

    if (!scroller || hover.current !== null || focused.current) {
      return
    }

    const height = viewportHeight.current
    const scroll = knownScrollTop.current

    if (height <= 0) {
      return
    }

    const top = activeIndex * pitch
    const overflow = top + pitch - height
    const next = top < scroll ? top : overflow > scroll ? overflow : scroll

    if (next !== scroll) {
      suppressScrollRead.current = true
      knownScrollTop.current = next
      scroller.scrollTop = next
    }
  }, [activeIndex, pitch])

  const focusIndex = useCallback(
    (index: number) => {
      focused.current = true
      hover.current = index
      schedule()
    },
    [schedule]
  )

  const updatePointer = useCallback(
    (refreshTop: boolean) => {
      const scroller = root.current

      if (!scroller || pointerY.current === null) {
        return
      }

      if (!pointerOverRail(scroller)) {
        pointerY.current = null
        railTop.current = null

        if (!focused.current) {
          hover.current = null
        }

        schedule()

        return
      }

      let top = railTop.current

      if (refreshTop || top === null) {
        top = scroller.getBoundingClientRect().top
        railTop.current = top
      }

      const y = pointerY.current - top + scroller.scrollTop
      hover.current = Math.max(0, Math.min(entries.length - 1, y / pitch - 0.5))
      schedule()
    },
    [entries.length, pitch, schedule]
  )

  return (
    <div
      className="thread-timeline-ticks"
      data-slot="thread-timeline-ticks"
      onBlur={event => {
        if (!event.currentTarget.contains(event.relatedTarget)) {
          focused.current = false
          hover.current = null
          schedule()
        }
      }}
      onKeyDown={event => {
        const index = Number(
          (event.target as HTMLElement).closest<HTMLElement>('[data-timeline-index]')?.dataset.timelineIndex
        )

        const next = { ArrowUp: index - 1, ArrowDown: index + 1, Home: 0, End: entries.length - 1 }[event.key]

        if (next === undefined || !Number.isFinite(next)) {
          return
        }

        event.preventDefault()
        pendingFocus.current = Math.max(0, Math.min(entries.length - 1, next))
        virtualizer.scrollToIndex(pendingFocus.current, { align: 'auto' })
        root.current
          ?.querySelector<HTMLButtonElement>(`[data-timeline-index="${pendingFocus.current}"]`)
          ?.focus({ preventScroll: true })
      }}
      onPointerLeave={() => {
        pointerY.current = null
        railTop.current = null
        hover.current = null
        schedule()
      }}
      onPointerMove={event => {
        pointerY.current = event.clientY
        updatePointer(true)
      }}
      onScroll={event => {
        if (suppressScrollRead.current) {
          suppressScrollRead.current = false

          return
        }

        knownScrollTop.current = event.currentTarget.scrollTop
        updatePointer(false)
      }}
      ref={root}
    >
      <div className="thread-timeline-track" style={{ height: virtualizer.getTotalSize() }}>
        {items.map(item => (
          <TimelineTick
            busy={loadingId === entries[item.index].id}
            current={item.index === activeIndex}
            entry={entries[item.index]}
            height={pitch}
            index={item.index}
            key={entries[item.index].id}
            onFocusIndex={focusIndex}
            onJump={onJump}
            top={item.start}
          />
        ))}
      </div>
    </div>
  )
}
