import { type ReactNode, useLayoutEffect, useRef, useState } from 'react'

import {
  beginPortalMotion,
  COLLAPSE_EASE,
  COLLAPSE_ROW_EASE,
  collapseClipKeyframes,
  collapseDelay,
  collapseRowKeyframes,
  collectFollowingSiblings,
  DISCLOSURE_ROW_SELECTOR,
  EXPAND_HEIGHT_EASE,
  EXPAND_ROW_EASE,
  expandClipKeyframes,
  expandRowKeyframes,
  expansionDelay,
  PORTAL_DISCLOSURE_MOTION,
  siblingFlipKeyframes,
  useReducedMotion
} from './portal-sidebar-motion'

interface PortalDisclosureProps {
  children: () => ReactNode
  className: string
  open: boolean
  /** The disclosure button focus returns to when its region closes under the keyboard. */
  ownerSelector: string
}

interface RowStart {
  opacity: string
  transform: string
}

interface UnmountFrame {
  current: number | null
}

interface MotionGeometry {
  height: number
  visible: number
}

const translateNone = 'translateY(0px)'
const translateOut = 'translateY(-5px)'
const DISCLOSURE_ATTRIBUTE = 'data-portal-disclosure'
const VISUAL_OPEN_ATTRIBUTE = 'data-portal-open-visual'
const SCROLLER_SELECTOR = '.scroll-fade-y, .portal-section-scroll'

/** Mounted disclosures' instant-fold hooks, so a parent folds a nested body before its own rows. */
const disclosureSettlers = new WeakMap<HTMLElement, () => void>()

/** `will-change: transform` is refcounted per sibling: concurrent disclosures can share a mover. */
const moverLayers = new WeakMap<HTMLElement, number>()

function retainMoverLayer(element: HTMLElement) {
  moverLayers.set(element, (moverLayers.get(element) ?? 0) + 1)
  element.style.willChange = 'transform'
}

function releaseMoverLayer(element: HTMLElement) {
  const remaining = (moverLayers.get(element) ?? 1) - 1

  if (remaining > 0) {
    moverLayers.set(element, remaining)
    return
  }

  moverLayers.delete(element)
  element.style.willChange = ''
}

function releaseMoverLayers(elements: HTMLElement[]) {
  for (const element of elements) {
    releaseMoverLayer(element)
  }
}

function rowsOf(content: HTMLElement): HTMLElement[] {
  // A nested disclosure owns its rows: the parent must not animate them a second time.
  return [...content.querySelectorAll<HTMLElement>(DISCLOSURE_ROW_SELECTOR)].filter(
    row => row.closest(`[${DISCLOSURE_ATTRIBUTE}]`) === content
  )
}

function sampleRows(rows: HTMLElement[]): RowStart[] {
  // Only reached on an interruption: a fresh toggle starts from the known settled values instead.
  return rows.map(row => ({
    opacity: getComputedStyle(row).opacity,
    transform: getComputedStyle(row).transform
  }))
}

function collapsedRows(count: number): RowStart[] {
  return Array.from({ length: count }, () => ({ opacity: '0', transform: translateOut }))
}

function px(value: string): number | null {
  const parsed = Number.parseFloat(value)

  return Number.isFinite(parsed) ? parsed : null
}

/** How much of the fixed-height wrapper the current `clip-path` reveals. */
function visibleHeightOf(content: HTMLElement, height: number): number {
  const clip = getComputedStyle(content).clipPath || content.style.clipPath
  const match = /inset\(([^)]*)\)/.exec(clip)

  if (!match) {
    return height
  }

  const parts = match[1]!.trim().split(/\s+/)
  const bottom = parts.length === 1 ? parts[0] : parts.length === 2 ? parts[0] : parts[2]
  const inset = px(bottom ?? '')

  return inset === null ? height : Math.max(0, Math.min(height, height - inset))
}

function translateYOf(element: HTMLElement): number {
  const transform = getComputedStyle(element).transform || element.style.transform

  if (!transform || transform === 'none') {
    return 0
  }

  const translate = /translateY\((-?[\d.]+)px\)/.exec(transform)

  if (translate) {
    return px(translate[1]!) ?? 0
  }

  const matrix = /matrix\(([^)]+)\)/.exec(transform)

  if (matrix) {
    return px(matrix[1]!.split(',')[5] ?? '') ?? 0
  }

  return 0
}

/** Rows intersecting the scroller plus one viewport of buffer: only they get compositor layers. */
function viewportRows(rows: HTMLElement[], scroller: HTMLElement | null): Set<HTMLElement> {
  if (!scroller) {
    return new Set(rows)
  }

  const view = scroller.getBoundingClientRect()

  if (!view.height) {
    return new Set(rows)
  }

  const top = view.top - view.height
  const bottom = view.bottom + view.height

  return new Set(
    rows.filter(row => {
      const rect = row.getBoundingClientRect()

      return rect.bottom >= top && rect.top <= bottom
    })
  )
}

function machineHost(content: HTMLElement): HTMLElement | null {
  const parent = content.parentElement

  return parent?.getAttribute('data-slot') === 'gateway-group' ? parent : null
}

/** One read batch: the fixed layout height and the currently revealed slice. */
function measureMotion(
  content: HTMLElement,
  open: boolean,
  interrupted: boolean,
  lastHeight: number
): MotionGeometry {
  let height: number

  if (interrupted) {
    height = lastHeight || px(content.style.height) || content.getBoundingClientRect().height
  } else if (open) {
    content.style.height = 'auto'
    content.style.overflow = 'hidden'
    height = content.scrollHeight || content.getBoundingClientRect().height
  } else {
    height = content.getBoundingClientRect().height || content.scrollHeight
  }

  const rounded = Math.max(0, Math.round(height * 1000) / 1000)

  return {
    height: rounded,
    visible: interrupted ? visibleHeightOf(content, rounded) : open ? 0 : rounded
  }
}

function scheduleUnmountLater(frame: UnmountFrame, setPresent: (present: boolean) => void) {
  if (frame.current !== null) {
    return
  }

  if (typeof requestAnimationFrame !== 'function') {
    setPresent(false)
    return
  }

  frame.current = requestAnimationFrame(() => {
    frame.current = null
    setPresent(false)
  })
}

interface SettleArgs {
  content: HTMLElement
  deferUnmount: boolean
  frame: UnmountFrame
  rows: HTMLElement[]
  setPresent: (present: boolean) => void
  stop: () => void
  value: boolean
  visualHost: HTMLElement | null
}

/** One frame: write the settled state over the animation, then cancel it so no fill remains. */
function settleDisclosure({
  content,
  deferUnmount,
  frame,
  rows,
  setPresent,
  stop,
  value,
  visualHost
}: SettleArgs) {
  content.style.height = value ? 'auto' : '0px'
  content.style.overflow = value ? '' : 'hidden'
  content.style.clipPath = 'inset(0px)'
  content.style.willChange = ''
  visualHost?.removeAttribute(VISUAL_OPEN_ATTRIBUTE)

  for (const row of rows) {
    row.style.opacity = value ? '' : '0'
    row.style.transform = value ? '' : translateOut
  }

  stop()

  if (!value) {
    if (deferUnmount) {
      scheduleUnmountLater(frame, setPresent)
    } else {
      setPresent(false)
    }
  }
}

function returnFocusToOwner(content: HTMLElement, ownerSelector: string, lastFocus: Element | null) {
  const active = document.activeElement
  const trapped =
    Boolean(active && content.contains(active)) ||
    Boolean(lastFocus && content.contains(lastFocus) && (!active || active === document.body))

  if (trapped) {
    content.parentElement?.querySelector<HTMLElement>(ownerSelector)?.focus()
  }
}

interface MotionStyleArgs {
  animated: Set<HTMLElement>
  content: HTMLElement
  following: HTMLElement[]
  height: number
  machine: HTMLElement | null
  open: boolean
  rows: HTMLElement[]
  starts: RowStart[] | null
}

/** The single write batch after every read: fixed layout, clip layer, sibling FLIP hooks, rows. */
function applyMotionStyles({
  animated,
  content,
  following,
  height,
  machine,
  open,
  rows,
  starts
}: MotionStyleArgs) {
  // Locked in both directions: a child height change mid-flight must not desync the sibling FLIP.
  content.style.height = `${height}px`
  content.style.overflow = 'hidden'
  content.style.clipPath = 'inset(0px)'
  content.style.willChange = 'clip-path'

  if (!open && machine) {
    // Keep the machine header visually open until the fold settles, so it never jumps at frame 0.
    machine.setAttribute(VISUAL_OPEN_ATTRIBUTE, 'true')
  }

  for (const element of following) {
    retainMoverLayer(element)
  }

  rows.forEach((row, index) => {
    const start =
      starts?.[index] ?? (open ? { opacity: '0', transform: translateOut } : { opacity: '1', transform: translateNone })

    if (!animated.has(row)) {
      row.style.opacity = open ? '' : '0'
      row.style.transform = open ? '' : translateOut
      return
    }

    row.style.opacity = start.opacity
    row.style.transform = start.transform
  })
}

interface AnimateArgs extends MotionStyleArgs {
  following: HTMLElement[]
  fromVisible: number
  startsY: number[]
}

function animateMotion({
  animated,
  content,
  following,
  fromVisible,
  height,
  open,
  rows,
  starts,
  startsY
}: AnimateArgs): Animation[] {
  const duration = open ? PORTAL_DISCLOSURE_MOTION.expandHeightMs : PORTAL_DISCLOSURE_MOTION.collapseHeightMs
  const easing = open ? EXPAND_HEIGHT_EASE : COLLAPSE_EASE
  const next: Animation[] = [
    content.animate(open ? expandClipKeyframes(fromVisible, height) : collapseClipKeyframes(fromVisible, height), {
      duration,
      easing,
      fill: 'forwards'
    })
  ]

  following.forEach((element, index) => {
    next.push(
      element.animate(siblingFlipKeyframes(startsY[index] ?? 0, open ? 0 : -height, !open), {
        composite: 'add',
        duration,
        easing,
        fill: 'forwards'
      })
    )
  })

  rows.forEach((row, index) => {
    if (!animated.has(row)) {
      return
    }

    const start =
      starts?.[index] ?? (open ? { opacity: '0', transform: translateOut } : { opacity: '1', transform: translateNone })

    next.push(
      row.animate(open ? expandRowKeyframes(start.opacity, start.transform) : collapseRowKeyframes(start.opacity, start.transform), {
        delay: open ? expansionDelay(index, rows.length) : collapseDelay(index, rows.length),
        duration: open ? PORTAL_DISCLOSURE_MOTION.expandRowMs : PORTAL_DISCLOSURE_MOTION.collapseRowMs,
        easing: open ? EXPAND_ROW_EASE : COLLAPSE_ROW_EASE,
        fill: 'forwards'
      })
    )
  })

  return next
}

/** A fixed-layout-height disclosure: the body is clipped with a composited `clip-path`, following
 *  siblings are FLIP-translated on the same curve, and rows keep their opacity/translate stagger.
 *  Layout changes only at the two motion boundaries, so no frame inside the window relayouts. */
export function PortalDisclosure({ children, className, open, ownerSelector }: PortalDisclosureProps) {
  const [present, setPresent] = useState(open)
  const contentRef = useRef<HTMLDivElement>(null)
  const lastFocus = useRef<Element | null>(null)
  const initialized = useRef(false)
  const previousOpen = useRef(open)
  const generation = useRef(0)
  const animations = useRef<Animation[]>([])
  const movers = useRef<HTMLElement[]>([])
  const releaseMotion = useRef<(() => void) | null>(null)
  const motionMode = useRef<'collapse' | 'expand' | null>(null)
  const settleExpanded = useRef<(() => void) | null>(null)
  const settleCollapsed = useRef<(() => void) | null>(null)
  const lastHeight = useRef(0)
  const openRef = useRef(open)
  const visualHost = useRef<HTMLElement | null>(null)
  const unmountFrame = useRef<number | null>(null)
  const reduced = useReducedMotion()

  if (open && !present) {
    setPresent(true)
  }

  useLayoutEffect(() => {
    const content = contentRef.current
    const firstRender = !initialized.current

    initialized.current = true
    openRef.current = open

    if (!content || !present) {
      previousOpen.current = open
      return
    }

    const scroller = content.closest<HTMLElement>(SCROLLER_SELECTOR)
    const rows = rowsOf(content)
    const machine = machineHost(content)

    visualHost.current = machine

    const stop = () => {
      generation.current++
      animations.current.forEach(animation => animation.cancel())
      animations.current = []
      motionMode.current = null
      settleExpanded.current = null
      releaseMoverLayers(movers.current)
      movers.current = []
      releaseMotion.current?.()
      releaseMotion.current = null
    }
    const finalize = (value: boolean, deferUnmount: boolean) =>
      settleDisclosure({
        content,
        deferUnmount,
        frame: unmountFrame,
        rows,
        setPresent,
        stop,
        value,
        visualHost: visualHost.current
      })

    // Registered before any early return so a parent can fold this body even if it rendered open.
    settleCollapsed.current = () => finalize(false, true)

    if (firstRender) {
      previousOpen.current = open
      finalize(open, false)
      return
    }

    const wasOpen = previousOpen.current
    const changing = open !== wasOpen
    const active = animations.current.length > 0

    if (unmountFrame.current !== null) {
      cancelAnimationFrame(unmountFrame.current)
      unmountFrame.current = null
    }

    if (!changing && !active) {
      previousOpen.current = open
      return
    }

    if (!open && wasOpen) {
      returnFocusToOwner(content, ownerSelector, lastFocus.current)

      // Fold nested bodies first so this collapse's recursive row pass never shares a row with an
      // inner animation that is still in flight.
      for (const nested of content.querySelectorAll<HTMLElement>(`[${DISCLOSURE_ATTRIBUTE}]`)) {
        disclosureSettlers.get(nested)?.()
      }
    }

    if (reduced || typeof content.animate !== 'function') {
      previousOpen.current = open
      finalize(open, false)
      return
    }

    if (!changing) {
      previousOpen.current = open
      return
    }

    const interrupted = active
    const geometry = measureMotion(content, open, interrupted, lastHeight.current)

    if (geometry.height === 0) {
      previousOpen.current = open
      finalize(open, false)
      return
    }

    const starts = interrupted ? sampleRows(rows) : open ? collapsedRows(rows.length) : null
    const following = collectFollowingSiblings(content, scroller)
    const startsY = following.map(element => (interrupted ? translateYOf(element) : open ? -geometry.height : 0))
    const animated = viewportRows(rows, scroller)

    stop()
    lastHeight.current = geometry.height
    movers.current = following

    applyMotionStyles({
      animated,
      content,
      following,
      height: geometry.height,
      machine,
      open,
      rows,
      starts
    })

    previousOpen.current = open

    const next = animateMotion({
      animated,
      content,
      following,
      fromVisible: geometry.visible,
      height: geometry.height,
      machine,
      open,
      rows,
      starts,
      startsY
    })

    animations.current = next
    motionMode.current = open ? 'expand' : 'collapse'
    settleExpanded.current = () => finalize(true, false)
    releaseMotion.current = beginPortalMotion(content)

    const token = ++generation.current

    Promise.all(next.map(animation => animation.finished))
      .then(() => {
        if (token !== generation.current) {
          return
        }

        finalize(open, !open)
      })
      .catch(() => {})
  }, [open, ownerSelector, present, reduced])

  useLayoutEffect(() => {
    const content = contentRef.current

    if (!content) {
      return
    }

    disclosureSettlers.set(content, () => {
      // Settled bodies are not ours to touch. An in-flight nested body settles to the state its
      // own `open` prop already holds, so a parent fold never closes a settled-open agent.
      if (motionMode.current === null) {
        return
      }

      const settle = openRef.current ? settleExpanded.current : settleCollapsed.current

      settle?.()
    })

    return () => {
      disclosureSettlers.delete(content)
    }
  }, [present])

  useLayoutEffect(
    () => () => {
      generation.current++
      animations.current.forEach(animation => animation.cancel())
      animations.current = []
      motionMode.current = null
      settleExpanded.current = null
      settleCollapsed.current = null
      releaseMoverLayers(movers.current)
      movers.current = []
      releaseMotion.current?.()
      releaseMotion.current = null
      visualHost.current?.removeAttribute(VISUAL_OPEN_ATTRIBUTE)

      if (unmountFrame.current !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(unmountFrame.current)
        unmountFrame.current = null
      }
    },
    []
  )

  if (!present) {
    return null
  }

  return (
    <div
      className={className}
      data-portal-disclosure=""
      inert={open ? undefined : true}
      onFocus={event => {
        lastFocus.current = event.target as Element

        // A focus ring inside a half-revealed body must never be clipped: settle at once.
        if (motionMode.current === 'expand') {
          settleExpanded.current?.()
        }
      }}
      ref={contentRef}
    >
      {children()}
    </div>
  )
}
