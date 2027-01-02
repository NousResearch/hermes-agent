import { type ReactNode, useLayoutEffect, useRef, useState } from 'react'

import {
  COLLAPSE_EASE,
  COLLAPSE_ROW_EASE,
  collapseDelay,
  collapseHeightKeyframes,
  collapseRowKeyframes,
  DISCLOSURE_ROW_SELECTOR,
  EXPAND_HEIGHT_EASE,
  EXPAND_ROW_EASE,
  expandHeightKeyframes,
  expandRowKeyframes,
  expansionDelay,
  PORTAL_DISCLOSURE_MOTION,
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

const translateNone = 'translateY(0px)'
const translateOut = 'translateY(-5px)'

function rowsOf(content: HTMLElement): HTMLElement[] {
  return [...content.querySelectorAll<HTMLElement>(DISCLOSURE_ROW_SELECTOR)]
}

function sampleRows(rows: HTMLElement[]): RowStart[] {
  return rows.map(row => ({
    opacity: getComputedStyle(row).opacity,
    transform: getComputedStyle(row).transform
  }))
}

function collapsedRows(count: number): RowStart[] {
  return Array.from({ length: count }, () => ({ opacity: '0', transform: translateOut }))
}

/** A height-clipped disclosure that keeps its body mounted while it folds, then unmounts it. Its rows
 *  are sampled from what is actually painted, so a rapid toggle reverses from the current frame
 *  instead of snapping, queueing or flashing. */
export function PortalDisclosure({ children, className, open, ownerSelector }: PortalDisclosureProps) {
  const [present, setPresent] = useState(open)
  const freshMount = useRef(open)
  const contentRef = useRef<HTMLDivElement>(null)
  const lastFocus = useRef<Element | null>(null)
  const initialized = useRef(false)
  const previousOpen = useRef(open)
  const generation = useRef(0)
  const animations = useRef<Animation[]>([])
  const reduced = useReducedMotion()

  if (open && !present) {
    setPresent(true)
    freshMount.current = true
  }

  useLayoutEffect(() => {
    const content = contentRef.current
    const firstRender = !initialized.current

    initialized.current = true

    if (!content || !present) {
      previousOpen.current = open
      freshMount.current = false
      return
    }

    const rows = rowsOf(content)
    const stop = () => {
      generation.current++
      animations.current.forEach(animation => animation.cancel())
      animations.current = []
    }
    const settle = (value: boolean) => {
      stop()
      content.style.height = value ? 'auto' : '0px'

      if (value) {
        content.style.overflow = ''
        content.style.willChange = ''
        rows.forEach(row => {
          row.style.opacity = ''
          row.style.transform = ''
        })
        return
      }

      content.style.overflow = 'hidden'
      content.style.willChange = 'height'
      rows.forEach(row => {
        row.style.opacity = '0'
        row.style.transform = translateOut
      })
    }
    const returnFocus = () => {
      const active = document.activeElement
      const focus = lastFocus.current
      const trapped =
        Boolean(active && content.contains(active)) ||
        Boolean(focus && content.contains(focus) && (!active || active === document.body))

      if (trapped) {
        content.parentElement?.querySelector<HTMLElement>(ownerSelector)?.focus()
      }
    }

    if (firstRender) {
      freshMount.current = false
      settle(open)
      previousOpen.current = open
      return
    }

    const wasOpen = previousOpen.current

    if (!open && wasOpen) {
      returnFocus()
    }

    if (reduced || typeof content.animate !== 'function') {
      freshMount.current = false
      settle(open)
      previousOpen.current = open

      if (!open) {
        setPresent(false)
      }

      return
    }

    if (open === wasOpen) {
      return
    }

    const fresh = freshMount.current
    const fromHeight = fresh ? 0 : content.getBoundingClientRect().height

    freshMount.current = false
    const starts = fresh ? collapsedRows(rows.length) : sampleRows(rows)

    stop()
    content.style.height = `${fromHeight}px`
    content.style.overflow = 'hidden'
    content.style.willChange = 'height'
    rows.forEach((row, index) => {
      row.style.opacity = starts[index]?.opacity ?? '0'
      row.style.transform = starts[index]?.transform ?? translateOut
    })

    previousOpen.current = open
    const token = ++generation.current

    if (open) {
      const target = content.scrollHeight
      const next: Animation[] = [
        content.animate(expandHeightKeyframes(fromHeight, target), {
          duration: PORTAL_DISCLOSURE_MOTION.expandHeightMs,
          easing: EXPAND_HEIGHT_EASE,
          fill: 'forwards'
        })
      ]

      rows.forEach((row, index) => {
        const start = starts[index] ?? { opacity: '0', transform: translateOut }

        next.push(
          row.animate(expandRowKeyframes(start.opacity, start.transform), {
            delay: expansionDelay(index, rows.length),
            duration: PORTAL_DISCLOSURE_MOTION.expandRowMs,
            easing: EXPAND_ROW_EASE,
            fill: 'forwards'
          })
        )
      })

      animations.current = next
      Promise.all(next.map(animation => animation.finished))
        .then(() => {
          if (token !== generation.current) {
            return
          }

          content.style.height = 'auto'
          content.style.overflow = ''
          content.style.willChange = ''
          rows.forEach(row => {
            row.style.opacity = ''
            row.style.transform = ''
          })
          next.forEach(animation => animation.cancel())
          animations.current = []
        })
        .catch(() => {})
      return
    }

    const next: Animation[] = [
      content.animate(collapseHeightKeyframes(fromHeight), {
        duration: PORTAL_DISCLOSURE_MOTION.collapseHeightMs,
        easing: COLLAPSE_EASE,
        fill: 'forwards'
      })
    ]

    rows.forEach((row, index) => {
      const start = starts[index] ?? { opacity: '1', transform: translateNone }

      next.push(
        row.animate(collapseRowKeyframes(start.opacity, start.transform), {
          delay: collapseDelay(index, rows.length),
          duration: PORTAL_DISCLOSURE_MOTION.collapseRowMs,
          easing: COLLAPSE_ROW_EASE,
          fill: 'forwards'
        })
      )
    })

    animations.current = next
    Promise.all(next.map(animation => animation.finished))
      .then(() => {
        if (token !== generation.current) {
          return
        }

        content.style.height = '0px'
        rows.forEach(row => {
          row.style.opacity = '0'
          row.style.transform = translateOut
        })
        next.forEach(animation => animation.cancel())
        animations.current = []
        setPresent(false)
      })
      .catch(() => {})
  }, [open, ownerSelector, present, reduced])

  useLayoutEffect(
    () => () => {
      generation.current++
      animations.current.forEach(animation => animation.cancel())
      animations.current = []
    },
    []
  )

  if (!present) {
    return null
  }

  return (
    <div
      className={className}
      inert={open ? undefined : true}
      onFocus={event => {
        lastFocus.current = event.target as Element
      }}
      ref={contentRef}
    >
      {children()}
    </div>
  )
}

