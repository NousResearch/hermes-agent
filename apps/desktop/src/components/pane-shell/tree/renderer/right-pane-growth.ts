import { useStore } from '@nanostores/react'
import { createContext, type RefObject, useLayoutEffect, useMemo } from 'react'

import { $expandWindowForRightSidebar, rightPaneWindowControl } from '@/store/expand-window-for-right-sidebar'

import { $layoutEditMode } from '../../edit-mode'
import { $narrowViewport } from '../store'

import { computedPx } from './track-model'

export const RightPaneChanged = createContext<(() => void) | null>(null)

function preferredWidth(track: HTMLElement): number {
  const style = window.getComputedStyle(track)
  const basis = style.flexBasis.endsWith('px') ? computedPx(style.flexBasis, 0) : track.getBoundingClientRect().width

  return Math.max(computedPx(style.minWidth, 0), Math.min(basis, computedPx(style.maxWidth, Infinity)))
}

function sectionWidth(track: HTMLElement, borrow: (element: HTMLElement, key: string) => number): number {
  const rows = new Map<HTMLElement, number>()
  for (const column of track.querySelectorAll<HTMLElement>('[data-window-column]')) {
    const row = column.parentElement!
    rows.set(row, (rows.get(row) ?? 0) + borrow(column, column.dataset.windowColumn!))
  }

  return rows.size ? Math.max(...rows.values()) : borrow(track, track.dataset.windowRightPane!)
}

function viewportWidth(): number {
  return window.visualViewport?.width ?? window.innerWidth
}

function reserveUntilResize(layout: HTMLElement, start: number, delta: number, resized: Promise<boolean>) {
  const target = start + delta
  layout.style.marginRight = `calc(100vw - ${target}px)`

  const onResize = () => {
    if (Math.sign(viewportWidth() - start) === Math.sign(delta)) {
      release()
    }
  }

  const release = () => {
    if (!active) {
      return
    }

    active = false
    layout.style.removeProperty('margin-right')
    window.removeEventListener('resize', onResize)
    window.clearTimeout(fallback)
  }

  let active = true
  const fallback = window.setTimeout(release, 500)
  window.addEventListener('resize', onResize)
  void resized.then(changed => {
    if (!changed) {
      release()
    }
  })

  return {
    release,
    get width() {
      return active ? target : viewportWidth()
    }
  }
}

function rightPaneSync(root: RefObject<HTMLDivElement | null>) {
  const resize = rightPaneWindowControl()

  if (!resize) {
    return null
  }

  let queued = false
  let narrow = $narrowViewport.get()
  let previous: null | number = null
  let openingWidths = new Map<string, number>()
  let reservation: ReturnType<typeof reserveUntilResize> | undefined

  const sync = () => {
    queued = false
    const layout = root.current

    if (!layout || !$expandWindowForRightSidebar.get()) {
      reservation?.release()
      if (previous !== null) {
        void resize(0).catch(() => false)
      }

      return
    }

    if ($layoutEditMode.get()) {
      return
    }

    const next = new Map<string, number>()
    const borrow = (element: HTMLElement, key: string) => {
      const borrowed = openingWidths.get(key) ?? preferredWidth(element)
      next.set(key, borrowed)

      return borrowed
    }
    let width = 0
    for (const track of layout.querySelectorAll<HTMLElement>('[data-window-right-pane]')) {
      width += sectionWidth(track, borrow)
    }
    openingWidths = next

    if (narrow !== $narrowViewport.get()) {
      narrow = $narrowViewport.get()
      reservation?.release()
      if (narrow && previous) {
        void resize(null).catch(() => false)
      } else if (!narrow && !width) {
        void resize(0).catch(() => false)
      }
      previous = width

      return
    }

    if (width === previous) {
      return
    }

    const delta = width - (previous ?? 0)
    previous = width
    const start = reservation?.width ?? viewportWidth()
    reservation?.release()
    const resized = resize(width).catch(() => false)
    if (delta) {
      reservation = reserveUntilResize(layout, start, delta, resized)
    }
  }

  return () => {
    if (!queued) {
      queued = true
      queueMicrotask(sync)
    }
  }
}

export function useRightPaneGrowth(root: RefObject<HTMLDivElement | null>) {
  const enabled = useStore($expandWindowForRightSidebar)
  const schedule = useMemo(() => (enabled ? rightPaneSync(root) : null), [enabled, root])

  useLayoutEffect(() => {
    schedule?.()

    return schedule ?? undefined
  }, [schedule])

  return schedule
}
