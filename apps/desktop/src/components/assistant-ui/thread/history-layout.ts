import { type RefObject, useCallback, useLayoutEffect, useRef } from 'react'

type HistoryAnchor = { key: string; top: number; explicit: boolean }
const MARKS = '[data-history-anchor], [data-message-id]'

function anchorKey(node: HTMLElement): { key: string; explicit: boolean } | null {
  const part = node.dataset.historyAnchor
  if (part) {
    return { key: part, explicit: true }
  }
  const id = node.dataset.messageId
  return id ? { key: id, explicit: false } : null
}

/** Use visible normal-flow groups. Never force offscreen content-visibility trees to lay out. */
export function captureHistoryAnchors(viewport: HTMLElement): HistoryAnchor[] {
  const bounds = viewport.getBoundingClientRect()
  const candidates: HistoryAnchor[] = []
  const counts = new Map<string, number>()
  // Attribute reads do not force layout. A provider tool id can repeat; do
  // not later identify a different call after the older page is dropped.
  for (const node of viewport.querySelectorAll<HTMLElement>(MARKS)) {
    const key = anchorKey(node)
    if (key) {
      const identity = String(key.explicit) + ':' + key.key
      counts.set(identity, (counts.get(identity) ?? 0) + 1)
    }
  }

  for (const group of viewport.querySelectorAll<HTMLElement>('[data-slot="aui_message-group"]')) {
    const rect = group.getBoundingClientRect()
    if (rect.bottom <= bounds.top || rect.top >= bounds.bottom) {
      continue
    }
    for (const node of group.querySelectorAll<HTMLElement>(MARKS)) {
      const key = anchorKey(node)
      if (!key || counts.get(String(key.explicit) + ':' + key.key) !== 1) {
        continue
      }
      const rect = node.getBoundingClientRect()
      if (rect.height && rect.bottom > bounds.top && rect.top < bounds.bottom) {
        candidates.push({ ...key, top: rect.top - bounds.top })
      }
    }
  }

  // Part-level keys survive a folded assistant changing its outer bubble id.
  return candidates.sort((a, b) => Number(b.explicit) - Number(a.explicit) || Math.abs(a.top) - Math.abs(b.top))
}

export function restoreHistoryAnchors(viewport: HTMLElement, anchors: readonly HistoryAnchor[]): boolean {
  const nodes = [...viewport.querySelectorAll<HTMLElement>(MARKS)]
  for (const anchor of anchors) {
    const matching = nodes.filter(node => {
      const key = anchorKey(node)
      return key?.key === anchor.key && key.explicit === anchor.explicit
    })
    if (matching.length !== 1) {
      continue
    }
    const rect = matching[0].getBoundingClientRect()
    if (!rect.height) {
      continue
    }
    const delta = rect.top - viewport.getBoundingClientRect().top - anchor.top
    if (Math.abs(delta) > 1) {
      viewport.scrollTop += delta
    }
    return true
  }
  return false
}

interface Options {
  enabled: boolean
  sessionKey: string | null | undefined
  page: readonly unknown[]
  viewport: RefObject<HTMLElement | null>
  content: RefObject<HTMLElement | null>
  beforeRestore: () => void
}

/**
 * Capture at network ARRIVAL, not request. The runtime and descendants may
 * commit separately (tool/Markdown/image layout), so hold the same occurrence
 * through mutations and resize, with no idle polling. User input or a new
 * navigation releases the hold.
 */
export function useHistoryLayout({ enabled, sessionKey, page, viewport, content, beforeRestore }: Options) {
  const pending = useRef<HistoryAnchor[] | null>(null)
  const releaseRef = useRef<(() => void) | null>(null)
  const prepareRef = useRef(beforeRestore)
  prepareRef.current = beforeRestore
  const release = useCallback(() => {
    pending.current = null
    releaseRef.current?.()
    releaseRef.current = null
  }, [])

  useLayoutEffect(() => release, [release, sessionKey, enabled])

  const capture = useCallback(() => {
    release()
    if (!enabled || !viewport.current) {
      return
    }
    prepareRef.current()
    pending.current = captureHistoryAnchors(viewport.current)
  }, [enabled, release, viewport])

  useLayoutEffect(() => {
    const anchors = pending.current
    const node = viewport.current
    const body = content.current
    if (!enabled || !anchors?.length || !node || !body) {
      release()
      return
    }
    pending.current = null
    let frame = 0
    let active = true
    const restore = () => {
      if (!active) {
        return
      }

      if (node.dataset.timelineJumping === 'true') {
        release()
        return
      }
      prepareRef.current()
      restoreHistoryAnchors(node, anchors)
    }
    const schedule = () => {
      if (active && !frame) {
        frame = requestAnimationFrame(() => {
          frame = 0
          restore()
        })
      }
    }
    const resize = new ResizeObserver(schedule)
    const mutations = new MutationObserver(schedule)
    resize.observe(body)
    mutations.observe(body, {
      childList: true,
      subtree: true,
      attributes: true,
      attributeFilter: ['data-message-id', 'data-history-anchor']
    })
    const events = ['wheel', 'touchstart', 'pointerdown', 'keydown'] as const
    for (const event of events) {
      node.addEventListener(event, release, { passive: true })
    }
    releaseRef.current = () => {
      active = false
      cancelAnimationFrame(frame)
      resize.disconnect()
      mutations.disconnect()
      for (const event of events) {
        node.removeEventListener(event, release)
      }
    }
    restore()
    schedule()
  }, [enabled, page, viewport, content, release])

  return { capture, release }
}
