import './text-effect.css'

import { browserUiScale } from '@/lib/browser-zoom'
import type { ChatTextEffect } from '@/lib/chat-overlay'
import { reducesEffects } from '@/store/reduced-effects'

import { release, sharedHighlight } from './highlights'
import { scatter } from './scatter'

// Restrict the search to rendered prose. A keep-alive pane can have the
// exact same screen coordinates, so even the initial query must be local.
const TARGETS =
  '[data-slot="aui_assistant-message-content"] .aui-md, [data-slot="aui_user-inline-text"], .discovery-landing-heading .discovery-welcome-title'
const EXCLUDED =
  '[data-tool-row], [data-tool-group], [data-slot="chat-overlay"], a, button, input, textarea, select, option, label, summary, pre, code, kbd, samp, svg, [contenteditable]:not([contenteditable="false"]), [role="button"], [role="link"], [hidden], [aria-hidden="true"], [inert]'

const CREST = 'hermes-text-effect-crest'
const WAKE = 'hermes-text-effect-wake'
const DEFAULT_RADIUS = 160
const MAX_RADIUS = 480
const DEFAULT_DURATION_MS = 900
const MAX_DURATION_MS = 2000
const REDUCED_MOTION_MS = 500
const MAX_TEXT_NODES = 300
const MAX_WORDS = 160
const BAND_PX = 28

interface Word {
  distance: number
  range: Range
}

const noop = () => {}

function clamp(value: number | undefined, fallback: number, max: number) {
  return Number.isFinite(value) && (value as number) > 0 ? Math.min(value as number, max) : fallback
}

function highlightsSupported() {
  return typeof CSS !== 'undefined' && !!CSS.highlights && typeof Highlight === 'function'
}

function intersects(rect: DOMRect, cx: number, cy: number, radius: number) {
  const dx = Math.max(rect.left - cx, 0, cx - rect.right)
  const dy = Math.max(rect.top - cy, 0, cy - rect.bottom)

  return dx * dx + dy * dy <= radius * radius
}

function isVisible(element: Element) {
  const view = element.ownerDocument.defaultView
  const style = view?.getComputedStyle(element)

  return !style || (style.visibility !== 'hidden' && style.display !== 'none' && Number(style.opacity) !== 0)
}

// Both transcript blocks and wrapped text advance down the page. Seek to the
// first row in the effect's visible band before spending the measurement budget.
function firstAtY(length: number, top: number, rectAt: (index: number) => DOMRect) {
  let low = 0
  let high = length
  let first = length
  while (low < high) {
    const mid = Math.floor((low + high) / 2)
    let index = mid
    let rect = rectAt(index)
    // Collapsed whitespace and hidden blocks have no useful position.
    while (!rect.height && index + 1 < high) {
      rect = rectAt(++index)
    }
    if (rect.height && rect.bottom <= top) {
      low = index + 1
    } else {
      if (rect.height) {
        first = index
      }
      high = mid
    }
  }
  return first
}

function nearbyText(root: Element, probe: Range, clippedTop: number | null, limit: number) {
  const walker = root.ownerDocument.createTreeWalker(root, NodeFilter.SHOW_TEXT)
  const nodes: Node[] = []
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (node.nodeValue?.trim() && !node.parentElement?.closest(EXCLUDED)) {
      nodes.push(node)
      if (clippedTop === null && nodes.length === limit) {
        break
      }
    }
  }
  if (clippedTop === null || nodes.length <= limit) {
    return nodes
  }
  const textBox = (index: number) => {
    probe.selectNodeContents(nodes[index])
    return probe.getBoundingClientRect()
  }
  // Text jumps back up at each column boundary. Only row bottoms stay ordered.
  const first = firstAtY(
    nodes.length,
    clippedTop,
    index => nodes[index].parentElement?.closest('tr')?.getBoundingClientRect() ?? textBox(index)
  )
  const row = nodes[first]?.parentElement?.closest('tr')
  if (!row || row.getBoundingClientRect().top >= clippedTop) {
    return nodes.slice(first, first + limit)
  }

  // Skip each cell's clipped prefix so it cannot crowd later visible rows out of the budget.
  const visible: Node[] = []
  let cursor = first
  let searches = 0
  for (const cell of row.cells) {
    const start = cursor
    while (cursor < nodes.length && cell.contains(nodes[cursor])) {
      cursor++
    }
    if (cursor === start) {
      continue
    }
    const from = start + firstAtY(cursor - start, clippedTop, index => textBox(start + index))
    visible.push(...nodes.slice(from, Math.min(cursor, from + limit - visible.length)))
    if (visible.length === limit || ++searches === limit) {
      break
    }
  }
  return visible.concat(nodes.slice(cursor, cursor + limit - visible.length))
}

function visibleWords(node: Node, probe: Range, top: number, graphemes?: Intl.Segmenter) {
  const text = node.nodeValue ?? ''
  const pattern = /\S+/g
  let start = firstAtY(text.length, top, index => {
    probe.setStart(node, index)
    probe.setEnd(node, index + 1)
    return probe.getBoundingClientRect()
  })
  // Ripple needs the whole wrapped word. Scatter needs only the first intact
  // grapheme in the band: a single unspaced word can span thousands of lines.
  if (graphemes) {
    // Look up one boundary without iterating through the clipped prefix.
    start = graphemes.segment(text).containing(start)?.index ?? start
  } else {
    while (start > 0 && start < text.length && /\S/.test(text[start - 1])) {
      start--
    }
  }
  pattern.lastIndex = start
  return text.matchAll(pattern)
}

function collectWords(
  surface: HTMLElement,
  viewport: DOMRect,
  cx: number,
  cy: number,
  radius: number,
  graphemes?: Intl.Segmenter
): Word[] {
  const doc = surface.ownerDocument
  let budget = 640
  const words: Word[] = []
  const top = Math.max(viewport.top, cy - radius)
  const bottom = Math.min(viewport.bottom, cy + radius)
  const roots = surface.querySelectorAll(TARGETS)
  const first = firstAtY(roots.length, top, index => roots[index].getBoundingClientRect())
  const probe = doc.createRange()
  let textNodes = 0

  function collectNodeWords(node: Node, clipped: boolean) {
    const matches = clipped ? visibleWords(node, probe, top, graphemes) : (node.nodeValue ?? '').matchAll(/\S+/g)
    for (const match of matches) {
      if (--budget < 0) {
        break
      }
      const range = doc.createRange()
      range.setStart(node, match.index)
      range.setEnd(node, match.index + match[0].length)

      const rect = range.getBoundingClientRect()
      if (rect.top > bottom) {
        break
      }
      const onScreen =
        rect.width > 0 &&
        rect.height > 0 &&
        rect.bottom > viewport.top &&
        rect.right > viewport.left &&
        rect.top < viewport.bottom &&
        rect.left < viewport.right

      if (onScreen && intersects(rect, cx, cy, radius)) {
        const distance = Math.hypot(rect.left + rect.width / 2 - cx, rect.top + rect.height / 2 - cy)
        words.push({ distance, range })
      }
    }
  }

  for (let i = first; i < roots.length && i < first + 64; i++) {
    const root = roots[i]
    const box = root.getBoundingClientRect()
    if (box.top > bottom || textNodes >= MAX_TEXT_NODES || budget <= 0) {
      break
    }
    if (!intersects(box, cx, cy, radius) || root.closest(EXCLUDED) || !isVisible(root)) {
      continue
    }

    for (const node of nearbyText(root, probe, box.top < top ? top : null, MAX_TEXT_NODES - textNodes)) {
      if (budget <= 0) {
        break
      }
      probe.selectNodeContents(node)
      const bounds = probe.getBoundingClientRect()
      if (bounds.bottom <= top || bounds.top > bottom || !isVisible(node.parentElement as Element)) {
        continue
      }
      textNodes += 1
      collectNodeWords(node, bounds.top < top)
    }
  }

  return words.sort((a, b) => a.distance - b.distance).slice(0, MAX_WORDS)
}

function prefersReducedMotion(doc: Document) {
  return doc.defaultView?.matchMedia?.('(prefers-reduced-motion: reduce)').matches === true
}

/**
 * Plays one text effect and returns an idempotent cancel. Unsupported environments,
 * empty neighborhoods and detached surfaces resolve to a no-op.
 */
export function playTextEffect(surface: HTMLElement, options: ChatTextEffect, floor?: number): () => void {
  const doc = surface.ownerDocument
  const view = doc.defaultView

  if (reducesEffects(doc)) {
    return noop
  }

  if (!view || !surface.isConnected || !highlightsSupported() || !Number.isFinite(options.x + options.y)) {
    return noop
  }

  const bounds = surface.querySelector<HTMLElement>('[data-slot="composer-bounds"]')
  if (!bounds) {
    return noop
  }
  const origin = bounds.getBoundingClientRect()
  const scale = browserUiScale(bounds, origin)
  const radius = clamp(options.radius, DEFAULT_RADIUS, MAX_RADIUS) * scale
  const reduced = prefersReducedMotion(doc)
  const duration = reduced ? REDUCED_MOTION_MS : clamp(options.durationMs, DEFAULT_DURATION_MS, MAX_DURATION_MS)
  const useScatter = options.mode === 'scatter' && !reduced && floor !== undefined && floor > 0
  if (useScatter && typeof Intl.Segmenter !== 'function') {
    return noop
  }
  const graphemes = useScatter ? new Intl.Segmenter(undefined, { granularity: 'grapheme' }) : undefined
  const cx = origin.left + options.x * scale
  const cy = origin.top + options.y * scale
  const words = collectWords(surface, origin, cx, cy, radius, graphemes)

  if (words.length === 0) {
    return noop
  }

  if (useScatter && graphemes) {
    const layer = surface.querySelector<HTMLElement>('[data-slot="chat-overlay"]') ?? bounds
    return scatter({
      surface,
      layer,
      origin,
      scale,
      floor: Math.min(floor, origin.height / scale),
      graphemes,
      words,
      radius,
      options,
      duration: clamp(options.durationMs, 5500, 6000)
    })
  }

  const crest = new Set<Range>()
  const wake = new Set<Range>()
  let frame = 0
  let done = false

  const paint = (into: Set<Range>, name: string, next: Range[]) => {
    release(name, into)
    into.clear()

    if (next.length === 0) {
      return
    }

    const highlight = sharedHighlight(name)

    for (const range of next) {
      into.add(range)
      highlight.add(range)
    }
  }

  const cleanup = () => {
    if (done) {
      return
    }

    done = true
    view.cancelAnimationFrame(frame)
    view.clearTimeout(timer)
    release(CREST, crest)
    release(WAKE, wake)
    crest.clear()
    wake.clear()
  }

  const timer = view.setTimeout(cleanup, duration)

  if (reduced) {
    paint(
      wake,
      WAKE,
      words.map(word => word.range)
    )

    return cleanup
  }

  const start = view.performance.now()

  const tick = (now: number) => {
    if (done) {
      return
    }
    if (reducesEffects(doc)) {
      cleanup()
      return
    }

    const front = (radius * Math.min(now - start, duration)) / duration
    const crestRanges: Range[] = []
    const wakeRanges: Range[] = []

    for (const { distance, range } of words) {
      if (Math.abs(distance - front) <= BAND_PX / 2) {
        crestRanges.push(range)
      } else if (distance < front && front - distance <= BAND_PX * 2) {
        wakeRanges.push(range)
      }
    }

    paint(crest, CREST, crestRanges)
    paint(wake, WAKE, wakeRanges)
    frame = view.requestAnimationFrame(tick)
  }

  tick(start)

  return cleanup
}
