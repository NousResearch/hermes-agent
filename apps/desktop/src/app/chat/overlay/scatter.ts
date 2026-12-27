import type { ChatTextEffect } from '@/lib/chat-overlay'
import { reducesEffects } from '@/store/reduced-effects'

import { release, sharedHighlight } from './highlights'

const MASK = 'hermes-text-effect-scatter'
const MAX_GLYPHS = 360

interface Scene {
  surface: HTMLElement
  layer: HTMLElement
  origin: DOMRect
  scale: number
  floor: number
  graphemes: Intl.Segmenter
  words: { range: Range }[]
  radius: number
  options: ChatTextEffect
  duration: number
}

interface Glyph {
  range: Range
  letter: string
  x: number
  y: number
  font: string
  color: string
  dx: number
  drop: number
  lift: number
  delay: number
}

// A message can extend above a pinned prompt, below the viewport or outside a
// horizontally scrolled table. Never lift those hidden letters onto the stage.
function inkBox(element: Element, origin: DOMRect, scale: number) {
  let { top, bottom, left, right } = origin
  for (let el: Element | null = element; el && !el.hasAttribute('data-chat-surface'); el = el.parentElement) {
    const style = getComputedStyle(el)
    const clip = el.hasAttribute('data-sticky-prompt-clip')
    if (!clip && style.overflowX === 'visible' && style.overflowY === 'visible') {
      continue
    }
    const box = el.getBoundingClientRect()
    if (clip || style.overflowY !== 'visible') {
      const inset = clip ? Number(style.getPropertyValue('--sticky-prompt-clip')) * scale : 0
      top = Math.max(top, box.top + inset)
      bottom = Math.min(bottom, box.bottom)
    }
    if (style.overflowX !== 'visible') {
      left = Math.max(left, box.left)
      right = Math.min(right, box.right)
    }
  }
  const style = getComputedStyle(element)
  return {
    top,
    bottom,
    left,
    right,
    color: style.color,
    font: `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`
  }
}

function flight(scene: Scene, range: Range, letter: string, ink: ReturnType<typeof inkBox>): Glyph | null {
  const { origin, scale, floor, options, radius } = scene
  const box = range.getBoundingClientRect()
  const cx = box.left + box.width / 2
  const cy = box.top + box.height / 2
  if (!box.width || !box.height || cx < ink.left || cx > ink.right || cy < ink.top || cy > ink.bottom) {
    return null
  }
  const x = (cx - origin.left) / scale
  const y = (cy - origin.top) / scale
  const distance = Math.hypot(x - options.x, y - options.y)
  if (y >= floor || distance > radius / scale) {
    return null
  }
  const direction = x < options.x ? -1 : 1
  const room = direction < 0 ? x : origin.width / scale - x
  const dx = direction * Math.max(0, Math.min(230, room - box.width / scale / 2 - 10)) * Math.random() ** 1.4
  const mound = Math.max(0, 1 - Math.abs(x + dx - options.x) / 300)
  return {
    range,
    letter,
    x,
    y,
    dx,
    font: ink.font,
    color: ink.color,
    drop: floor - y - box.height / scale / 2 - Math.random() * (6 + mound * 28),
    lift: Math.min(y * 0.86, 70 + Math.random() * 150),
    delay: ((distance * scale) / radius) * 0.05
  }
}

function collectGlyphs(scene: Scene) {
  const glyphs: Glyph[] = []
  const styles = new Map<Element, ReturnType<typeof inkBox>>()
  let budget = 1024
  for (const { range } of scene.words) {
    const node = range.startContainer
    const parent = node.parentElement!
    if (parent.checkVisibility?.({ opacityProperty: true, visibilityProperty: true }) === false) {
      continue
    }
    const ink = styles.get(parent) ?? inkBox(parent, scene.origin, scene.scale)
    styles.set(parent, ink)
    // Do not segment an entire unbroken message to paint a handful of letters.
    const text = (node.nodeValue ?? '').slice(range.startOffset, Math.min(range.endOffset, range.startOffset + 4096))
    for (const { index, segment } of scene.graphemes.segment(text)) {
      if (--budget < 0 || glyphs.length === MAX_GLYPHS) {
        return glyphs
      }
      const start = range.startOffset + index
      if (index + segment.length === text.length && start + segment.length < range.endOffset) {
        break
      }
      const part = range.cloneRange()
      part.setStart(node, start)
      part.setEnd(node, start + segment.length)
      const glyph = flight(scene, part, segment, ink)
      if (glyph) {
        glyphs.push(glyph)
      }
    }
  }
  return glyphs
}

/** One clock in each direction, including both diminishing bounces. */
function paint(ctx: CanvasRenderingContext2D, glyph: Glyph, time: number, color: string) {
  const u = Math.min(1, Math.max(0, time / 0.21))
  const v = Math.min(1, Math.max(0, (time - 0.21) / 0.055))
  const w = Math.min(1, Math.max(0, (time - 0.265) / 0.035))
  const bounce = 4 * (15 * v * (1 - v) + 4 * w * (1 - w))
  const x = glyph.x + glyph.dx * (0.93 * u * (2 - u) + 0.05 * v + 0.02 * w)
  const y = glyph.y + glyph.drop * u * u - 4 * glyph.lift * u * (1 - u) - bounce
  ctx.font = glyph.font
  ctx.fillStyle = color
  ctx.fillText(glyph.letter, x, y)
}

/** A host canvas lets ink travel beyond clipped paragraphs without opening
 * their overflow, adding text nodes or reflowing the transcript. */
export function scatter(scene: Scene) {
  const { surface, layer, scale, origin, duration } = scene
  const doc = surface.ownerDocument
  const view = doc.defaultView!
  const width = origin.width / scale
  const height = scene.floor
  const canvas = doc.createElement('canvas')
  const ctx = canvas.getContext('2d')
  if (!ctx) {
    return () => {}
  }
  const glyphs = collectGlyphs(scene)
  if (!glyphs.length) {
    return () => {}
  }
  glyphs.sort((a, b) => Math.round(a.y) - Math.round(b.y) || a.x - b.x)
  const ratio = Math.min(view.devicePixelRatio * scale, 2, 4096 / Math.max(width, height))
  canvas.width = Math.ceil(width * ratio)
  canvas.height = Math.ceil(height * ratio)
  canvas.style.width = `${width}px`
  canvas.style.height = `${height}px`
  canvas.className = 'chat-text-scatter'
  canvas.setAttribute('aria-hidden', 'true')
  ctx.scale(ratio, ratio)
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  const accent = getComputedStyle(layer).getPropertyValue('--ui-accent').trim()
  layer.prepend(canvas)
  const listeners = new AbortController()
  const watcher = new MutationObserver(cancel)
  // Live ranges re-anchor to a connected ancestor when React removes a block.
  // Keep the original parents to detect replacement of the whole subtree.
  const parents = [...new Set(glyphs.map(g => g.range.startContainer.parentElement!))]
  for (const parent of parents) {
    watcher.observe(parent, { childList: true, characterData: true, subtree: true })
  }
  let frame = 0
  const timer = view.setTimeout(cancel, duration)
  function cancel() {
    if (listeners.signal.aborted) {
      return
    }
    listeners.abort()
    watcher.disconnect()
    view.cancelAnimationFrame(frame)
    view.clearTimeout(timer)
    release(
      MASK,
      glyphs.map(g => g.range)
    )
    parents.length = 0
    glyphs.length = 0
    canvas.remove()
    canvas.width = canvas.height = 0
  }
  const opts = { capture: true, signal: listeners.signal }
  surface.addEventListener('scroll', cancel, opts)
  surface.addEventListener('input', cancel, opts)
  view.addEventListener('resize', cancel, opts)
  view.matchMedia?.('(prefers-reduced-motion: reduce)').addEventListener?.('change', cancel, opts)
  const start = view.performance.now()
  const draw = (now: number) => {
    const progress = Math.max(0, now - start) / duration
    if (
      progress >= 1 ||
      !canvas.isConnected ||
      reducesEffects(surface.ownerDocument) ||
      parents.some(parent => !surface.contains(parent))
    ) {
      cancel()
      return
    }
    const mask = sharedHighlight(MASK)
    ctx.clearRect(0, 0, width, height)
    for (const [index, glyph] of glyphs.entries()) {
      const finish = 0.77 + (0.22 * index) / Math.max(1, glyphs.length - 1)
      const time = Math.min(progress - glyph.delay, finish - progress)
      if (time < 0) {
        mask.delete(glyph.range)
      } else {
        if (!mask.has(glyph.range)) {
          mask.add(glyph.range)
        }
        const glint = Math.abs((progress - 0.36) / 0.1 - (glyph.x + glyph.dx) / width) < 0.09
        paint(ctx, glyph, time, (glint || (progress > 0.5 && time < 0.035)) && accent ? accent : glyph.color)
      }
    }
    frame = view.requestAnimationFrame(draw)
  }
  draw(start)
  return cancel
}
