/**
 * THE in-app drag primitive. One pointer-capture session (`startDragSession`)
 * owns the machinery every in-app drag shares — threshold, rAF-coalesced
 * moves, cursor/user-select chrome, ghost chip, Esc-as-top-escape-layer,
 * hint publishing, teardown — and a per-kind RESOLVER supplies the semantics:
 * what the pointer is over (`resolveMove` → DropHint) and what a release
 * does (`onCommit`). Pane/tab drags (below) are the first resolver; the
 * sidebar session drag (app/chat/session-drag.ts) is the second. Native
 * HTML5 DnD is reserved for true OS boundaries (Finder file drops) — in-app
 * drags never ride it, so no snap-back animation, no hostile-library
 * armor, and Esc aborts synchronously.
 *
 * Pane drags use the FancyZones engine (zones-engine.ts, ported verbatim):
 * sensitivity-radius hit testing, HighlightedZones state machine, Shift =
 * select-many (combined zone range), ClosestCenter primary on drop. The
 * LAYOUT STAYS FIXED and every zone lights up as a whole-region drop target;
 * NOTHING moves until release (tab reorder included — the strip shows an
 * insertion divider, not a live shuffle). Over a zone's TAB STRIP the drop
 * stacks at the divider's slot; elsewhere the radial position picks
 * center/edge.
 *
 * PERFORMANCE CONTRACT: the layout never restructures mid-drag, so every
 * rect a resolver needs is snapshotted once at drag start (zones AND tab
 * strips) and each pointermove is pure math against those caches — no
 * elementsFromPoint, no getBoundingClientRect, no style writes unless a
 * value actually changed. Moves are coalesced to one hit-test per animation
 * frame, with the pending move flushed synchronously on release so the drop
 * commits at the exact final position.
 */

import type { PointerEvent as ReactPointerEvent } from 'react'

import { browserUiScale, toLayoutRect } from '@/lib/browser-zoom'
import { createDragGhost, type DragGhost } from '@/lib/drag-ghost'
import { ESCAPE_PRIORITY, pushEscapeLayer } from '@/lib/escape-layers'
import { guardGuestPointers } from '@/lib/guest-pointer-guard'
import { reorderCommitHaptic, reorderStepHaptic } from '@/lib/reorder'

import { moveTreePanesToRootEdge } from '../layout-commands'
import { allPaneIds, type DropPosition, type RootEdge } from '../model'
import {
  $dropHint,
  $layoutTree,
  $treeDragging,
  type DropHint,
  mergeTreeZones,
  moveTreePanes,
  reorderTreePanes
} from '../store'
import { clearTabSelection } from '../tab-selection'
import { type EngineZone, HighlightedZones, primaryZone, type ZoneRect } from '../zones-engine'

const DRAG_THRESHOLD_PX = 4

/** Thickness of the workspace-perimeter drop band. Wide enough to hit without
 *  pixel-hunting, thin enough that ordinary zone-edge drops still win. */
const ROOT_EDGE_BAND_PX = 24

/** Normalized radius of the elliptical CENTER region (stack/link). Outside it
 *  the drop targets the dominant-axis edge — the boundary curves with the
 *  zone's aspect ratio instead of snapping at a rigid pixel band, and corners
 *  ease into their nearest edge along the quadrant diagonals. */
const CENTER_RADIUS = 0.62

export function snapshotZones(): EngineZone[] {
  // Stable guest bodies carry group identity for focus/tooltip lookup, but
  // only the tree's placement owns the full zone (including its tab strip).
  return [...document.querySelectorAll<HTMLElement>('[data-tree-group]:not([data-pane-host])')].map(el => {
    const r = el.getBoundingClientRect()

    return { id: el.dataset.treeGroup!, rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom } }
  })
}

/**
 * The layout tree root's perimeter rect. `[data-slot="layout-tree"]` is the
 * real root; the union of zone rects is the fallback for a root that has not
 * laid out yet (jsdom, first frame), so root-edge targeting degrades to the
 * union of the panes the user can see instead of vanishing.
 */
export function snapshotRootRect(zones: readonly EngineZone[] = snapshotZones()): ZoneRect | null {
  const root = document.querySelector<HTMLElement>('[data-slot="layout-tree"]')

  if (root) {
    const box = root.getBoundingClientRect()

    if (box.right > box.left && box.bottom > box.top) {
      const rect = toLayoutRect(box, browserUiScale(root, box))

      return { left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom }
    }
  }

  if (zones.length === 0) {
    return null
  }

  return zones.reduce<ZoneRect>(
    (box, zone) => ({
      left: Math.min(box.left, zone.rect.left),
      top: Math.min(box.top, zone.rect.top),
      right: Math.max(box.right, zone.rect.right),
      bottom: Math.max(box.bottom, zone.rect.bottom)
    }),
    { ...zones[0]!.rect }
  )
}

/**
 * Which workspace perimeter band contains the pointer, if any. The band is
 * measured INSIDE the root rect (a drop on the edge-most zone's outer 24px
 * wraps the whole tree), and the NEAREST edge wins at corners so a 2×2 or
 * 3-column commit is predictable. Outside the root, or in the middle, null.
 */
export function rootEdgeAt(
  root: ZoneRect,
  x: number,
  y: number,
  band: number = ROOT_EDGE_BAND_PX
): RootEdge | null {
  if (x < root.left || x > root.right || y < root.top || y > root.bottom) {
    return null
  }

  const candidates: [RootEdge, number][] = [
    ['left', x - root.left],
    ['right', root.right - x],
    ['top', y - root.top],
    ['bottom', root.bottom - y]
  ]

  let nearest = candidates[0]!

  for (const candidate of candidates) {
    if (candidate[1] < nearest[1]) {
      nearest = candidate
    }
  }

  return nearest[1] <= band ? nearest[0] : null
}

/** Paint (or move) the full-edge preview sheet — the same dashed accent
 *  language as a zone sheet, spanning the half of the workspace the wrap will
 *  take. Plain DOM: hot-path pointer work must not re-render React. */
function paintRootEdgeSheet(el: HTMLDivElement, edge: RootEdge, root: ZoneRect) {
  const pad = 6
  const halfWidth = (root.right - root.left) / 2
  const halfHeight = (root.bottom - root.top) / 2

  const box = {
    left: 0,
    top: 0,
    width: 0,
    height: 0
  }

  if (edge === 'left' || edge === 'right') {
    box.top = root.top + pad
    box.height = root.bottom - root.top - pad * 2
    box.width = halfWidth - pad * 1.5
    box.left = edge === 'left' ? root.left + pad : root.left + halfWidth + pad / 2
  } else {
    box.left = root.left + pad
    box.width = root.right - root.left - pad * 2
    box.height = halfHeight - pad * 1.5
    box.top = edge === 'top' ? root.top + pad : root.top + halfHeight + pad / 2
  }

  el.style.left = `${box.left}px`
  el.style.top = `${box.top}px`
  el.style.width = `${box.width}px`
  el.style.height = `${box.height}px`
  el.dataset.rootEdge = edge
}

function createRootEdgeSheet(): HTMLDivElement {
  const el = document.createElement('div')

  el.setAttribute('aria-hidden', 'true')
  el.dataset.treeRootEdgeSheet = ''
  el.style.cssText =
    'position:fixed;pointer-events:none;z-index:45;border-radius:1rem;border:2px dashed var(--ui-accent);' +
    'background:color-mix(in srgb, var(--ui-accent) 18%, color-mix(in srgb, var(--dt-card) 55%, transparent));' +
    'border-color:color-mix(in srgb, var(--ui-accent) 75%, transparent)'
  document.body.appendChild(el)

  return el
}

/** Radial drop position within `rect`: inside the center ellipse = the center
 *  action (stack/link); outside, the dominant axis picks the edge (VS Code
 *  dock-preview geometry). `centerRadius` sizes the ellipse — larger = more
 *  center, slimmer curved edge bands. */
export function radialPosition(
  rect: { left: number; top: number; right: number; bottom: number },
  x: number,
  y: number,
  centerRadius = CENTER_RADIUS
): DropPosition {
  // Zone-centered coordinates, ±1 at the edge midpoints.
  const dx = ((x - rect.left) / Math.max(1, rect.right - rect.left)) * 2 - 1
  const dy = ((y - rect.top) / Math.max(1, rect.bottom - rect.top)) * 2 - 1

  if (Math.hypot(dx, dy) < centerRadius) {
    return 'center'
  }

  return Math.abs(dx) >= Math.abs(dy) ? (dx < 0 ? 'left' : 'right') : dy < 0 ? 'top' : 'bottom'
}

/** Sub-zone drop position within the zone `groupId` (radial hit-testing). */
export function subZonePosition(zones: EngineZone[], groupId: string, x: number, y: number): DropPosition {
  const rect = zones.find(zone => zone.id === groupId)?.rect

  return rect ? radialPosition(rect, x, y) : 'center'
}

/** One tab's insertion geometry: its pane id + horizontal midpoint. */
interface StripSlot {
  id: string
  mid: number
}

const stripSlots = (strip: HTMLElement): StripSlot[] =>
  [...strip.querySelectorAll<HTMLElement>('[data-tree-tab]')].map(tab => {
    const r = tab.getBoundingClientRect()

    return { id: tab.dataset.treeTab ?? '', mid: r.left + r.width / 2 }
  })

/** Insertion slot from the pointer x against the OTHER tabs' midpoints:
 *  stack BEFORE the returned pane id (`null` = append). `exclude` is the
 *  dragged tab — or the whole selection on a multi-tab drag, so the block
 *  can't target a slot inside itself. */
export function slotBefore(
  slots: StripSlot[],
  x: number,
  exclude: readonly string[] | string = ''
): { before: null | string } {
  const excluded = typeof exclude === 'string' ? [exclude] : exclude

  for (const slot of slots) {
    if (excluded.includes(slot.id)) {
      continue
    }

    if (x < slot.mid) {
      return { before: slot.id }
    }
  }

  return { before: null }
}

/** Drag-start snapshot of one zone's tab strip. Strips never overlap and the
 *  layout never restructures mid-drag, so rect containment replaces a
 *  per-move elementsFromPoint hit test. A drop on a strip STACKS at the
 *  divider's slot — the strip is where tabs live, so it wins over the radial
 *  top-edge band that would otherwise read as "split top". */
export interface StripSnapshot {
  groupId: string
  rect: ZoneRect
  slots: StripSlot[]
}

export function snapshotStrips(): StripSnapshot[] {
  return [...document.querySelectorAll<HTMLElement>('[data-zone-tabstrip]')].map(el => {
    const r = el.getBoundingClientRect()

    return {
      groupId: el.dataset.zoneTabstrip!,
      rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
      slots: stripSlots(el)
    }
  })
}

export const rectContains = (rect: ZoneRect, x: number, y: number, pad = 0) =>
  x >= rect.left - pad && x <= rect.right + pad && y >= rect.top - pad && y <= rect.bottom + pad

const sameHint = (a: DropHint | null, b: DropHint | null) =>
  a?.kind === b?.kind &&
  a?.edge === b?.edge &&
  a?.groupId === b?.groupId &&
  a?.pos === b?.pos &&
  a?.stack?.before === b?.stack?.before &&
  (a?.stack === undefined) === (b?.stack === undefined) &&
  (a?.groupIds?.length ?? 0) === (b?.groupIds?.length ?? 0) &&
  (a?.groupIds ?? []).every((id, i) => b?.groupIds?.[i] === id)

// Drag handles carry NO double-tap. Handles preventDefault pointerdown, so a
// synthesized one is the only way to get it here — and a gesture this machinery
// hands to every handle at once is the wrong home for anything destructive.
// Trackpad double-tap is a separate concern: `@/lib/trackpad-gestures`.

// ---------------------------------------------------------------------------
// The generic drag session (machinery) — resolvers plug in below / elsewhere.
// ---------------------------------------------------------------------------

export interface DragSessionSpec {
  /** Movement crossed the drag threshold: snapshot geometry, set the drag
   *  store(s), dim/mark the source. Runs once. */
  onEngage(x: number, y: number): void
  /** Per-frame target resolution — pure math against drag-start snapshots.
   *  Returns the hint to publish; `null` = deny area (no-drop cursor, a
   *  release commits nothing). */
  resolveMove(x: number, y: number, shift: boolean): DropHint | null
  /** Release over the final published hint (already flushed to the exact
   *  release position). Only called for engaged drags. */
  onCommit(hint: DropHint | null): void
  /** Teardown for both commit and abort — undo whatever onEngage marked. */
  onEnd?(): void
  /** Sub-threshold release = a click on the handle. */
  onTap?(): void
  /** Floating chip following the pointer — for drags whose source doesn't
   *  stay visibly "held" (a sidebar row, unlike a dimmed tab). See
   *  `@/lib/drag-ghost`. */
  ghost?: { label: string }
}

/** After an ENGAGED drag, the release still synthesizes a `click` on the
 *  capture element — swallow exactly that one so a drag can never double as
 *  an activation (row resume, tab close). Committed drags see the click in
 *  the same task burst as pointerup; an Esc abort's click arrives with the
 *  eventual release, so the trap disarms right after it. */
function suppressDragClick(committed: boolean) {
  const swallow = (ev: MouseEvent) => {
    ev.preventDefault()
    ev.stopPropagation()
  }

  window.addEventListener('click', swallow, { capture: true, once: true })

  const disarm = () => window.setTimeout(() => window.removeEventListener('click', swallow, true), 0)

  if (committed) {
    disarm()
  } else {
    window.addEventListener('pointerup', disarm, { capture: true, once: true })
    window.addEventListener('pointercancel', disarm, { capture: true, once: true })
  }
}

/**
 * Begin a drag session from a handle's pointerdown. A sub-threshold release
 * is a click (`onTap`); past the threshold the spec's resolver owns targeting
 * and the machinery owns everything else. Esc aborts instantly: the session
 * registers as the TOP escape layer, tears down synchronously, and nothing
 * commits.
 */
export function startDragSession(e: ReactPointerEvent<HTMLElement>, spec: DragSessionSpec) {
  if (e.button !== 0) {
    return
  }

  const handle = e.currentTarget
  const { pointerId } = e
  const sx = e.clientX
  const sy = e.clientY
  const restoreCursor = document.body.style.cursor
  const restoreSelect = document.body.style.userSelect
  let engaged = false
  let finished = false
  let releaseEscapeLayer: (() => void) | null = null
  let releaseGuests: (() => void) | null = null
  let ghost: DragGhost | null = null
  let cursor: string | null = null
  // rAF-coalesced move processing: the raw handler only records the latest
  // point; all hit testing happens at most once per frame.
  let pending: { x: number; y: number; shift: boolean } | null = null
  let raf = 0

  // Cursor writes are per-frame; only touch the style when the value changes.
  const setCursor = (value: string) => {
    if (cursor !== value) {
      cursor = value
      document.body.style.cursor = value
    }
  }

  const publishHint = (next: DropHint | null) => {
    if (!sameHint($dropHint.get(), next)) {
      if (next?.stack !== undefined && $dropHint.get()?.stack?.before !== next.stack.before) {
        reorderStepHaptic()
      }

      $dropHint.set(next)
    }
  }

  const engage = (x: number, y: number) => {
    engaged = true

    // Capture only once ENGAGED: pre-threshold pointer events must stay
    // untouched so a plain click on the handle (and its children — a row
    // body's own onClick) keeps working. Window-level listeners track the
    // gesture either way.
    try {
      handle.setPointerCapture?.(pointerId)
    } catch {
      // Synthetic events (automation) have no active pointer.
    }

    setCursor('grabbing')
    document.body.style.userSelect = 'none'
    // Webview/iframe guests hit-test in their own process — dragging a tab
    // across the in-app browser would go silent without this.
    releaseGuests = guardGuestPointers()
    // While dragging, Esc belongs to the drag ALONE — lower layers (edit
    // mode, overlays) must not also fire on the same press.
    releaseEscapeLayer = pushEscapeLayer(ESCAPE_PRIORITY.drag)

    if (spec.ghost) {
      ghost = createDragGhost(spec.ghost.label)
    }

    spec.onEngage(x, y)
  }

  const processMove = (x: number, y: number, shift: boolean) => {
    if (!engaged) {
      if (Math.hypot(x - sx, y - sy) < DRAG_THRESHOLD_PX) {
        return
      }

      engage(x, y)
    }

    ghost?.moveTo(x, y)

    const hint = spec.resolveMove(x, y, shift)

    // Over a deny area (no target — titlebar / statusbar / gutters /
    // off-window) the release cancels; the cursor says so up front.
    setCursor(hint ? 'grabbing' : 'no-drop')
    publishHint(hint)
  }

  const flushMove = () => {
    raf = 0

    if (pending) {
      const { shift, x, y } = pending
      pending = null
      processMove(x, y, shift)
    }
  }

  const onMove = (ev: PointerEvent) => {
    pending = { shift: ev.shiftKey, x: ev.clientX, y: ev.clientY }
    raf ||= requestAnimationFrame(flushMove)
  }

  const finish = (commit: boolean, suppressClick = commit) => {
    if (finished) {
      return
    }

    finished = true

    if (raf) {
      cancelAnimationFrame(raf)
      raf = 0
    }

    // The drop must land at the FINAL pointer position, not the last painted
    // frame's — flush the pending move before reading the hint. An abort
    // (Esc / pointercancel / focus loss) skips it: everything is discarded.
    if (commit) {
      flushMove()
    }

    document.body.style.cursor = restoreCursor
    document.body.style.userSelect = restoreSelect
    ghost?.destroy()
    ghost = null
    releaseEscapeLayer?.()
    releaseEscapeLayer = null
    releaseGuests?.()
    releaseGuests = null

    window.removeEventListener('blur', onWindowBlur)
    document.removeEventListener('visibilitychange', onVisibilityChange)
    window.removeEventListener('lostpointercapture', onLostCapture, true)

    try {
      handle.releasePointerCapture?.(pointerId)
    } catch {
      // Mirror of the capture guard.
    }

    window.removeEventListener('pointermove', onMove, true)
    window.removeEventListener('pointerup', onUp, true)
    window.removeEventListener('pointercancel', onCancel, true)
    window.removeEventListener('keydown', onKey, true)

    if (engaged) {
      // A lost window/focus or a lost capture is not followed by this
      // gesture's synthetic click; arming the swallow there would eat the
      // user's next real click on return. Escape and pointerup are in-window.
      if (suppressClick) {
        suppressDragClick(commit)
      }

      if (commit) {
        spec.onCommit($dropHint.get())
      }
    } else if (commit) {
      spec.onTap?.()
    }

    spec.onEnd?.()
    $dropHint.set(null)
    $treeDragging.set(null)
  }

  const onUp = () => finish(true)
  const onCancel = () => finish(false)
  // Focus loss and capture loss mean the gesture is over, not that it landed:
  // without these, alt-tabbing mid-drag stranded the veil, ghost chip, cursor,
  // guest guard and Escape layer until another press.
  const onWindowBlur = () => finish(false)
  const onVisibilityChange = () => {
    if (document.visibilityState === 'hidden') {
      finish(false)
    }
  }
  const onLostCapture = (ev: Event) => {
    if (ev.target === handle) {
      finish(false)
    }
  }

  // Esc aborts the drag — the target selection vanishes and nothing moves,
  // the universal "never mind" for an in-flight drag. Capture-phase + stop so
  // it doesn't also close a pane/overlay behind the drag (the escape layer
  // covers contract-following handlers; the stop covers the rest).
  const onKey = (ev: KeyboardEvent) => {
    if (ev.key === 'Escape') {
      ev.preventDefault()
      ev.stopPropagation()
      finish(false, true)
    }
  }

  window.addEventListener('pointermove', onMove, true)
  window.addEventListener('pointerup', onUp, true)
  window.addEventListener('pointercancel', onCancel, true)
  window.addEventListener('keydown', onKey, true)
  window.addEventListener('blur', onWindowBlur)
  document.addEventListener('visibilitychange', onVisibilityChange)
  window.addEventListener('lostpointercapture', onLostCapture, true)
}

// ---------------------------------------------------------------------------
// Pane drag — the tree's resolver over the generic session.
// ---------------------------------------------------------------------------

interface ReorderContext {
  groupId: string
  /** The tab-strip element; tabs carry `data-tree-tab={paneId}`. */
  strip: HTMLElement
}

/** How far (px) the pointer may stray from the strip before a tab drag stops
 *  being a reorder and becomes a zone move (browser-tab tear-off feel). */
const TEAR_OFF_SLACK_PX = 18

/**
 * Begin a pane drag from any handle. A sub-threshold release is a click
 * (`onTap`, used to activate tabs). With a `reorder` context (tab drags),
 * movement inside the strip targets an insertion slot — the strip renders a
 * divider at it, NOTHING moves until release (placement-on-release, like every
 * other drop); tearing away from the strip converts the drag into a zone move.
 * Zone mode: zones light up, the target's tab strip stacks at its divider slot,
 * Shift extends the highlight range, release drops into the ClosestCenter
 * primary zone. Esc aborts either mode.
 *
 * `ghostLabel` opts into the pointer-following chip (`@/lib/drag-ghost`) — the
 * same "what am I holding" affordance sessions use. The in-strip dim only
 * marks a tab; a header/edit-body drag or a torn-off tab has no held source
 * near the pointer, so the chip carries the pane title along with it.
 */
export function startPaneDrag(
  paneId: string,
  e: ReactPointerEvent<HTMLElement>,
  onTap?: () => void,
  reorder?: ReorderContext,
  ghostLabel?: string,
  /** Multi-tab selection riding this drag (strip order, includes `paneId`).
   *  The whole block moves/reorders together; `paneId` stays the pressed tab
   *  (it fronts at the destination). */
  selection?: readonly string[]
) {
  if (e.button !== 0) {
    return
  }

  e.preventDefault()
  e.stopPropagation()

  // The moving block: the selection when the pressed tab rides one, else just
  // the pressed tab. Order is strip order (selectionFor guarantees it).
  const moving: readonly string[] = selection && selection.length > 1 ? selection : [paneId]

  const highlighted = new HighlightedZones()
  let zones: EngineZone[] = []
  let strips: StripSnapshot[] = []
  let mode: 'reorder' | 'zone' | null = null
  let dimmed: HTMLElement[] = []
  // The workspace perimeter, snapshotted at engage like every other rect. The
  // sheet is plain DOM so a per-frame edge crossing never re-renders React.
  let rootRect: ZoneRect | null = null
  let edgeSheet: HTMLDivElement | null = null
  let paintedEdge: RootEdge | null = null
  // A root-edge wrap cannot change a layout whose every pane is already in
  // flight; painting a sheet for it would promise a move that is a no-op.
  let wholeTree = false

  const hideRootEdgeSheet = () => {
    edgeSheet?.remove()
    edgeSheet = null
    paintedEdge = null
  }

  const showRootEdgeSheet = (edge: RootEdge) => {
    if (!rootRect) {
      return
    }

    edgeSheet ??= createRootEdgeSheet()

    if (paintedEdge !== edge) {
      paintRootEdgeSheet(edgeSheet, edge, rootRect)
      paintedEdge = edge
    }
  }

  /** The perimeter band hint, or null when a strip/Shift/whole-tree drag owns
   *  the drop. Kept out of `resolveMove` so the hot resolver stays flat. */
  const rootEdgeHint = (x: number, y: number, shift: boolean): DropHint | null => {
    if (shift || !rootRect || wholeTree) {
      return null
    }

    const edge = rootEdgeAt(rootRect, x, y)

    if (!edge || strips.some(strip => rectContains(strip.rect, x, y))) {
      return null
    }

    showRootEdgeSheet(edge)

    return { kind: 'root-edge', edge }
  }

  const markSource = () => {
    // Every dragged tab dims for the drag's life — the divider says where they
    // GO, the dim says what MOVES. No live shuffle (placement-on-release).
    if (dimmed.length === 0 && reorder) {
      dimmed = moving
        .map(id => reorder.strip.querySelector<HTMLElement>(`[data-tree-tab="${CSS.escape(id)}"]`))
        .filter((el): el is HTMLElement => el !== null)
    }

    for (const el of dimmed) {
      el.style.setProperty('opacity', '0.45')
    }
  }

  const enterZoneMode = () => {
    mode = 'zone'
    // The layout never restructures mid-drag, so zone/strip/root rects are stable.
    zones = snapshotZones()
    strips = snapshotStrips()
    rootRect = snapshotRootRect(zones)
    const tree = $layoutTree.get()
    const allPanes = tree ? allPaneIds(tree) : []
    wholeTree = allPanes.length > 0 && allPanes.length === moving.length && allPanes.every(id => moving.includes(id))
    $treeDragging.set(paneId)
    markSource()
  }

  // The reorder strip's geometry, snapshotted on first use (same fixed-layout
  // guarantee as the zone snapshots).
  let reorderSnap: { rect: ZoneRect; slots: StripSlot[] } | null = null

  const reorderStrip = () => {
    if (!reorderSnap) {
      const r = reorder!.strip.getBoundingClientRect()
      reorderSnap = {
        rect: { left: r.left, top: r.top, right: r.right, bottom: r.bottom },
        slots: stripSlots(reorder!.strip)
      }
    }

    return reorderSnap
  }

  const withinStrip = (x: number, y: number) =>
    Boolean(reorder) && rectContains(reorderStrip().rect, x, y, TEAR_OFF_SLACK_PX)

  startDragSession(e, {
    ghost: ghostLabel ? { label: ghostLabel } : undefined,
    onTap,

    onEngage(x, y) {
      if (reorder && withinStrip(x, y)) {
        mode = 'reorder'
        markSource()
      } else {
        enterZoneMode()
      }
    },

    resolveMove(x, y, shift) {
      if (mode === 'reorder') {
        if (withinStrip(x, y)) {
          return {
            kind: 'group',
            groupId: reorder!.groupId,
            groupIds: [reorder!.groupId],
            pos: 'center',
            stack: slotBefore(reorderStrip().slots, x, moving)
          }
        }

        // Tear-off: the tab leaves the strip and becomes a zone move.
        enterZoneMode()
      }

      // The workspace perimeter wraps the WHOLE tree. Checked before the fuzzy
      // zone engine, but after exact tab strips: a top-edge drop on a visible
      // strip must still stack into it, not split the root.
      const edgeHint = rootEdgeHint(x, y, shift)

      if (edgeHint) {
        return edgeHint
      }

      hideRootEdgeSheet()

      // A strip is an exact target. Resolve it before the fuzzy zone engine:
      // near a panel seam, proximity can otherwise pick the neighboring sidebar.
      const hitStrip = !shift && strips.find(strip => rectContains(strip.rect, x, y))

      if (hitStrip) {
        return {
          kind: 'group',
          groupId: hitStrip.groupId,
          groupIds: [hitStrip.groupId],
          pos: 'center',
          stack: slotBefore(hitStrip.slots, x, moving)
        }
      }

      // The hint updates on highlight-set changes AND on sub-zone position
      // changes (center/edge regions within the same primary zone).
      const point = { x, y }
      highlighted.update(zones, point, shift)
      let groupIds = [...highlighted.zones()]

      // Spanning multiple zones is EXPLICIT (Shift). Without it, the seam-
      // proximity capture (sensitivity radius grabs both neighbors near a
      // shared edge) collapses to the primary zone — otherwise a drop near a
      // seam silently merges zones the user never asked to merge.
      if (!shift && groupIds.length > 1) {
        const collapsed = primaryZone(zones, groupIds, point)
        groupIds = collapsed ? [collapsed] : []
      }

      const groupId = groupIds.length > 0 ? (primaryZone(zones, groupIds, point) ?? undefined) : undefined

      // Over the target's TAB STRIP the drop stacks at the divider's slot;
      // sub-positions only make sense for a single-zone drop (a Shift-span
      // always merges, pos ignored).
      const strip =
        groupIds.length === 1 && groupId ? strips.find(s => s.groupId === groupId && rectContains(s.rect, x, y)) : null

      const stack = strip ? slotBefore(strip.slots, x, moving) : undefined

      const pos: DropPosition = stack
        ? 'center'
        : groupIds.length === 1 && groupId
          ? subZonePosition(zones, groupId, x, y)
          : 'center'

      return groupIds.length > 0 ? { kind: 'group', groupId, groupIds, pos, stack } : null
    },

    onCommit(hint) {
      // A multi-tab selection is spent by a LANDED drop (reorder or zone) —
      // a deny-area release keeps it, so a missed drop can just be retried.
      const spendSelection = () => {
        if (moving.length > 1) {
          clearTabSelection()
        }
      }

      if (mode === 'reorder' && reorder && hint?.stack !== undefined) {
        // Slot -> index among the OTHER tabs (the block re-inserts there).
        const others = [...reorder.strip.querySelectorAll<HTMLElement>('[data-tree-tab]')]
          .map(el => el.dataset.treeTab)
          .filter((id): id is string => Boolean(id) && !moving.includes(id!))

        const toIndex = hint.stack.before ? others.indexOf(hint.stack.before) : others.length

        if (toIndex >= 0) {
          reorderTreePanes(reorder.groupId, moving, toIndex)
          reorderCommitHaptic()
          spendSelection()
        }
      }

      if (mode === 'zone') {
        if (hint?.kind === 'root-edge' && hint.edge) {
          // Wrap the WHOLE workspace along the perimeter band.
          moveTreePanesToRootEdge(moving, hint.edge, paneId)
          spendSelection()
        } else {
          // Drop what the hint SHOWS — the overlay and the commit share one
          // truth (the raw highlight set can hold both seam neighbors; the hint
          // already collapsed that to the primary unless Shift made the span
          // explicit).
          const targets = hint?.groupIds ?? []

          if (targets.length > 1) {
            // Shift-span: merge the highlighted zones, dropping the block across them.
            mergeTreeZones([...targets], moving, hint?.groupId ?? null)
            spendSelection()
          } else if (hint?.groupId) {
            // strip = stack at the divider slot; center = join the stack;
            // an edge = split the zone and land there. The whole selection
            // rides — the pressed tab fronts at the destination.
            moveTreePanes(
              moving,
              { groupId: hint.groupId, pos: hint.pos ?? 'center', before: hint.stack?.before },
              paneId
            )
            spendSelection()
          }
        }
      }
    },

    onEnd() {
      hideRootEdgeSheet()

      for (const el of dimmed) {
        el.style.removeProperty('opacity')
      }

      highlighted.reset()
    }
  })
}
