import type { CollisionDetection, useSensors } from '@dnd-kit/core'
import { closestCenter, DndContext, type DragEndEvent, type DragMoveEvent, type DragStartEvent } from '@dnd-kit/core'
import { arrayMove, SortableContext, useSortable, verticalListSortingStrategy } from '@dnd-kit/sortable'
import { atom } from 'nanostores'
import type * as React from 'react'
import { useEffect, useRef } from 'react'

import { ESCAPE_PRIORITY, pushEscapeLayer } from '@/lib/escape-layers'

import { DROP_HOVER_ATTR } from '../drop-hover'

import { isOverPortalProject, portalProjectTookDrop } from './portal/portal-project-drop'

// Sidebar reordering is a strictly vertical list. The dragged item's transform
// is rendered Y-only in useSortableBindings (no x, no scale); this just stops
// dnd-kit's auto-scroll from dragging the rail — or the window — sideways when
// the pointer nears an edge, killing the horizontal "drag to valhalla".
const reorderAutoScroll = { threshold: { x: 0, y: 0.2 } }

// Small vertical overshoot past the first/last row keeps intentional edge
// reorders from snapping back, while clamping to the scroll viewport keeps
// off-screen rows scrolled behind headers or Pinned from matching.
const VERTICAL_EDGE_SLACK_PX = 16

function verticalScrollClip(node: HTMLElement | null): { bottom: number; top: number } {
  let top = -Infinity
  let bottom = Infinity

  for (let el = node?.parentElement ?? null; el && el !== document.body; el = el.parentElement) {
    const { overflowY } = getComputedStyle(el)

    if (overflowY !== 'auto' && overflowY !== 'scroll') {
      continue
    }

    const rect = el.getBoundingClientRect()

    if (rect.height > 0) {
      top = Math.max(top, rect.top)
      bottom = Math.min(bottom, rect.bottom)
    }
  }

  return { bottom, top }
}

function pointerCoordinatesFor(event: Event, delta: { x: number; y: number }): { x: number; y: number } | null {
  if ('clientX' in event && 'clientY' in event) {
    const { clientX, clientY } = event as MouseEvent

    if (typeof clientX === 'number' && typeof clientY === 'number') {
      return { x: clientX + delta.x, y: clientY + delta.y }
    }
  }

  if ('touches' in event) {
    const touch = (event as TouchEvent).touches?.[0] ?? (event as TouchEvent).changedTouches?.[0]

    if (touch) {
      return { x: touch.clientX + delta.x, y: touch.clientY + delta.y }
    }
  }

  return null
}

// A sideways carry belongs to the workspace's session drag, not this sortable
// list. closestCenter alone always finds a row, even several panes away.
const withinListClosestCenter: CollisionDetection = args => {
  const pointer = args.pointerCoordinates

  if (pointer) {
    let left = Infinity
    let top = Infinity
    let right = -Infinity
    let bottom = -Infinity

    // Keep closest-center sorting in the gaps between rows, but do not
    // nominate an over target outside the list's visible sidebar region.
    for (const rect of args.droppableRects.values()) {
      left = Math.min(left, rect.left)
      top = Math.min(top, rect.top)
      right = Math.max(right, rect.right)
      bottom = Math.max(bottom, rect.bottom)
    }

    if (left > right || top > bottom) {
      return []
    }

    const sampleNode = args.droppableContainers.find(container => container.node.current)?.node.current ?? null
    // Use the enclosing sidebar's horizontal span when present so drifting into
    // sidebar padding or scrollbar gutters does not abort vertical reordering,
    // while crossing into a workspace pane (LTR or RTL) cuts off immediately.
    const sidebarRect = sampleNode?.closest<HTMLElement>('[data-slot="sidebar"]')?.getBoundingClientRect()
    const minX = sidebarRect && sidebarRect.width > 0 ? sidebarRect.left : left
    const maxX = sidebarRect && sidebarRect.width > 0 ? sidebarRect.right : right
    const clip = verticalScrollClip(sampleNode)
    const minY = Math.max(top - VERTICAL_EDGE_SLACK_PX, clip.top)
    const maxY = Math.min(bottom + VERTICAL_EDGE_SLACK_PX, clip.bottom)

    if (pointer.x < minX || pointer.x > maxX || pointer.y < minY || pointer.y > maxY) {
      return []
    }
  }

  // Keyboard drags do not have pointer coordinates.
  return closestCenter(args)
}

// One self-contained, nesting-safe reorderable list. It owns its DndContext, so a
// drag only ever collides with THIS list's own items — drop it at any depth (repos,
// worktrees, sessions) and reordering "just works" without leaking into the lists
// around or inside it. Pair each item with useSortableBindings(id); the list reports
// the new id order and the caller persists it. This is the single generic primitive
// behind every reorderable surface in the sidebar.
/** A place outside the list where an item can be let go instead of being moved within it. */
export interface OutsideDrop {
  accepts: (id: string) => boolean
  onDrop: (id: string) => void
  target: () => HTMLElement | null
}

/** Whether a sidebar-row drag that can land on Pinned is in flight. An empty Pinned shelf stands out
 *  of flow at rest; this flag — or a session's own tab drag, `$treeDragging` — brings it out so the
 *  lifted row has a hit-testable drop target (HADESK-132). DndContext keeps no dragging state of
 *  its own and `elementsFromPoint` skips `visibility: hidden`, so the shelf must be shown the moment
 *  a row lifts. */
export const $sessionListPinDragging = atom(false)

/** Clears the shared pin-drag flag, but only for the list that armed it: a second list unmounting
 *  mid-drag (a search, a fold) must not drop another list's in-flight signal. */
function endPinDrag(armed: { current: boolean }) {
  if (armed.current) {
    armed.current = false
    $sessionListPinDragging.set(false)
  }
}

export function ReorderableList({
  children,
  ids,
  onReorder,
  outside,
  sensors
}: {
  children: React.ReactNode
  ids: string[]
  onReorder?: (ids: string[]) => void
  outside?: OutsideDrop
  sensors?: ReturnType<typeof useSensors>
}) {
  // The outside target the dragged item is over, wearing the drop mark.
  const over = useRef<HTMLElement | null>(null)
  // Whether THIS list armed the shared pin-drag flag: only then does it clear it on teardown.
  const pinDrag = useRef(false)
  // Claim the app's drag Escape layer for the duration of a sidebar drag so Esc only cancels the drag (HADESK-169).
  const releaseEscapeRef = useRef<(() => void) | null>(null)

  const releaseDragEscape = () => {
    releaseEscapeRef.current?.()
    releaseEscapeRef.current = null
  }

  // dnd-kit rebuilds its sortable context, re-rendering every item, whenever `items` is a new
  // array: callers build `ids` per render, so hand it the same one until the order changes.
  const items = useRef(ids)

  if (ids.length !== items.current.length || ids.some((id, index) => id !== items.current[index])) {
    items.current = ids
  }

  const mark = (target: HTMLElement | null) => {
    if (target !== over.current) {
      over.current?.removeAttribute(DROP_HOVER_ATTR)
      target?.setAttribute(DROP_HOVER_ATTR, 'true')
      over.current = target
    }
  }

  // A list that goes away mid-drag (a search starts, the route changes) takes its mark and its pin
  // signal with it.
  useEffect(
    () => () => {
      over.current?.removeAttribute(DROP_HOVER_ATTR)
      endPinDrag(pinDrag)
      releaseDragEscape()
    },
    []
  )

  // The lift that can pin brings Pinned's shelf out at once (HADESK-132): its drop target must be
  // visible for `elementsFromPoint` to hit-test it, and the drag snapshots geometry on the way up.
  const handleDragStart = ({ active }: DragStartEvent) => {
    releaseDragEscape()
    releaseEscapeRef.current = pushEscapeLayer(ESCAPE_PRIORITY.drag)

    if (outside?.accepts(String(active.id))) {
      pinDrag.current = true
      $sessionListPinDragging.set(true)
    }
  }

  const handleDragMove = ({ activatorEvent, active, delta }: DragMoveEvent) => {
    const { initial, translated } = active.rect.current
    const target = initial && translated && outside?.accepts(String(active.id)) ? outside.target() : null

    if (!initial || !translated || !target) {
      mark(null)

      return
    }

    // Hit-test the pointer's real coordinates rather than the row midpoint
    // (translated.left + width/2 lags behind the pointer when grabbed right of
    // center, leaving Pinned hovered while the pointer is already in a chat pane's
    // split band). Fall back to the translated midpoint for keyboard drags.
    const pointer = pointerCoordinatesFor(activatorEvent, delta)
    const under = document.elementsFromPoint(
      pointer ? pointer.x : translated.left + translated.width / 2,
      pointer ? pointer.y : translated.top + translated.height / 2
    )

    // Projects sit inside the section where a pinned chat unpins. One that cannot take the chat (it is
    // already there, or belongs to another agent) leaves it alone rather than taking its pin.
    mark(under.includes(target) && !isOverPortalProject(under, target) ? target : null)
  }

  const handleDragEnd = ({ activatorEvent, active, over: overItem }: DragEndEvent) => {
    const dropped = over.current

    mark(null)
    endPinDrag(pinDrag)
    releaseDragEscape()
    // dnd-kit only restores focus for keyboard drags; after a pointer drop the
    // browser leaves :focus on the grab handle, which keeps a focus-within
    // grabber/affordance reveal stuck "on". Drop that focus so the row returns
    // to its resting state once the pointer moves away.
    if (!(activatorEvent instanceof KeyboardEvent)) {
      ;(document.activeElement as HTMLElement | null)?.blur()
    }

    // The same release was over a project, which answered it: it must not also reorder, pin or unpin.
    if (portalProjectTookDrop()) {
      return
    }

    if (dropped) {
      outside?.onDrop(String(active.id))

      return
    }

    if (!onReorder || !overItem || active.id === overItem.id) {
      return
    }

    const from = ids.indexOf(String(active.id))
    const to = ids.indexOf(String(overItem.id))

    if (from >= 0 && to >= 0) {
      onReorder(arrayMove(ids, from, to))
    }
  }

  return (
    <DndContext
      autoScroll={reorderAutoScroll}
      collisionDetection={withinListClosestCenter}
      onDragCancel={() => {
        mark(null)
        endPinDrag(pinDrag)
        releaseDragEscape()
      }}
      onDragEnd={handleDragEnd}
      onDragMove={outside && handleDragMove}
      onDragStart={handleDragStart}
      sensors={sensors}
    >
      <SortableContext
        disabled={{ draggable: false, droppable: !onReorder }}
        items={items.current}
        strategy={verticalListSortingStrategy}
      >
        {children}
      </SortableContext>
    </DndContext>
  )
}

export function useSortableBindings(id: string) {
  const { attributes, isDragging, listeners, setNodeRef, transform, transition } = useSortable({ id })
  // The FULL handle (role/tabIndex + dnd-kit's keyboard and pointer
  // activators) belongs on the grabber only. Row shells forward just
  // `onPointerDown` from it: a keyboard activator on a container makes every
  // focused descendant control (the ⋯ menu button) arm a drag on Space, and
  // an armed KeyboardSensor then eats Space/Enter window-wide — the rename
  // dialog swallowed spaces (#83617).
  const dragHandleProps: React.HTMLAttributes<HTMLElement> = { ...attributes, ...listeners }

  return {
    dragging: isDragging,
    dragHandleProps,
    ref: setNodeRef,
    reorderable: true as const,
    style: {
      // Uniform vertical list: only ever translate on Y. Ignoring x and the
      // scaleX/scaleY that CSS.Transform.toString would emit keeps a dragged
      // group/row from drifting sideways or morphing its size mid-drag.
      transform: transform ? `translate3d(0px, ${transform.y}px, 0)` : undefined,
      transition: isDragging ? undefined : transition,
      willChange: isDragging ? 'transform' : undefined
    }
  }
}

/**
 * A row shell owns the presses that STARTED inside its own DOM, and nothing
 * else. React re-dispatches an event fired in a PORTAL along the REACT tree,
 * so a pointerdown on a dialog's input — `DialogContent` portals into `<body>`
 * — still arrives at the row shell that rendered the dialog, carrying a
 * `target` outside the row. Those presses belong to the dialog: selecting a
 * session title in the rename input must not arm a reorder or lift the row onto
 * the shared drag session (the pointer-side sibling of the Space leak #83617
 * fixed on the keyboard side). Gate the shell's own `onPointerDown` with this
 * BEFORE its `[data-reorder-handle], [data-row-actions]` exclusion — that
 * selector walks the DOM, where a portal's content has neither marker.
 *
 * A finger's press is the list's scroll, never the row's drag: armed on touch,
 * a few pixels of a swipe lift the row before the browser takes the pan.
 */
export function shellOwnsPress(event: React.PointerEvent<HTMLElement>) {
  const target = event.target

  return event.pointerType !== 'touch' && target instanceof Node && event.currentTarget.contains(target)
}
