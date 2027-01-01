import type { KeyboardEvent } from 'react'

import { scrollParent } from './windowed-rows'

const ROW_STEP: Record<string, (index: number, count: number) => number> = {
  ArrowDown: (index, count) => Math.min(index + 1, count - 1),
  ArrowUp: index => Math.max(index - 1, 0),
  Home: () => 0,
  End: (_, count) => count - 1
}

const EDGE: Record<string, 'end' | 'start'> = { End: 'end', Home: 'start' }
const EDGE_WAIT_FRAMES = 10

// Each key press supersedes a Home or End still waiting for its list to reach the edge.
let keyPresses = 0
// That pending Home or End: the scroller it moved and where it was before.
let pendingEdge: { scrollTop: number; scroller: HTMLElement } | null = null

function rowButtons(container: HTMLElement) {
  return [...container.querySelectorAll<HTMLElement>('[data-slot="row-button"]')].filter(
    row => !row.closest('[hidden], [inert]')
  )
}

/** Arrow keys walk the visible rows (sections, machines, agents, chats); Tab still reaches row actions. */
export function moveRowFocus(event: KeyboardEvent<HTMLElement>) {
  const step = ROW_STEP[event.key]
  const target = event.target as HTMLElement

  if (!step || target.dataset.slot !== 'row-button') {
    return
  }

  const press = ++keyPresses
  const container = event.currentTarget
  const rows = rowButtons(container)
  const next = rows[step(rows.indexOf(target), rows.length)]
  const superseded = pendingEdge
  pendingEdge = null
  // A long list mounts only the rows near the viewport: Home or End landing in one that stops
  // short of that edge scrolls there first, then focuses the edge row once it mounts.
  const edge = EDGE[event.key]
  const windowed = edge ? next?.closest<HTMLElement>(`[data-slot="windowed-rows"][data-clipped-${edge}]`) : null
  const scroller = windowed ? scrollParent(windowed) : null

  if (windowed && scroller) {
    event.preventDefault()
    pendingEdge = { scrollTop: superseded?.scrollTop ?? scroller.scrollTop, scroller }
    scroller.scrollTop = edge === 'end' ? scroller.scrollHeight : 0
    // The window follows the scroll over the next frames: wait (a few frames at most) until it
    // reaches that edge, then focus the edge row. Focus moving anywhere first (a click, Tab) or
    // another arrow, Home or End press cancels it.
    const doc = container.ownerDocument
    let focusMoved = false

    const onFocus = () => {
      focusMoved = true
    }

    const focusEdge = (frames: number) =>
      requestAnimationFrame(() => {
        const moved = focusMoved || press !== keyPresses

        if (!moved && windowed.hasAttribute(`data-clipped-${edge}`) && frames > 0) {
          focusEdge(frames - 1)

          return
        }

        doc.removeEventListener('focusin', onFocus)

        if (press === keyPresses) {
          pendingEdge = null
        }

        if (!moved) {
          // Normally the edge row; if the window has not reached the edge within the wait, the
          // mounted row nearest it, since the row that had focus may have unmounted with the scroll.
          const settled = rowButtons(container)

          settled[edge === 'end' ? settled.length - 1 : 0]?.focus()
        }
      })

    doc.addEventListener('focusin', onFocus)
    focusEdge(EDGE_WAIT_FRAMES)

    return
  }

  if (next && next !== target) {
    event.preventDefault()
    next.focus()
  } else if (superseded) {
    // A key that stays on the focused row undoes the pending scroll, so that row stays mounted;
    // the key's own scrolling would move it again.
    event.preventDefault()
    superseded.scroller.scrollTop = superseded.scrollTop
  }
}
