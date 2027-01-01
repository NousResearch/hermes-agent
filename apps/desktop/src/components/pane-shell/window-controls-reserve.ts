/**
 * WINDOW CONTROLS vs. ZONES (redesign, Windows/Linux/WSLg). The self-drawn - □ × sits in the window's
 * top-right corner, over whichever zones reach it. The zone at the window's edge clears it by its
 * position (`[data-window-end]` in portal-shell.css), which is not enough once that zone is narrower
 * than the buttons: a minimized rail is 28px, and the zone beside it runs under them too. So the real
 * overlap is measured, for every top zone at once, and published on the zone as
 * `data-window-controls-reach` with its length in `--zone-controls-reach`:
 *
 *   part  : the buttons cover the end of the zone; its header stops this far from its right side
 *   whole : no header fits beside them; the zone's content starts this far down
 */

import { browserUiScale, onBrowserZoomSettled } from '@/lib/browser-zoom'
import { $portalShell } from '@/store/shell-variant'

import { intersect, type Rect, sashDragging, subscribePaneLayoutFrame } from './geometry'

const REACH_ATTR = 'data-window-controls-reach'
const REACH_VAR = '--zone-controls-reach'
/** Air between a header's last control and the buttons. */
const GAP_PX = 8
/** A header needs this much of its row clear of the buttons, or it moves below them. */
const MIN_HEADER_PX = 80

interface Reserve {
  kind: 'part' | 'whole'
  px: number
}

/** What a zone owes the window controls. Boxes and answer in viewport px. */
export function zoneControlsReserve(zone: Rect, controls: Rect): null | Reserve {
  if (!intersect(zone, controls)) {
    return null
  }

  return controls.x - zone.x < MIN_HEADER_PX
    ? { kind: 'whole', px: controls.y + controls.height - zone.y }
    : { kind: 'part', px: zone.x + zone.width - controls.x + GAP_PX }
}

function publish(zone: HTMLElement, reserve: null | Reserve) {
  const px = reserve ? `${Math.ceil(reserve.px)}px` : ''

  if (zone.style.getPropertyValue(REACH_VAR) !== px) {
    zone.style.setProperty(REACH_VAR, px)
  }

  if (!reserve) {
    zone.removeAttribute(REACH_ATTR)
  } else if (zone.getAttribute(REACH_ATTR) !== reserve.kind) {
    zone.setAttribute(REACH_ATTR, reserve.kind)
  }
}

/** Keep the top zones clear of the window controls. Mounted once at the tree root. */
export function watchWindowControlsReserve(): () => void {
  const sync = () => {
    const controls = $portalShell.get() ? document.querySelector<HTMLElement>('[data-window-controls]') : null
    const zones = [
      ...document.querySelectorAll<HTMLElement>('[data-tree-group][data-window-top]:not([data-pane-host])')
    ]
    const box = controls?.getBoundingClientRect()

    // Reads first, then writes: a write between two reads lays the page out again.
    const reserves = zones.map(zone => {
      const rect = zone.getBoundingClientRect()
      const reserve = box?.width && rect.width ? zoneControlsReserve(rect, box) : null

      return reserve && { ...reserve, px: reserve.px / browserUiScale(zone, rect) }
    })

    // A zone that is no longer at the top (a panel opened above it) keeps its element, and owes nothing.
    document
      .querySelectorAll<HTMLElement>(`[data-tree-group][${REACH_ATTR}]:not([data-window-top])`)
      .forEach(zone => publish(zone, null))
    zones.forEach((zone, i) => publish(zone, reserves[i]))
    observe([...zones, ...(controls ? [controls] : [])])
  }

  const frame = subscribePaneLayoutFrame(sync)
  // One top zone cannot move without another changing size, so watching them all sees every move.
  const observer = new ResizeObserver(() => frame.schedule())
  let observed: readonly HTMLElement[] = []

  function observe(next: readonly HTMLElement[]) {
    if (next.length !== observed.length || next.some((el, i) => el !== observed[i])) {
      observer.disconnect()
      next.forEach(el => observer.observe(el))
      observed = next
    }
  }

  // The buttons mount and leave on their own (fullscreen, a shell switch), on <body>.
  const mounts = new MutationObserver(() => frame.schedule())
  mounts.observe(document.body, { childList: true })
  const stopShell = $portalShell.listen(frame.schedule)
  const stopZoom = onBrowserZoomSettled(frame.schedule)
  window.addEventListener('resize', frame.schedule)

  if (!sashDragging()) {
    sync()
  }

  return () => {
    frame.dispose()
    observer.disconnect()
    mounts.disconnect()
    stopShell()
    stopZoom()
    window.removeEventListener('resize', frame.schedule)
  }
}
