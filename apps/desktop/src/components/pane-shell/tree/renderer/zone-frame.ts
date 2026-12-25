import type { CSSProperties, RefObject } from 'react'

import type { Contribution } from '@/contrib/types'
import { useRootAttribute } from '@/lib/root-attribute'

import { type Rect, useWindowControlsOverlap, useWindowControlsRect } from '../../geometry'

import { paneChrome } from './track-model'

/** Which window edges a zone touches. The split passes left/right in DOM order (inline start/end). */
export interface ZoneEdges {
  left: boolean
  right: boolean
  top: boolean
}

interface ZoneFrameAttrsInput {
  active: Contribution | undefined
  activeId: string
  controlsOverlapEnd?: boolean
  edges: ZoneEdges
  headerVisible: boolean
  isEmpty: boolean
  /** Only the redesign's chrome reads the frame beyond the top edge and the header. */
  portal: boolean
}

/** The zone root's data attributes: what shell chrome and panes read about this zone. */
export function zoneFrameAttrs({
  active,
  activeId,
  controlsOverlapEnd,
  edges,
  headerVisible,
  isEmpty,
  portal
}: ZoneFrameAttrsInput) {
  const shared = {
    'data-window-top': edges.top || undefined,
    // Advertises the visible tab strip so panes can drop their own
    // self-naming labels (see [data-pane-self-label] in styles.css).
    'data-zone-header': headerVisible || undefined
  }

  if (!portal) {
    return shared
  }

  return {
    ...shared,
    // Set on every top zone whose box intersects trailing window controls, so
    // narrow right-edge minimized strips never starve a wider neighbor's guard.
    'data-window-controls-overlap': controlsOverlapEnd ? 'end' : undefined,
    // Window edges, so shell chrome can round only the outer corners of the panel row.
    'data-window-end': edges.right || undefined,
    'data-window-start': edges.left || undefined,
    // The active pane shows a full page (not a tab-able surface): shell chrome
    // frames it as a page rather than a chat panel.
    'data-zone-page': paneChrome(active).headerVeto || undefined,
    'data-zone-pane': isEmpty ? undefined : activeId
  }
}

/** `zoneFrameAttrs` for a mounted zone. It also names on the root that the redesign's chat sidebar is
 *  docked at the window's start: the artwork's veil follows it from the root (portal-artwork.css),
 *  where a :has() would restyle the whole document on every DOM change. */
export function useZoneFrameAttrs(input: ZoneFrameAttrsInput) {
  const { activeId, edges, isEmpty, portal } = input

  useRootAttribute('data-sessions-docked', portal && !isEmpty && activeId === 'sessions' && edges.left)

  return zoneFrameAttrs(input)
}

interface ZoneWindowControlsInput {
  portal: boolean
  topEdge: boolean
  verticalCollapse: boolean
}

/** Window-controls overlap measurement for a zone root. On Portal top edges,
 *  non-minimized zones reserve inline-end clearance for trailing controls while
 *  minimized vertical rails shift down below controls on either side. */
export function useZoneWindowControls(
  ref: RefObject<HTMLElement | null>,
  { portal, topEdge, verticalCollapse }: ZoneWindowControlsInput
): { controlsOverlapEnd: boolean; wcOverlap: null | Rect } {
  const controlsRect = useWindowControlsRect()
  const wcOverlap = useWindowControlsOverlap(ref, portal || !topEdge, portal)
  const controlsAtEnd = Boolean(controlsRect && controlsRect.x > 0)

  return {
    controlsOverlapEnd: portal && topEdge && !verticalCollapse && Boolean(wcOverlap) && controlsAtEnd,
    wcOverlap
  }
}

interface ZoneFrameStyleInput {
  controlsOverlapEnd?: boolean
  portal: boolean
  titlebarHeight: number
  topEdge: boolean
  verticalCollapse: boolean
  wcOverlap: null | Rect
}

/** Clear the native window controls a zone sits under. The redesign has no band across the window:
 *  its panels start at the workspace frame's top edge, so a top zone exposes a zero band and
 *  reserves inline-end clearance in its header rather than pushing the whole frame down. A
 *  minimized vertical rail shifts down below any controls it intersects. */
export function zoneFrameStyle({
  controlsOverlapEnd = false,
  portal,
  titlebarHeight,
  topEdge,
  verticalCollapse,
  wcOverlap
}: ZoneFrameStyleInput): CSSProperties | undefined {
  if (wcOverlap && !(portal && topEdge && !verticalCollapse)) {
    return { paddingTop: Math.max(verticalCollapse && topEdge ? titlebarHeight : 0, wcOverlap.y + wcOverlap.height) }
  }

  if (!topEdge) {
    return undefined
  }

  if (verticalCollapse) {
    return { paddingTop: titlebarHeight }
  }

  if (!portal) {
    return undefined
  }

  if (wcOverlap && controlsOverlapEnd) {
    return {
      '--zone-band-height': '0px',
      '--zone-window-controls-end': `${Math.ceil(wcOverlap.width)}px`
    } as CSSProperties
  }

  return { '--zone-band-height': '0px' } as CSSProperties
}
