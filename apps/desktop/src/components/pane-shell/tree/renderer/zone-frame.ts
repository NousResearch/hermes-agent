import type { CSSProperties } from 'react'

import type { Contribution } from '@/contrib/types'
import { useRootAttribute } from '@/lib/root-attribute'

import type { Rect } from '../../geometry'

import { useZoneExpansion } from './expanded-zone'
import { paneChrome } from './track-model'

/** Which window edges a zone touches. The split passes left/right in DOM order (inline start/end). */
export interface ZoneEdges {
  bottom?: boolean
  left: boolean
  right: boolean
  top: boolean
}

interface ZoneFrameAttrsInput {
  active: Contribution | undefined
  activeId: string
  edges: ZoneEdges
  headerVisible: boolean
  isEmpty: boolean
  minimized?: boolean
  /** Only the redesign's chrome reads the frame beyond the top edge and the header. */
  portal: boolean
  shown: readonly string[]
}

/** The zone root's data attributes: what shell chrome and panes read about this zone. */
export function zoneFrameAttrs({
  active,
  activeId,
  edges,
  headerVisible,
  isEmpty,
  portal,
  shown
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
    // Window edges, so shell chrome can round only the outer corners of the panel row.
    'data-window-bottom': edges.bottom || undefined,
    'data-window-end': edges.right || undefined,
    'data-window-start': edges.left || undefined,
    // Holds the main chat, whichever tab is in front: its tabs share one width (portal-shell.css).
    'data-workspace-tabs': shown.includes('workspace') || undefined,
    // frames it as a page rather than a chat panel.
    'data-zone-page': paneChrome(active).headerVeto || undefined,
    'data-zone-pane': isEmpty ? undefined : activeId
  }
}

/** `zoneFrameAttrs` for a mounted zone. It also names on the root that the redesign's chat sidebar is
 *  docked at the window's start: the artwork's veil follows it from the root (portal-artwork.css),
 *  where a :has() would restyle the whole document on every DOM change. */
export function useZoneFrameAttrs(input: ZoneFrameAttrsInput) {
  const { activeId, edges, headerVisible, isEmpty, minimized = false, portal } = input
  const dockedSessions = portal && !isEmpty && !minimized && activeId === 'sessions' && edges.left

  useRootAttribute('data-sessions-docked', dockedSessions)
  useRootAttribute('data-sessions-corner-top', dockedSessions && edges.top && !headerVisible)
  useRootAttribute('data-sessions-corner-bottom', dockedSessions && Boolean(edges.bottom))

  const { covered, expanded } = useZoneExpansion(activeId, minimized)

  return { ...zoneFrameAttrs(input), 'data-pane-expanded': expanded || undefined, inert: covered || undefined }
}

interface ZoneFrameStyleInput {
  portal: boolean
  titlebarHeight: number
  topEdge: boolean
  verticalCollapse: boolean
  wcOverlap: null | Rect
}

/** Clear the native window controls a zone sits under. The redesign has no band across the window:
 *  its panels start at the workspace frame's top edge, so a top zone exposes a zero band. */
export function zoneFrameStyle({
  portal,
  titlebarHeight,
  topEdge,
  verticalCollapse,
  wcOverlap
}: ZoneFrameStyleInput): CSSProperties | undefined {
  if (wcOverlap) {
    return { paddingTop: wcOverlap.y + wcOverlap.height }
  }

  if (!topEdge) {
    return undefined
  }

  if (verticalCollapse) {
    // A rail under the self-drawn window buttons starts below them (window-controls-reserve.ts).
    return { paddingTop: portal ? `var(--zone-controls-reach, ${titlebarHeight}px)` : titlebarHeight }
  }

  return portal ? ({ '--zone-band-height': '0px' } as CSSProperties) : undefined
}

/** `zoneFrameStyle` for a mounted zone, which may be the one filling the work area. */
export function useZoneFrameStyle({
  activeId,
  minimized,
  ...input
}: ZoneFrameStyleInput & Pick<ZoneFrameAttrsInput, 'activeId' | 'minimized'>) {
  return { ...zoneFrameStyle(input), ...useZoneExpansion(activeId, minimized).style }
}
