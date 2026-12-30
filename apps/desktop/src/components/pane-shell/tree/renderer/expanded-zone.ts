/** How the renderer draws `$expandedPane` (tree/expanded-pane.ts). */

import { useStore } from '@nanostores/react'
import { type CSSProperties, useEffect } from 'react'

import { ESCAPE_PRIORITY, isTopEscapeLayer, pushEscapeLayer } from '@/lib/escape-layers'

import { $expandedPane, restoreExpandedPane, watchExpandedPane } from '../expanded-pane'

const WORK_AREA = '--pane-work-area'

/** Names the layout's own box, so a zone nested in any split can take its size. */
export const WORK_AREA_ANCHOR = { anchorName: WORK_AREA } as CSSProperties

/** Over every sash, veil and sibling, under sheets, pages and menus. `fixed`, because a zone's own
 *  track is the containing block of anything less. */
const EXPANDED_ZONE = {
  // The zone's own fill is a veil over the frame's art; here the chat would show through it.
  backgroundColor: 'var(--ui-bg-chrome)',
  borderRadius: 'var(--portal-radius-frame, 0)',
  height: 'anchor-size(height)',
  left: 'anchor(left)',
  position: 'fixed',
  positionAnchor: WORK_AREA,
  top: 'anchor(top)',
  width: 'anchor-size(width)',
  zIndex: 40
} as CSSProperties

export interface ZoneExpansion {
  /** This zone fills the work area. */
  expanded: boolean
  /** Another zone does, over this one: no focus, clicks or screen reader here meanwhile. */
  covered: boolean
  style: CSSProperties | undefined
}

/** For the zone showing `paneId`. */
export function useZoneExpansion(paneId: string | undefined, minimized = false): ZoneExpansion {
  const grown = useStore($expandedPane)
  const expanded = grown !== null && grown === paneId && !minimized

  return { covered: grown !== null && !expanded, expanded, style: expanded ? EXPANDED_ZONE : undefined }
}

/** Mounted once at the tree root: ends the expansion when its pane leaves the screen, and on Escape
 *  pressed in the app. A key pressed inside a page never reaches this window. */
export function useExpandedPane(): void {
  const active = useStore($expandedPane) !== null

  useEffect(watchExpandedPane, [])

  useEffect(() => {
    if (!active) {
      return
    }

    const releaseLayer = pushEscapeLayer(ESCAPE_PRIORITY.expandedPane)

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !event.defaultPrevented && isTopEscapeLayer(ESCAPE_PRIORITY.expandedPane)) {
        event.preventDefault()
        restoreExpandedPane()
      }
    }

    window.addEventListener('keydown', onKeyDown)

    return () => {
      window.removeEventListener('keydown', onKeyDown)
      releaseLayer()
    }
  }, [active])
}
