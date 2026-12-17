import { atom } from 'nanostores'

import { SIDEBAR_COLLAPSE_MEDIA_QUERY } from '@/app/layout-constants'
import { $widthClass, BELOW_WIDE_QUERY, type WidthClass } from '@/app/redesign/breakpoints'
import { matchesQuery } from '@/hooks/use-media-query'
import { $portalShell, $shellChoice, rendersPortalShell } from '@/store/shell-variant'

/**
 * Narrow viewport: panes whose contribution declares `collapsible: true` leave the grid and become
 * edge overlays (see NarrowOverlays in renderer.tsx). Classic collapses them below its sidebar dock
 * point; the redesign keeps them docked only on a wide window (app/redesign/breakpoints.ts), so a
 * medium window gets a full-width stage with the sidebar as a sheet. This is the pane tree's layout
 * posture, not the plugin contract: `host.state.viewport.narrow` (sdk/viewport.ts) stays the dock
 * point in both shells.
 */
export function narrowViewportFor(portal: boolean, width: WidthClass): boolean {
  return portal ? width !== 'wide' : width === 'compact'
}

/** Read at call time (event handlers, toggles), so it agrees with the media queries right now. */
export function isNarrowViewport(): boolean {
  return $portalShell.get() ? matchesQuery(BELOW_WIDE_QUERY) : matchesQuery(SIDEBAR_COLLAPSE_MEDIA_QUERY)
}

// Read from the stored choice (`$portalShell` derives from it), so loading this module needs only
// plain atoms.
const narrowNow = () => narrowViewportFor(rendersPortalShell($shellChoice.get()), $widthClass.get())

export const $narrowViewport = atom(narrowNow())

const syncNarrowViewport = () => $narrowViewport.set(narrowNow())
$shellChoice.listen(syncNarrowViewport)
$widthClass.listen(syncNarrowViewport)
