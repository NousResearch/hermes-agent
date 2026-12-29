import { TOUCH_TITLEBAR_HEIGHT } from '@/app/shell/titlebar'
import { useTitlebarHeight } from '@/app/shell/use-touch-titlebar'
import { usePortalShell } from '@/store/shell-variant'

import { isSessionStripPane } from '../store'

import { useCompactChatTabs } from './compact-chat-tabs'

/** The desktop tab strip's row (`h-7`). */
const TAB_STRIP_HEIGHT = 28

interface ZoneHeaderLayoutInput {
  /** The titlebar measured too little room beside its controls for the tabs. */
  measuredBelowControls: boolean
  narrow: boolean
  shown: readonly string[]
  /** No workspace or main pane in the zone. */
  sidebarGroup: boolean
  topEdge: boolean
}

export interface ZoneHeaderLayout {
  /** A narrow touch zone holding session tabs swaps the scrolling strip for
   *  the compact picker. */
  compactTabs: boolean
  tabStripHeight: number
  /** A top-edge zone's tabs take their own row under the window controls. */
  tabsBelowControls: boolean
  /** A top-edge zone's tabs share the titlebar band with the controls. */
  tabsInTitlebar: boolean
  titlebarHeight: number
}

/** Where a zone's tabs sit relative to the window titlebar, and how tall the
 *  titlebar band and the tab row are. */
export function useZoneHeaderLayout({
  measuredBelowControls,
  narrow,
  shown,
  sidebarGroup,
  topEdge
}: ZoneHeaderLayoutInput): ZoneHeaderLayout {
  const compactChat = useCompactChatTabs()
  const titlebarHeight = useTitlebarHeight()
  const compactTabs = compactChat && narrow && shown.some(isSessionStripPane)
  // The compact picker needs a full touch row: the titlebar's fit threshold
  // also has to accommodate the drag handle and the separate new-tab target.
  // Classic's 34px band belongs to the side columns' own chrome, so their tabs drop under it. The
  // redesign has no titlebar band to share: every top zone's tabs sit in its own bar at the top of
  // the column (the chat bar in Engineer mode, the side panel's tab row), so they never drop below a
  // row of window controls that does not exist.
  const portal = usePortalShell()
  const tabsBelowControls = topEdge && !portal && (compactTabs || sidebarGroup || measuredBelowControls)

  return {
    compactTabs,
    // The compact tab row is a touch target the same height as the touch band.
    tabStripHeight: compactTabs ? TOUCH_TITLEBAR_HEIGHT : TAB_STRIP_HEIGHT,
    tabsBelowControls,
    tabsInTitlebar: topEdge && !tabsBelowControls,
    titlebarHeight
  }
}
