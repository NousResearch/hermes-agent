import { useStore } from '@nanostores/react'

import { useTouchTitlebar } from '@/app/shell/use-touch-titlebar'
import { matchesQuery } from '@/hooks/use-media-query'
import { hostHas } from '@/lib/host-capabilities'
import { TOUCH_POINTER_QUERY } from '@/lib/touch-interaction'

import { $narrowViewport } from '../store'

/** A narrow touch window swaps a chat zone's tab strip for the compact picker.
 *  The identity chip belongs in that picker's place: no tab face is rendered
 *  there, so the chip must stay visible instead of being merged into a tab. */
export function useCompactChatTabs(): boolean {
  const touchTitlebar = useTouchTitlebar()
  const narrow = useStore($narrowViewport)

  return touchTitlebar && narrow
}

/** The same answer outside React (menu construction, event-time reads). */
export function compactChatTabsNow(): boolean {
  return hostHas('touchSizedControls') && matchesQuery(TOUCH_POINTER_QUERY) && $narrowViewport.get()
}
