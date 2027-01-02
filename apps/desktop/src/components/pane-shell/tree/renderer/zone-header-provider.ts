import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'

import type { MenuKit } from '@/components/ui/actions-menu'
import { $tabStripDefault } from '@/store/tabstrip-prefs'

import type { GroupNode } from '../model'

import { tabStripVisibleForZone } from './strip-visibility'

export type ZoneStripInput = Omit<Parameters<typeof tabStripVisibleForZone>[0], 'mode'>

/** What a zone draws above its panes: whether its tab strip shows, shell chrome beside it, and
 *  whether that chrome is a full bar at the top of the column (the Engineer-mode chat bar) rather
 *  than a floating control over the stage. */
export interface ZoneHeaderChrome {
  /** True when the zone's header is the redesign's chat bar: the strip and this chrome share one
   *  48px row at the top of the column. */
  conversationBar: boolean
  /** What a right-click on the header's EMPTY areas opens (the redesign's side panel serves its
   *  ⋮ rows here). Supplied as an items function so the strip's zone menu and the header's own
   *  trigger render the exact same rows. */
  gapMenu?: (kit: MenuKit) => ReactNode
  conversationHeader: ReactNode
  /** Leading chrome at the inline start of `[data-panel-header]` (e.g. compact nav menu button). */
  headerLeading?: ReactNode
  /** Omit the inline "+" new-tab button from this zone's strip (Portal chat bar per Figma 00). */
  hideNewTab?: boolean
  /** Keep this pane pinned leftmost and non-draggable in the strip (Overview per Figma M). */
  pinFirstPaneId?: string
  /** Trailing controls rendered at the far end of the tab strip (e.g. side panel `+` tool picker). */
  stripTrailing?: ReactNode
  /** The shell decides this zone's strip itself and ignores its strip mode, so the zone menu drops
   *  the strip toggle (it would be a no-op) and the dead tab rows. */
  stripless?: boolean
  stripVisible: boolean
  /** A page covers the selected pane. Its strip has no selection until a tab is entered. */
  onPageTabEnter?: (paneId: string) => void
}

export type ZoneHeaderHook = (node: GroupNode, zone: ZoneStripInput) => ZoneHeaderChrome

const useSharedStrip: ZoneHeaderHook = (node, zone) => {
  useStore($tabStripDefault)

  return {
    conversationBar: false,
    conversationHeader: null,
    stripVisible: tabStripVisibleForZone({ ...zone, mode: node.tabStrip })
  }
}
let useProvidedZoneHeader: ZoneHeaderHook = useSharedStrip

/** The app shell supplies its zone header (the redesign's conversation header) without this
 *  generic renderer importing the app. It is a hook: install it once at boot, before the first
 *  zone renders, and never swap it while zones are mounted. */
export function provideZoneHeader(hook: ZoneHeaderHook): void {
  useProvidedZoneHeader = hook
}

export function useZoneHeader(node: GroupNode, zone: ZoneStripInput): ZoneHeaderChrome {
  return useProvidedZoneHeader(node, zone)
}
