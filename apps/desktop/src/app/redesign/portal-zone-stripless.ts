import { type GroupNode, isOutsideChatRow, type LayoutNode } from '@/components/pane-shell/tree/model'
import { isSessionStripPane } from '@/components/pane-shell/tree/store'
import { ROUTE_TILE_PREFIX } from '@/store/route-tiles'

import { isSidePanelZone } from './developer-tool-panel'

export type PortalZoneKind = 'conversation' | 'page' | 'sessions' | 'side-panel' | 'standard'

export interface PortalZoneClassificationInput {
  active: string
  headerVeto?: boolean
  tree: LayoutNode | null
  workspaceIsPage: boolean
}

/** Chat panes AND group/bot chat tabs (HADESK-228) share the conversation header contract:
 *  no tab strip in Simple mode (floating toggle only), unified 48px chat bar in Engineer mode. */
export function isConversationPane(paneId: string): boolean {
  return (
    isSessionStripPane(paneId) ||
    paneId.startsWith('plugin-workspace:hermes-bots:group:') ||
    paneId.startsWith('hermes-bots:')
  )
}

/** A page opened as a tab (a route tile) or a plugin's workspace tab: content that stands in a
 *  chat's place, so in Simple mode its zone carries the chat column's right-sidebar toggle. */
export function isPageTabPane(paneId: string): boolean {
  return (
    paneId.startsWith(`${ROUTE_TILE_PREFIX}:`) ||
    (paneId.startsWith('plugin-workspace:') && !isConversationPane(paneId))
  )
}

/** True when a layout zone is the redesign's consolidated right-hand side panel. */
export function isPortalSidePanelZone(node: GroupNode, tree: LayoutNode | null): boolean {
  return !node.minimized && isSidePanelZone(node.panes) && !node.panes.some(id => isOutsideChatRow(tree, id))
}

/** Canonical Portal zone classification consumed by both `usePortalZoneHeader`
 *  (to choose each zone's chrome) and `isPortalZoneStripless` / `ShellMenuItems`
 *  (to decide whether toggling the tab strip can act on the zone). */
export function classifyPortalZone(node: GroupNode, opts: PortalZoneClassificationInput): PortalZoneKind {
  if (opts.headerVeto || (opts.active === 'workspace' && opts.workspaceIsPage)) {
    return 'page'
  }

  if (opts.active === 'sessions') {
    return 'sessions'
  }

  if (isPortalSidePanelZone(node, opts.tree)) {
    return 'side-panel'
  }

  if (isConversationPane(opts.active) && !node.minimized) {
    return 'conversation'
  }

  return 'standard'
}

/** True when the redesign fixes this zone's strip itself (or draws none for a full page) and
 *  ignores `node.tabStrip`: toggling tabs on it would be a silent no-op. */
export function isPortalZoneStripless(node: GroupNode, opts: PortalZoneClassificationInput): boolean {
  return classifyPortalZone(node, opts) !== 'standard'
}
