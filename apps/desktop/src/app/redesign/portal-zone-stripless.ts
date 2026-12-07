import { type GroupNode, isOutsideChatRow, type LayoutNode } from '@/components/pane-shell/tree/model'
import { isSessionStripPane } from '@/components/pane-shell/tree/store'

import { isSidePanelZone } from './developer-tool-panel'

/** Chat panes AND group/bot chat tabs (HADESK-228) share the conversation header contract:
 *  no tab strip in Simple mode (floating toggle only), unified 48px chat bar in Engineer mode. */
export function isConversationPane(paneId: string): boolean {
  return (
    isSessionStripPane(paneId) ||
    paneId.startsWith('plugin-workspace:hermes-bots:group:') ||
    paneId.startsWith('hermes-bots:')
  )
}

/** True when a layout zone is the redesign's consolidated right-hand side panel. */
export function isPortalSidePanelZone(node: GroupNode, tree: LayoutNode | null): boolean {
  return !node.minimized && isSidePanelZone(node.panes) && !node.panes.some(id => isOutsideChatRow(tree, id))
}

/** True when the redesign fixes this zone's strip itself (or draws none for a full page) and
 *  ignores `node.tabStrip`: toggling tabs on it would be a silent no-op. Shared by the zone
 *  header (`usePortalZoneHeader`) and the window-wide fallback menu (`ShellMenuItems`). */
export function isPortalZoneStripless(
  node: GroupNode,
  opts: {
    active: string
    headerVeto?: boolean
    tree: LayoutNode | null
    workspaceIsPage: boolean
  }
): boolean {
  if (opts.headerVeto || (opts.active === 'workspace' && opts.workspaceIsPage)) {
    return true
  }

  if (opts.active === 'sessions') {
    return true
  }

  if (isPortalSidePanelZone(node, opts.tree)) {
    return true
  }

  const conversation = isConversationPane(opts.active) && (opts.active !== 'workspace' || !opts.workspaceIsPage)

  return conversation && !node.minimized
}
