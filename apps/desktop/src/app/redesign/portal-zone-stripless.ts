import { computed } from 'nanostores'

import { $workspaceIsPage } from '@/app/routes'
import {
  collectGroups,
  edgeGroupIds,
  type GroupNode,
  isOutsideChatRow,
  type LayoutNode
} from '@/components/pane-shell/tree/model'
import { resolveDisplayedGroupPanes } from '@/components/pane-shell/tree/renderer/strip-visibility'
import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  isSessionStripPane
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { $workspaceMode, $workspaceOwnerKey, workspaceScopeKey } from '@/components/pane-shell/workspace-scope'
import { $registryVersion, contributionById, registry } from '@/contrib/registry'
import { ROUTE_TILE_PREFIX } from '@/store/route-tiles'
import { $portalShell } from '@/store/shell-variant'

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
    paneId.startsWith(`${ROUTE_TILE_PREFIX}:`) || (paneId.startsWith('plugin-workspace:') && !isConversationPane(paneId))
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

/**
 * How many conversation zones share the screen right now, and which two own the window's
 * top-left / top-right corners (see `edgeGroupIds`). A headless zone header only needs this
 * summary: the count decides whether a split shows tab chrome at all, and the two ids decide
 * where the window-level controls live so they are never duplicated across panels.
 */
export interface PortalConversationZones {
  count: number
  leadingId: null | string
  trailingId: null | string
}

const NO_CONVERSATION_ZONES: PortalConversationZones = Object.freeze({
  count: 0,
  leadingId: null,
  trailingId: null
})

/** Visible conversation zones in the tree, classified exactly like `classifyConversation`:
 *  minimized zones, side panels, pages and header-veto panes are not conversations. */
export function visibleConversationGroups(tree: LayoutNode | null): GroupNode[] {
  if (!tree) {
    return []
  }

  const panes = registry.getArea('panes')
  const paneFor = (id: string) => contributionById(panes, id)
  const hiddenPanes = $hiddenTreePanes.get()
  const narrow = $narrowViewport.get()
  const routeCollapsed = $routeCollapsedPanes.get()
  const workspaceIsPage = $workspaceIsPage.get()
  const memoryKey = workspaceScopeKey($workspaceMode.get(), $workspaceOwnerKey.get())

  return collectGroups(tree).filter(node => {
    if (node.minimized || isPortalSidePanelZone(node, tree)) {
      return false
    }

    // Same resolver TreeGroup renders from, so the count cannot disagree with a zone's chrome.
    const { activeId } = resolveDisplayedGroupPanes(node, { hiddenPanes, memoryKey, narrow, paneFor, routeCollapsed })

    if (!activeId || activeId === 'sessions' || paneChrome(paneFor(activeId)).headerVeto) {
      return false
    }

    return !(activeId === 'workspace' && workspaceIsPage) && isConversationPane(activeId)
  })
}

function conversationZoneSummary(tree: LayoutNode, groups: GroupNode[]): PortalConversationZones {
  const edges = edgeGroupIds(tree, group => groups.includes(group))

  return { count: groups.length, leadingId: edges?.leadingId ?? null, trailingId: edges?.trailingId ?? null }
}

/** The conversation zones as they are with a chat in front of `node`, whatever is in front now. */
export function conversationZonesWithChatIn(tree: LayoutNode, node: GroupNode): PortalConversationZones {
  return conversationZoneSummary(tree, [...visibleConversationGroups(tree).filter(group => group.id !== node.id), node])
}

/**
 * Zero-churn derived store for `usePortalZoneHeader`.
 *
 * A SASH DRAG rewrites every `SplitNode.weights` (and the pacing atoms) but leaves the group
 * structure, its panes and the minim/side flags alone, so the summary must come back as the
 * SAME object then — returning a fresh one would notify every mounted zone and re-render every
 * pane on each resize frame. Comparisons are the three primitive fields; the frozen object is
 * swapped only when the set of visible conversation zones actually changes.
 *
 * The narrow overlay set is deliberately absent (chat panes are not collapsible), as is side
 * collapse: conversation panes are main-placement, so `paneRootSide` never hides their zones.
 */
let cachedConversationZones: PortalConversationZones = NO_CONVERSATION_ZONES

export const $portalConversationZones = computed(
  [
    $layoutTree,
    $hiddenTreePanes,
    $narrowViewport,
    $routeCollapsedPanes,
    $workspaceIsPage,
    $workspaceMode,
    $workspaceOwnerKey,
    $portalShell,
    $registryVersion
  ],
  (tree, _hidden, _narrow, _routeCollapsed, _workspaceIsPage, _mode, _owner, portal) => {
    if (!portal || !tree) {
      if (cachedConversationZones !== NO_CONVERSATION_ZONES) {
        cachedConversationZones = NO_CONVERSATION_ZONES
      }

      return cachedConversationZones
    }

    const next = conversationZoneSummary(tree, visibleConversationGroups(tree))

    if (
      next.count !== cachedConversationZones.count ||
      next.leadingId !== cachedConversationZones.leadingId ||
      next.trailingId !== cachedConversationZones.trailingId
    ) {
      cachedConversationZones = Object.freeze(next)
    }

    return cachedConversationZones
  }
)
