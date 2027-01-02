import { computed } from 'nanostores'

import { $workspaceIsPage } from '@/app/routes'
import {
  collectGroups,
  edgeGroupIds,
  type GroupNode,
  isOutsideChatRow,
  type LayoutNode
} from '@/components/pane-shell/tree/model'
import { resolveDisplayedGroupPanes, tabStripVisibleForZone } from '@/components/pane-shell/tree/renderer/strip-visibility'
import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  isCollapsePane,
  isSessionStripPane
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { $workspaceMode, $workspaceOwnerKey, workspaceScopeKey } from '@/components/pane-shell/workspace-scope'
import { $registryVersion, contributionById, registry } from '@/contrib/registry'
import { ROUTE_TILE_PREFIX } from '@/store/route-tiles'
import { $portalShell } from '@/store/shell-variant'
import { $tabStripDefault } from '@/store/tabstrip-prefs'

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
  /** Draws the compact navigation button. The one role a tool tab in front of the main chat's row keeps:
   *  that row stands at its edge either way. */
  leadingId: null | string
  trailingId: null | string
}

const NO_CONVERSATION_ZONES: PortalConversationZones = Object.freeze({
  count: 0,
  leadingId: null,
  trailingId: null
})

/** Every zone on screen that is no side panel, as TreeGroup resolves it: the pane in front and the tabs. */
function visibleMainZones(tree: LayoutNode) {
  const panes = registry.getArea('panes')
  const paneFor = (id: string) => contributionById(panes, id)
  const hiddenPanes = $hiddenTreePanes.get()
  const narrow = $narrowViewport.get()
  const routeCollapsed = $routeCollapsedPanes.get()
  const memoryKey = workspaceScopeKey($workspaceMode.get(), $workspaceOwnerKey.get())

  return collectGroups(tree)
    .filter(node => !node.minimized && !isPortalSidePanelZone(node, tree))
    .map(node => ({
      node,
      paneFor,
      // Same resolver TreeGroup renders from, so the count cannot disagree with a zone's chrome.
      ...resolveDisplayedGroupPanes(node, { hiddenPanes, memoryKey, narrow, paneFor, routeCollapsed })
    }))
    .filter(
      ({ activeId }) => activeId && activeId !== 'sessions' && !paneChrome(paneFor(activeId)).headerVeto
    )
}

type MainZone = ReturnType<typeof visibleMainZones>[number]

const isConversationZone = ({ activeId }: MainZone) =>
  !(activeId === 'workspace' && $workspaceIsPage.get()) && isConversationPane(activeId)

/** The main chat's row with a tool or plugin tab in front: it keeps the chat bar (`usePortalZoneHeader`). */
const isToolInChatRow = ({ activeId, node, paneFor, shown }: MainZone) =>
  !isConversationPane(activeId) &&
  shown.includes('workspace') &&
  tabStripVisibleForZone({ active: activeId, isCollapsePane, mode: node.tabStrip, paneFor, shown })

/** Visible conversation zones in the tree, classified exactly like `classifyConversation`:
 *  minimized zones, side panels, pages and header-veto panes are not conversations. */
export function visibleConversationGroups(tree: LayoutNode | null): GroupNode[] {
  return tree
    ? visibleMainZones(tree)
        .filter(isConversationZone)
        .map(zone => zone.node)
    : []
}

function conversationZoneSummary(tree: LayoutNode): PortalConversationZones {
  const zones = visibleMainZones(tree)
  const chats = zones.filter(isConversationZone).map(zone => zone.node)
  const rows = zones.filter(zone => isConversationZone(zone) || isToolInChatRow(zone)).map(zone => zone.node)

  return {
    count: chats.length,
    leadingId: edgeGroupIds(tree, group => rows.includes(group))?.leadingId ?? null,
    trailingId: edgeGroupIds(tree, group => chats.includes(group))?.trailingId ?? null
  }
}

/** The roles as they are with a chat in front of `node`, the main chat's row with a tool tab in front. */
export function conversationZonesWithChatIn(tree: LayoutNode, node: GroupNode): PortalConversationZones {
  const groups = [...visibleConversationGroups(tree), node]
  const edges = edgeGroupIds(tree, group => groups.includes(group))

  return { count: groups.length, leadingId: edges?.leadingId ?? null, trailingId: edges?.trailingId ?? null }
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
    $registryVersion,
    $tabStripDefault
  ],
  (tree, _hidden, _narrow, _routeCollapsed, _workspaceIsPage, _mode, _owner, portal) => {
    if (!portal || !tree) {
      if (cachedConversationZones !== NO_CONVERSATION_ZONES) {
        cachedConversationZones = NO_CONVERSATION_ZONES
      }

      return cachedConversationZones
    }

    const next = conversationZoneSummary(tree)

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
