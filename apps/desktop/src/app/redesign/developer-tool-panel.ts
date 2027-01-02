import { atom, computed } from 'nanostores'

import { togglePaneReveal } from '@/components/pane-shell'
import { $shownOverlayPane } from '@/components/pane-shell/narrow-overlay-state'
import type { AdoptPaneHint } from '@/components/pane-shell/tree/adopt-missing'
import {
  allPaneIds,
  group as createGroup,
  split as createSplit,
  findGroupOfPane,
  type GroupNode,
  insertAtGroup,
  isOutsideChatRow,
  type LayoutNode,
  normalize,
  removePane,
  rowHoldingChat,
  type SplitNode
} from '@/components/pane-shell/tree/model'
import { provideSpotOwner, type SpotOwner } from '@/components/pane-shell/tree/own-column'
import { registerPresetSizeSource } from '@/components/pane-shell/tree/presets'
import type { PaneSizing } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $activePresetId,
  $collapsedTreeSides,
  $dismissedPanes,
  $hiddenTreePanes,
  $layoutTree,
  $narrowViewport,
  $panesWithCloser,
  $paneVisible,
  $userPlacedPanes,
  activateTreePane,
  closeTreePane,
  displayedPaneInGroup,
  isCollapsePane,
  isPaneVisible,
  isSessionStripPane,
  markActivePreset,
  moveTreePane,
  noteActiveTreeGroup,
  persistTree,
  reopenTreePane,
  restoreTreePane,
  revealTreePane,
  setTreePaneHidden,
  setTreeSideCollapsed,
  treeSideOfPane
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes, toggledSet } from '@/components/pane-shell/tree/store-route-collapse'
import { $workspaceMode, $workspaceOwnerKey } from '@/components/pane-shell/workspace-scope'
import { contributionById, registry } from '@/contrib/registry'
import { Codecs, persistentAtom } from '@/lib/persisted'
import { asPanelRestore } from '@/store/desktop-metrics-areas'
import { $interfaceMode, modeLayout } from '@/store/interface-mode'
import { $rightRailActiveTabId, fileBrowserSide } from '@/store/layout'
import { $chatOnboardingSolo } from '@/store/onboarding-intro'
import { $activeOverviewContribution } from '@/store/overview-contributions'
import { $overviewOpen, closeOverviewPane, openOverviewPane, OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { $paneStates, onPaneWidthReset, setPaneWidthOverride } from '@/store/panes'
import { $visiblePreviewTabs, browserTabFor } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'
import { $focusedStoredSessionId, $lastApprovalContentPane } from '@/store/session-focus'
import { $portalShell } from '@/store/shell-variant'
import { isRegisteredToolPanelPane, registerToolPanelPreparer, toolOpenState } from '@/store/tool-panel-panes'
const TOOLS = ['files', 'review', 'terminal']
const WIDTH_PROPERTY = '--developer-tool-panel-width'

/** The redesign's tool panel has ONE width, whatever tool it shows: a user's resize (px), or null for
 *  the token default (tokens/space.css `--portal-tool-panel-width`). Global: it is about this
 *  machine's screen, not a profile or a session. */
export const $developerToolPanelWidth = persistentAtom<null | number>(
  'hermes.desktop.developerToolPanelWidth',
  null,
  Codecs.json<null | number>(value => (typeof value === 'number' && value > 0 ? value : null))
)

/** The width every tool pane declares in the redesign. */
export const DEVELOPER_TOOL_PANEL_WIDTH = `var(${WIDTH_PROPERTY}, var(--portal-tool-panel-width))`

// The tools the app ships, each with an app store owning its visibility (bindPaneVisibility /
// bindToolPaneCollapse). Overview is always pinned first in Portal's consolidated side panel;
// Browser tabs and tool-panel plugin panes (such as Bot Screen, HADESK-194) join the same panel.
const BUILT_IN_TOOLS = [OVERVIEW_PANE_ID, ...TOOLS]

const isPage = (paneId: string) => paneId.startsWith(`${PREVIEW_TILE_PREFIX}:`)
const isPluginTab = (paneId: string) => !BUILT_IN_TOOLS.includes(paneId) && !isPage(paneId)

// The chat's overview, items, browser tabs, and tool-panel plugin panes share one side panel.
export const isTool = (paneId: string) =>
  BUILT_IN_TOOLS.includes(paneId) || isPage(paneId) || isRegisteredToolPanelPane(paneId)

/** True when a layout zone is the consolidated right-hand side panel (never workspace or sessions). */
export const isSidePanelZone = (panes: readonly string[]) =>
  !panes.includes('workspace') &&
  !panes.includes('sessions') &&
  panes.some(id => BUILT_IN_TOOLS.includes(id) || isRegisteredToolPanelPane(id))

/** A tool pane's sizing in the redesign: the shared width, never under the tool's own minimum (the
 *  terminal and the browser need more room than the file tree). Classic keeps each pane's own. */
export function developerToolSizing(minWidth: string): PaneSizing {
  return { width: DEVELOPER_TOOL_PANEL_WIDTH, minWidth }
}

/** Mirror the shared width onto the document, and fold a sash resize of whichever tool is showing
 *  (the pane shell writes it to that pane alone) into the one width every tool reads. */
export function installDeveloperToolPanelWidth(root: HTMLElement = document.documentElement): () => void {
  const stopWidth = $developerToolPanelWidth.subscribe(width => {
    if (width === null) {
      root.style.removeProperty(WIDTH_PROPERTY)
    } else {
      root.style.setProperty(WIDTH_PROPERTY, `${width}px`)
    }
  })

  const absorb = () => {
    if (!$portalShell.get()) {
      return
    }

    for (const [paneId, state] of Object.entries($paneStates.get())) {
      if (isTool(paneId) && state.widthOverride !== undefined) {
        $developerToolPanelWidth.set(Math.round(state.widthOverride))
        setPaneWidthOverride(paneId, undefined)
      }
    }
  }

  const stopStates = $paneStates.subscribe(absorb)
  const stopShell = $portalShell.listen(absorb)
  const stopReset = onPaneWidthReset(paneId => {
    if ($portalShell.get() && (paneId === null || isTool(paneId))) {
      $developerToolPanelWidth.set(null)
    }
  })

  // A saved deck keeps the dragged panel width as its first tool's override;
  // applying it writes that override back, which `absorb` folds in again.
  const stopPresetSizes = registerPresetSizeSource(tree => {
    const width = $developerToolPanelWidth.get()
    const tool = allPaneIds(tree).find(isTool)

    return $portalShell.get() && width !== null && tool ? { [tool]: { width } } : {}
  })

  return () => {
    stopWidth()
    stopStates()
    stopShell()
    stopReset()
    stopPresetSizes()
  }
}

const builtInTools = (zone: GroupNode) => zone.panes.filter(id => BUILT_IN_TOOLS.includes(id)).length

// The tools gathered: Overview's zone, or a zone beside the chat that holds more than one tool, a
// built-in among them. Another tool alone in a zone is where a classic layout put it, and is gathered
// on its next reveal. A zone the user tiled with Browser tabs alone is theirs.
const isToolPanel = (zone: GroupNode) =>
  !zone.panes.includes('workspace') &&
  !zone.panes.includes('sessions') &&
  (zone.panes.includes(OVERVIEW_PANE_ID) || (builtInTools(zone) > 0 && zone.panes.filter(isTool).length > 1))

const zones = (node: LayoutNode): GroupNode[] => (node.type === 'group' ? [node] : node.children.flatMap(zones))

const sidePanelSearchRoot = (tree: LayoutNode): LayoutNode => rowHoldingChat(tree) ?? tree

// A panel saved before Overview was one of the tools: a whole column beside the chat with all the others,
// while Overview still stands where the app added it. Overview joins it.
const oldSidebar = (tree: LayoutNode) =>
  $userPlacedPanes.get().has(OVERVIEW_PANE_ID)
    ? undefined
    : rowHoldingChat(tree)?.children.find(
        (child): child is GroupNode =>
          child.type === 'group' &&
          isToolPanel(child) &&
          !child.panes.includes(OVERVIEW_PANE_ID) &&
          TOOLS.every(id => child.panes.includes(id))
      )

/** The redesign's one tool panel: Overview's zone, else the zone holding the most built-in tools, the
 *  first in the tree's order on a tie. A tool can leave the tree (its tab's Close); the tools that
 *  remain are still the panel the next one joins. */
function toolPanel(tree: LayoutNode): GroupNode | null {
  const panels = zones(sidePanelSearchRoot(tree)).filter(isToolPanel)
  const most = Math.max(0, ...panels.map(builtInTools))

  return (
    oldSidebar(tree) ??
    panels.find(zone => zone.panes.includes(OVERVIEW_PANE_ID)) ??
    panels.find(zone => builtInTools(zone) === most) ??
    null
  )
}

/** True where a tool stands on its own: a band outside the chat's row, or a spot the user dragged it
 *  to (below the chat, a column of its own, the chat's strip). The panel never gathers it back.
 *  Dropping it beside Overview again makes it the panel's. */
export function keepsOwnSpot(tree: LayoutNode | null, paneId: string): boolean {
  if (!tree || isOutsideChatRow(tree, paneId)) {
    return Boolean(tree)
  }

  const zone = $userPlacedPanes.get().has(paneId) ? findGroupOfPane(tree, paneId) : null

  return Boolean(
    zone &&
      zone.id !== toolPanel(tree)?.id &&
      !zone.panes.includes('sessions') &&
      findGroupOfPane(tree, OVERVIEW_PANE_ID)
  )
}

// Decided here for the hide list, the column's collapse and the button. The column Overview stands in is
// the sidebar: whatever the user stacked above or below Overview keeps its spot there, but goes and comes
// with the sidebar (a chat stays). Everywhere else a kept tool stays on screen.
function spotOwner(tree: LayoutNode, paneId: string): SpotOwner {
  const column = rowHoldingChat(tree)?.children.find(child => findGroupOfPane(child, OVERVIEW_PANE_ID))

  if (column && !findGroupOfPane(column, 'workspace') && findGroupOfPane(column, paneId)) {
    return paneId === 'sessions' || isSessionStripPane(paneId) ? null : 'sidebar'
  }

  return keepsOwnSpot(tree, paneId) ? 'user' : null
}

provideSpotOwner(paneId => {
  const tree = panelDocked() ? $layoutTree.get() : null

  return tree && spotOwner(tree, paneId)
})

// A tool the APP puts back in the layout (closed, then opened again) is not where the user dragged it:
// its old mark goes, or it would be stranded where adoption landed. A drag marks it after this runs.
$layoutTree.listen((tree, previous) => {
  if (!tree || !previous || modeLayout.restoring || !$portalShell.get()) {
    return
  }

  const placed = $userPlacedPanes.get()
  const back = TOOLS.filter(id => placed.has(id) && !findGroupOfPane(previous, id) && findGroupOfPane(tree, id))

  // Tools the user just brought together in a column of their own are not an old sidebar.
  const settled = !placed.has(OVERVIEW_PANE_ID) && oldSidebar(tree) && !oldSidebar(previous) ? [OVERVIEW_PANE_ID] : []

  if (back.length + settled.length > 0) {
    $userPlacedPanes.set(new Set([...placed, ...settled].filter(id => !back.includes(id))))
  }
})

// Where the tools are one docked panel: the redesign on a wide window. Below wide they are sheets.
const panelDocked = () => $portalShell.get() && !$narrowViewport.get()

/** Where a preview docks in the redesign: the side panel's own tabs (fronted one first), else a
 *  built-in tool standing in the tree, which the next gather turns into that panel. The same below
 *  wide, where the sheet shows it: a zone split off the chat there stood in the wide layout after.
 *  Null in classic, or before a tree exists. */
export function portalPreviewHostPane(): null | string {
  if (!$portalShell.get()) {
    return null
  }

  const tree = $layoutTree.get()

  if (!tree) {
    return null
  }

  const panel = toolPanel(tree)
  const candidates = (
    panel
      ? [panel.active, ...panel.panes]
      : zones(sidePanelSearchRoot(tree))
          .filter(zone => !zone.panes.includes('workspace') && !zone.panes.includes('sessions'))
          .flatMap(zone => zone.panes)
  ).filter((id): id is string => Boolean(id))

  return candidates.find(id => BUILT_IN_TOOLS.includes(id)) ?? candidates.find(isTool) ?? null
}

/** True while `paneId` stands in the redesign's tool panel. The panel is the window's side even when
 *  a Browser tab in it makes the pane tree read its zone as a main surface (paneRootSide), so a
 *  side-bound closer hides the pane there instead of dismissing it. */
export function inDeveloperToolPanel(paneId: string): boolean {
  const tree = $portalShell.get() ? $layoutTree.get() : null
  const zone = tree ? findGroupOfPane(tree, paneId) : null

  return zone !== null && isToolPanel(zone) && !keepsOwnSpot(tree, paneId)
}

/** Replace the split node `row` with `nextRow`, preserving the rest of the tree. */
function replaceRowIn(node: LayoutNode, row: SplitNode, nextRow: SplitNode): LayoutNode {
  if (node.id === row.id) {
    return nextRow
  }

  return node.type === 'split' ? { ...node, children: node.children.map(child => replaceRowIn(child, row, nextRow)) } : node
}

/** Dock a block as ONE new column beside the ROW that holds the chat. The group-targeted
 *  `moveTreePanes` splits inside its target group, so beside a nested `workspace` (Basic /
 *  Focus) it would park the panel inside the chat's own column split. */
function dockPanesInRootPanel(paneIds: readonly string[], activeId: string): void {
  const tree = $layoutTree.get()

  if (!tree || paneIds.length === 0) {
    return
  }

  let without: LayoutNode | null = tree

  for (const id of paneIds) {
    without = without && removePane(without, id)
  }

  if (!without) {
    return
  }

  const row = rowHoldingChat(without)
  const mainIndex = row?.children.findIndex(child => allPaneIds(child).includes('workspace')) ?? -1
  const block = createGroup([...paneIds], { active: activeId })

  // No row holds the chat (the sessions column was dismissed, or the layout is
  // one column / demo group): wrap the rest in a root row so the panel has a
  // side to stand on instead of leaving the layout untouched.
  const next =
    !row || mainIndex < 0
      ? normalize(createSplit('row', [without, block], [3.4, 1]))
      : normalize(
          replaceRowIn(without, row, {
            ...row,
            children: [...row.children.slice(0, mainIndex + 1), block, ...row.children.slice(mainIndex + 1)],
            weights: [...row.weights.slice(0, mainIndex + 1), 1, ...row.weights.slice(mainIndex + 1)]
          })
        )

  $layoutTree.set(next)
  persistTree()
  markActivePreset('custom')
  $userPlacedPanes.set(new Set([...$userPlacedPanes.get(), ...paneIds]))
}

const toolsTrappedInSessions = (tree: LayoutNode): string[] =>
  findGroupOfPane(tree, 'sessions')?.panes.filter(isTool) ?? []

// The panel's column stands right of the chat: the panel alone, or with tools the user stacked above or
// below it.
const isRightRootPanel = (panel: GroupNode | null, tree: LayoutNode): boolean => {
  const row = panel ? rowHoldingChat(tree) : null

  if (!row || !panel) {
    return false
  }

  const mainIndex = row.children.findIndex(child => allPaneIds(child).includes('workspace'))
  const panelIndex = row.children.findIndex(child => zones(child).includes(panel))

  return mainIndex >= 0 && panelIndex > mainIndex
}

function visibleRightTool(tree: LayoutNode): null | string {
  const existingPanel = toolPanel(tree)

  if (isRightRootPanel(existingPanel, tree) && existingPanel?.active && isPaneVisible(existingPanel.active)) {
    return existingPanel.active
  }

  const row = rowHoldingChat(tree)

  if (!row) {
    return null
  }

  const mainIndex = row.children.findIndex(child => allPaneIds(child).includes('workspace'))

  if (mainIndex < 0) {
    return null
  }

  for (const zone of row.children.slice(mainIndex + 1).flatMap(zones)) {
    if (zone.panes.includes('workspace') || zone.panes.includes('sessions')) {
      continue
    }

    const tab = zone.active ?? zone.panes[0]

    if (tab && BUILT_IN_TOOLS.includes(tab) && isPaneVisible(tab)) {
      return tab
    }
  }

  return null
}

export function evacuateToolsFromSessions(): boolean {
  if (!panelDocked() || $chatOnboardingSolo.get() || $activePresetId.get() === 'demo') {
    return false
  }

  const tree = $layoutTree.get()
  const trapped = tree ? toolsTrappedInSessions(tree) : []

  if (!tree || trapped.length === 0) {
    return false
  }

  const active =
    visibleRightTool(tree) ??
    trapped.find(isPaneVisible) ??
    (trapped.includes(OVERVIEW_PANE_ID) ? OVERVIEW_PANE_ID : trapped[0])
  prepareDeveloperToolPanel(active)

  return true
}

/** The plugin tabs that declare `dock.enforce` onto `paneId` and share its zone: they go where it goes,
 *  or gathering it leaves them alone in a column with no tab strip to close them from. */
function dockedOn(tree: LayoutNode, paneId: string): string[] {
  const panes = registry.getArea('panes')

  return (findGroupOfPane(tree, paneId)?.panes ?? []).filter(id => {
    const dock = (contributionById(panes, id)?.data as AdoptPaneHint | undefined)?.dock

    return id !== paneId && dock?.enforce && dock.pos === 'center' && dock.pane === paneId
  })
}

/** The panel's own "+": the tool opens here, wherever it stood when it was closed. */
export function openInDeveloperToolPanel(paneId: string, open: () => void): void {
  if (panelDocked()) {
    $userPlacedPanes.set(new Set([...$userPlacedPanes.get()].filter(id => id !== paneId)))
  }

  open()
  prepareDeveloperToolPanel(paneId)
}

/** A deliberate tool reveal uses one side panel, retaining every pane and shell. */
export function prepareDeveloperToolPanel(paneId: string): void {
  const placed = $userPlacedPanes.get()
  gatherTools(paneId)
  const now = [...$userPlacedPanes.get()]

  // A plugin's tab came along with its tool: only a drag of its own frees it from its dock.
  if (now.some(id => !isTool(id) && !placed.has(id))) {
    $userPlacedPanes.set(new Set(now.filter(id => isTool(id) || placed.has(id))))
  }
}

function gatherTools(paneId: string): void {
  if (!panelDocked()) {
    return
  }

  const tree = $layoutTree.get()

  if (!tree || keepsOwnSpot(tree, paneId)) {
    return
  }

  const main = findGroupOfPane(tree, 'workspace')
  const panel = toolPanel(tree)

  // A plugin's tab the sidebar brought back above or below Overview stands where it should.
  if (!isTool(paneId) && !panel?.panes.includes(paneId) && spotOwner(tree, paneId) === 'sidebar') {
    return
  }

  const panelInRoot = isRightRootPanel(panel, tree)
  const trappedInSessions = toolsTrappedInSessions(tree)

  if (!main) {
    return
  }

  const gatherable = (id: string) => Boolean(findGroupOfPane(tree, id)) && !keepsOwnSpot(tree, id)

  if (panel && panelInRoot) {
    const inPanel = new Set(panel.panes)
    let gathered = false

    for (const id of [...new Set([OVERVIEW_PANE_ID, ...TOOLS, ...trappedInSessions, paneId])]) {
      if (!inPanel.has(id) && gatherable(id)) {
        for (const pane of [id, ...dockedOn(tree, id)]) {
          moveTreePane(pane, { groupId: panel.id, pos: 'center' })
          inPanel.add(pane)
        }

        gathered = true
      }
    }

    // moveTreePane fronts each arrival (it is the gesture path), so a top-up that
    // pulled a neighbour into the panel would leave THAT tab in front — the band's
    // Show asks for Overview. Put the caller's pane back in front.
    if (gathered) {
      const settled = findGroupOfPane($layoutTree.get() ?? tree, paneId)

      if (settled && settled.active !== paneId) {
        activateTreePane(settled.id, paneId)
      }
    }

    return
  }

  const panes = [
    ...new Set([...(panel?.panes ?? []), ...trappedInSessions, OVERVIEW_PANE_ID, ...TOOLS, paneId])
  ]
    .filter(id => panel?.panes.includes(id) || gatherable(id))
    .flatMap(id => (panel?.panes.includes(id) ? [id] : [id, ...dockedOn(tree, id)]))
  // Split the ROW holding the chat, never the group's own column: Basic/Focus
  // nest `workspace` in a column, where a group-relative move would park the
  // panel inside the chat's column split.
  dockPanesInRootPanel(panes, paneId)
}

/** Below wide nothing is gathered, so a tool that left the layout (its tab's Close) is put back here, as
 *  a tab where a preview would dock. Adoption would split a zone for it. */
export function dockMissingTool(paneId: string): void {
  const tree = $portalShell.get() && $narrowViewport.get() ? $layoutTree.get() : null
  const host = portalPreviewHostPane()
  const zone = tree && host ? findGroupOfPane(tree, host) : null

  if (tree && zone && !findGroupOfPane(tree, paneId)) {
    $layoutTree.set(insertAtGroup(tree, zone.id, paneId, 'center'))
    persistTree()
  }
}

// Tabs of other owners (plugins) that went out of view with the panel. They have no tool tile to bring them
// back, so they return with whatever shows the panel next.
const stowed = new Set<string>()

/** Hide the whole panel: its tools close through their stores, any other tab only goes out of view. */
export function hideDeveloperToolPanel(paneId: string): boolean {
  if (!panelDocked()) {
    return false
  }

  const tree = $layoutTree.get()

  if (!tree || keepsOwnSpot(tree, paneId)) {
    return false
  }

  const panel = findGroupOfPane(tree, paneId)

  if (!panel || !isToolPanel(panel)) {
    return false
  }

  // A tool panel's closer folds its whole zone while its tab is in front; front a sibling first so the
  // panel only hides, and a later Show unhides into a zone that is not folded.
  const front = panel.panes.find(id => isTool(id) && !isCollapsePane(id)) ?? panel.panes.find(id => !isTool(id))

  if (front && isTool(panel.active ?? '')) {
    activateTreePane(panel.id, front)
  }

  // Files last: closing, it folds the side when none of the chat's other tabs is left there.
  for (const id of [...panel.panes].sort((a, b) => Number(a === 'files') - Number(b === 'files'))) {
    hideTool(id)
  }

  return true
}

// Bound, a tool hides through its closer, so the store a later "Show" writes is not left claiming it
// is open. A Browser tab's closer closes the tab, so it only hides.
function hideTool(id: string): void {
  if (BUILT_IN_TOOLS.includes(id) && $panesWithCloser.get().has(id)) {
    closeTreePane(id)
  } else if (!$hiddenTreePanes.get().has(id)) {
    if (isPluginTab(id)) {
      stowed.add(id)
    }

    setTreePaneHidden(id, true)
  }
}

// On screen: visible, or the tab a zone paints in place of an active tab that can't show (hidden, as
// Files is in a chat with no folder, or unregistered). The strip stands another tab in (the remembered
// one, else the first shown), and the toggle must read that panel as shown, or its first press only
// re-shows it (HADESK-447). `displayed` caches each zone's painted tab across one walk of the tree.
function painted(id: string, displayed?: Map<GroupNode, string>): boolean {
  if (isPaneVisible(id)) {
    return true
  }

  const tree = $layoutTree.get()
  const zone = tree ? findGroupOfPane(tree, id) : null
  const side = treeSideOfPane(id)

  if (!zone || zone.active === id || zone.minimized || (side && $collapsedTreeSides.get().has(side))) {
    return false
  }

  const front = displayed?.get(zone) ?? displayedPaneInGroup(zone)
  displayed?.set(zone, front)

  return front === id
}

// The side: everything in the sidebar's column, built-in tools inside the chat row, and every tab of the
// side panel. Dedicated bottom-band tools (Terminal deck, Quad), tools the user docked elsewhere and
// user-tiled Browser zones own themselves.
const sideTabs = (tree: LayoutNode): string[] => {
  const panel = toolPanel(tree)

  return allPaneIds(tree).filter(id => {
    const owner = spotOwner(tree, id)

    return owner === 'sidebar' || (!owner && (BUILT_IN_TOOLS.includes(id) || panel?.panes.includes(id)))
  })
}

// What of it is on screen.
const shownTools = (): string[] => {
  const tree = $layoutTree.get()
  const displayed = new Map<GroupNode, string>()

  return tree ? sideTabs(tree).filter(id => painted(id, displayed)) : []
}

/** Whether a tool is on screen beside the chat: what the band's right sidebar button says and flips
 *  in the redesign, read from the pane tree as each tool's tile reads itself. False in classic,
 *  without a walk. */
// Pane registrations change what a zone paints in place of a hidden tab (painted()).
const $paneRegistrations = atom(0)
registry.subscribeArea('panes', () => $paneRegistrations.set($paneRegistrations.get() + 1))

export const $developerToolShown = computed(
  [
    $portalShell,
    $layoutTree,
    $userPlacedPanes,
    $dismissedPanes,
    $hiddenTreePanes,
    $collapsedTreeSides,
    $narrowViewport,
    $routeCollapsedPanes,
    $workspaceMode,
    $workspaceOwnerKey,
    $paneRegistrations
  ],
  portal => portal && shownTools().length > 0
)

/** The Browser the panel is holding right now, if the user has one open there. A Browser tab IS a
 *  tool of this panel (`isTool`), and in Simple mode the panel is its only door — the developer rail
 *  is Advanced chrome — so the toggle must be able to front it rather than always landing on Files,
 *  which Simple shadows closed (store/interface-mode.ts). Null when no Browser tab is open, or when
 *  the user tiled one into a zone of its own (that zone is theirs, not the side). */
function openBrowserPane(): null | string {
  const tab = browserTabFor($visiblePreviewTabs.get(), $rightRailActiveTabId.get())
  const paneId = tab ? `${PREVIEW_TILE_PREFIX}:${tab.id}` : null

  return paneId && (inDeveloperToolPanel(paneId) || $dismissedPanes.get().has(paneId)) ? paneId : null
}

// What the toggle last hid, per chat: every open tool it closed and the tab in front. The next Show in
// that chat brings it back instead of landing on Overview (HADESK-447); visiting other chats meanwhile
// keeps it. A tool shown in that chat any other way (the rail, a keybind, the agent) clears it: what
// was hidden is no longer the last panel the user had there.
type HiddenPanel = { front: string; tools: string[] }

const hiddenByToggle = new Map<null | string, HiddenPanel>()
const MAX_HIDDEN_PANELS = 64

function rememberHidden(chat: null | string, panel: HiddenPanel): void {
  hiddenByToggle.delete(chat)
  hiddenByToggle.set(chat, panel)

  for (const oldest of hiddenByToggle.keys()) {
    if (hiddenByToggle.size <= MAX_HIDDEN_PANELS) {
      break
    }

    hiddenByToggle.delete(oldest)
  }
}

// Is a tab open? Files, Review and Terminal answer from their own stores (registerToolOpenState): they
// can be open while hidden (a chat with no folder) or only collapsed. A closed Browser tab is hidden.
const toolOpen = (id: string): boolean =>
  toolOpenState(id) ?? (!$hiddenTreePanes.get().has(id) && !$dismissedPanes.get().has(id))

/** Whether the toggle hid this pane in the focused chat and nothing has shown the side there since.
 *  Coming back to that chat re-selects its preview tabs, and that passive re-select must leave the
 *  side hidden: Hide means closed for the chat while its tabs stay open. Show, or an explicit open
 *  of the page, brings it back. Redesign only: classic has no such toggle, and its explicit opens
 *  reveal through the same re-select, so a record left from the redesign must not hold them. */
export function hiddenByPanelToggle(paneId: string): boolean {
  const hidden = hiddenByToggle.get($focusedStoredSessionId.get())

  return $portalShell.get() && Boolean(hidden?.tools.includes(paneId))
}

// The tabs of the chat on screen: its open tools, which the caller names (their stores still say the last chat's while
// the chat changes), and the pages it shows, its own and pinned ones.
function tabsOfChat(tools: readonly string[]): string[] {
  const pages = $visiblePreviewTabs.get().map(tab => `${PREVIEW_TILE_PREFIX}:${tab.id}`)

  return [...tools, ...pages.filter(id => !hiddenByPanelToggle(id) && !$hiddenTreePanes.get().has(id))]
}

// A plugin's own column on the panel's side, on screen: folding the side would take it along.
function ownColumnBeside(tree: LayoutNode): boolean {
  const tabs = sideTabs(tree)

  return allPaneIds(tree).some(
    id => !tabs.includes(id) && treeSideOfPane(id) === fileBrowserSide() && isPaneVisible(id)
  )
}

/** Whether the side stays open as Files closes, in a chat with these tools open: for its other tabs there, or a
 *  plugin's own column. */
export function sideOutlivesFiles(tools: readonly string[]): boolean {
  const tree = $layoutTree.get()
  const open = tabsOfChat(tools)

  return Boolean(tree && (sideTabs(tree).some(id => id !== 'files' && open.includes(id)) || ownColumnBeside(tree)))
}

/** Call before Terminal closes for the chat coming on screen. Closing in front, Terminal opens Overview, and that chat
 *  would get it; behind Overview it just closes. The same with a page in front: as it leaves with its chat, Terminal
 *  comes forward. */
export function frontOverviewForTerminal(): void {
  const tree = $layoutTree.get()
  const panel = tree && toolPanel(tree)
  const front = panel?.active ?? ''

  if ((front === 'terminal' || isPage(front)) && toolOpenState('terminal') && panel?.panes.includes('terminal')) {
    activateTreePane(panel.id, OVERVIEW_PANE_ID)
  }
}

/** Fold or unfold the side for the chat coming on screen, which has these tools open. The window has one fold and
 *  every chat its own tabs, so the fold is as the last chat left it. A page of the new chat that is not in the tree
 *  yet docks after this, and opens the side as it comes to the front. */
export function showSideOfChat(tools: readonly string[]): void {
  const tree = $layoutTree.get()
  const panel = tree && toolPanel(tree)

  if (!panel) {
    return
  }

  const open = tabsOfChat(tools)
  const tabs = sideTabs(tree)
  const holds = tabs.some(id => open.includes(id))
  const side = fileBrowserSide()

  if (panelDocked()) {
    // A plugin's tab alone keeps neither the side on screen, nor the panel above or below a pinned page.
    const panelInUse = tools.length > 0 || panel.panes.some(id => open.includes(id))
    const unused = holds ? (panelInUse ? [] : panel.panes) : tabs
    unused.filter(isPluginTab).forEach(hideTool)
  }

  // Fold only a side the panel has to itself: no sessions, chat or plugin's own column there.
  if (holds || (treeSideOfPane(OVERVIEW_PANE_ID) === side && !ownColumnBeside(tree))) {
    const folded = toggledSet($collapsedTreeSides.get(), side, !holds)

    // Not `setTreeSideCollapsed`: opening a side there also brings back every tab the user closed on it.
    if (folded) {
      $collapsedTreeSides.set(folded)
    }
  }
}

// Chats whose side panel had no tool on screen when a Browser page opened it: closing the page puts that
// back. True = another tab (a plugin's) stood there, and stays. Memory-only. The user opening the panel
// makes it theirs, and it stays.
const openedByPage = new Map<null | string, boolean>()

/** Call before a Browser page opens. */
export function noteSideBeforePage(): void {
  if (panelDocked() && !shownTools().some(isTool)) {
    openedByPage.set($focusedStoredSessionId.get(), $developerToolShown.get())
  }
}

export const sideOpenedByPage = (): boolean => $portalShell.get() && openedByPage.has($focusedStoredSessionId.get())

/** The last page left the panel: shut the side it opened, unless another tool was opened there since.
 *  `wasInFront` false = the user was on another tab, which stays. */
export function shutSideOpenedByPage(wasInFront: boolean): void {
  if (!sideOpenedByPage()) {
    return
  }

  const others = openedByPage.get($focusedStoredSessionId.get())
  openedByPage.delete($focusedStoredSessionId.get())
  const tree = $layoutTree.get()
  const panel = tree && findGroupOfPane(tree, OVERVIEW_PANE_ID)
  const hidden = $hiddenTreePanes.get()

  if (!wasInFront || !panel?.panes.every(id => id === OVERVIEW_PANE_ID || !isTool(id) || hidden.has(id))) {
    return
  }

  const staying = others && panel.panes.find(id => !isTool(id) && !hidden.has(id))

  if (!staying) {
    hideDeveloperToolPanel(OVERVIEW_PANE_ID)

    return
  }

  // Another pane (a plugin's) was there before the page: only Overview, which came with the page,
  // goes. Hiding the whole panel folds the side.
  if (isTool(panel.active ?? '')) {
    activateTreePane(panel.id, staying)
  }

  hideTool(OVERVIEW_PANE_ID)
}

/** A chat's stored id changed (a new chat's first send, or a compression rotation): what the toggle
 *  hid there goes with it, and the old key no longer holds it. */
export function moveHiddenPanel(from: null | string, to: string): void {
  const others = openedByPage.get(from)

  if (others !== undefined) {
    openedByPage.delete(from)
    openedByPage.set(to, others)
  }

  const panel = hiddenByToggle.get(from)

  if (!panel) {
    return
  }

  hiddenByToggle.delete(from)
  rememberHidden(to, panel)
}

$developerToolShown.listen(shown => {
  if (shown) {
    hiddenByToggle.delete($focusedStoredSessionId.get())
    const back = [...stowed]
    stowed.clear()
    back.forEach(id => setTreePaneHidden(id, false))
  } else {
    // Hidden since the page opened it: whatever shows it next is the user's.
    openedByPage.delete($focusedStoredSessionId.get())
  }
})

// Show: what the toggle hid in this chat comes back with the same tab in front; with nothing recorded,
// Overview (or an open Browser tab in Engineer mode).
function showSidePanel(): void {
  openedByPage.delete($focusedStoredSessionId.get())
  // A tool the toggle hid may have left the tree since (its Browser tab closed).
  const current = $layoutTree.get()
  const inTree = new Set(current ? allPaneIds(current) : [])
  const chat = $focusedStoredSessionId.get()
  const hidden = hiddenByToggle.get(chat)
  const restored = (hidden?.tools ?? []).filter(id => inTree.has(id))
  const front = hidden && restored.includes(hidden.front) ? hidden.front : null
  hiddenByToggle.delete(chat)

  // Per Figma M0 / J1 / M3: always ensure pinned Overview is present in the consolidated side panel.
  // With nothing to bring back, Simple mode opens directly onto Overview; Engineer mode defaults to
  // Overview (or fronts an open Browser tab if the user already had one in the panel).
  const browser = openBrowserPane()
  const target = front ?? ($interfaceMode.get() === 'advanced' && browser ? browser : OVERVIEW_PANE_ID)

  openOverviewPane()
  setTreeSideCollapsed('right', false)
  prepareDeveloperToolPanel(OVERVIEW_PANE_ID)
  revealTreePane(OVERVIEW_PANE_ID)
  restoreTreePane(OVERVIEW_PANE_ID)
  prepareDeveloperToolPanel(OVERVIEW_PANE_ID)

  // A tool-panel plugin pane (Bot Screen) has no rail tile of its own, so hiding the side hid its
  // tab too; re-showing the side must bring it back rather than strand it mounted-but-hidden.
  const tree = $layoutTree.get()
  const panel = tree ? toolPanel(tree) : null
  const pluginPanes = (panel?.panes ?? []).filter(
    id => isRegisteredToolPanelPane(id) && $hiddenTreePanes.get().has(id)
  )

  pluginPanes.forEach(restoreTreePane)

  // The rest of what was hidden comes back behind the front tab. Through each tool's opener, so its
  // open store (what the chat records) agrees with the screen.
  for (const id of restored) {
    if (id !== target && id !== OVERVIEW_PANE_ID) {
      prepareDeveloperToolPanel(id)
      reopenTreePane(id)
    }
  }

  if (target !== OVERVIEW_PANE_ID) {
    prepareDeveloperToolPanel(target)
    reopenTreePane(target)
    prepareDeveloperToolPanel(target)
  } else {
    if (!$overviewOpen.get()) {
      openOverviewPane()
    }

    // Overview was in front: the tools brought back above fronted themselves on the way in.
    if (restored.length > 0) {
      revealTreePane(OVERVIEW_PANE_ID)
    }
  }
}

// Hide: every zone showing a tool, after recording what goes for the next Show in this chat.
function hideSidePanel(shown: string[]): void {
  const tree = $layoutTree.get()
  const panel = tree ? toolPanel(tree) : null
  // The panel's active tab; while that can't show, the stand-in its strip paints (not the first tool in
  // the tree, which may stand in another zone).
  const front = [panel?.active, panel && displayedPaneInGroup(panel)].find(id => id && shown.includes(id))
  // Hide closes every tool in each zone it hides, the tabs behind the front one too.
  const zones = tree ? shown.map(id => findGroupOfPane(tree, id)?.panes ?? []) : []
  const behind = [...new Set(zones.flat())].filter(
    id => (isTool(id) || spotOwner(tree!, id) === 'sidebar') && !shown.includes(id) && toolOpen(id)
  )

  rememberHidden($focusedStoredSessionId.get(), {
    front: front ?? shown[0]!,
    tools: [...shown, ...behind]
  })

  // Every zone showing a tool, so one press leaves the side empty: the panel as a whole, and a tool in a
  // zone of its own by itself, then the tab that takes its place there.
  for (const tool of [...shown, ...behind]) {
    if (painted(tool) && !hideDeveloperToolPanel(tool)) {
      hideTool(tool)
    }
  }

  // Saved with the layout, so the side is still hidden after a restart. Files' closer folds it only from here.
  // Not while another column on that side is still on screen.
  const side = fileBrowserSide()

  if (tree && !allPaneIds(tree).some(id => treeSideOfPane(id) === side && isPaneVisible(id))) {
    setTreeSideCollapsed(side, true)
  }
}

/** The band's right sidebar button and its keybind, on a wide redesign window: hide the tool panel,
 *  or show it again as it was hidden. Classic's button is positional (it folds the outermost column
 *  right of the chat), which here is whichever tool zone happens to stand last, not the panel. False
 *  where that positional toggle still applies (classic, and the medium layout's sheets). */
export function toggleDeveloperToolPanel(): boolean {
  if (!panelDocked()) {
    return false
  }

  const shown = shownTools()

  if (shown.length === 0) {
    asPanelRestore(showSidePanel)
  } else {
    hideSidePanel(shown)
  }

  return true
}

/** Whether the Portal Overview tab is currently visible in the right side panel (or narrow sheet). */
export const $overviewPaneVisible = computed(
  [$portalShell, $paneVisible(OVERVIEW_PANE_ID), $narrowViewport, $shownOverlayPane],
  (portal, dockedVisible, narrow, shownPane) =>
    portal && (narrow ? shownPane === OVERVIEW_PANE_ID : dockedVisible)
)

/** Key of the contribution currently displayed in the open Overview pane, or null when Overview is
 *  closed or showing the built-in single-agent view. */
export const $activeOverviewKey = computed(
  [$overviewPaneVisible, $activeOverviewContribution],
  (open, active) => (open ? (active?.key ?? null) : null)
)

/** Focus a main-area pane in the layout tree and point Overview's active-content tracker at it. */
function focusOverviewTargetPane(targetPaneId: string): void {
  const tree = $layoutTree.get()
  const group = tree ? findGroupOfPane(tree, targetPaneId) : null

  if (group) {
    activateTreePane(group.id, targetPaneId)
    noteActiveTreeGroup(group.id)
  }

  $lastApprovalContentPane.set(targetPaneId)
}

/** Toggle the Portal Overview tab in the consolidated side panel (or narrow sheet): opens and fronts
 *  Overview when closed, behind another tab, or switching from another focused split pane; hides the
 *  panel only when Overview is already visible for this pane. */
export function toggleOverviewPane(targetPaneId?: string): boolean {
  if (!$portalShell.get()) {
    return false
  }

  const switchingTarget = Boolean(targetPaneId && $lastApprovalContentPane.get() !== targetPaneId)

  if (targetPaneId) {
    focusOverviewTargetPane(targetPaneId)
  }

  if ($narrowViewport.get()) {
    const open = $shownOverlayPane.get() === OVERVIEW_PANE_ID

    if (!open || switchingTarget) {
      openOverviewPane()
      restoreTreePane(OVERVIEW_PANE_ID)
      togglePaneReveal(OVERVIEW_PANE_ID, 'open')

      return true
    }

    togglePaneReveal(OVERVIEW_PANE_ID, 'close')

    return true
  }

  if (isPaneVisible(OVERVIEW_PANE_ID) && !switchingTarget) {
    if (!hideDeveloperToolPanel(OVERVIEW_PANE_ID)) {
      closeOverviewPane()
      setTreePaneHidden(OVERVIEW_PANE_ID, true)
    }

    return true
  }

  openedByPage.delete($focusedStoredSessionId.get())
  openOverviewPane()
  setTreeSideCollapsed('right', false)
  prepareDeveloperToolPanel(OVERVIEW_PANE_ID)
  revealTreePane(OVERVIEW_PANE_ID)
  restoreTreePane(OVERVIEW_PANE_ID)
  prepareDeveloperToolPanel(OVERVIEW_PANE_ID)

  return true
}

registerToolPanelPreparer(prepareDeveloperToolPanel)
