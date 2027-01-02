import { useStore } from '@nanostores/react'
import { type ReactNode, useCallback } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { focusedTile, mainChatReturnRoute } from '@/app/chat/sidebar/chat-return'
import { hudTargetSessionId } from '@/app/hud/handoff'
import { toggleTerminalPane } from '@/app/right-sidebar/terminal/reveal-focus'
import { $workspaceIsPage, appViewForPath, isOverlayView } from '@/app/routes'
import { settingsEntryRoute } from '@/app/settings/last-page'
import { CompactNavButton, CompactNavRow } from '@/app/shell/compact-nav'
import { navigateToSessionVisit } from '@/app/shell/session-history'
import { useSidebarEdges } from '@/app/shell/titlebar-controls'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { toggleLayoutEditMode } from '@/components/pane-shell/edit-mode'
import { $narrowOverlayPaneIds } from '@/components/pane-shell/narrow-overlay-state'
import type { GroupNode } from '@/components/pane-shell/tree/model'
import { tabStripVisibleForZone } from '@/components/pane-shell/tree/renderer/strip-visibility'
import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import type { ZoneHeaderChrome, ZoneHeaderHook } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { showTreePane } from '@/components/pane-shell/tree/show-pane'
import {
  $layoutTree,
  $narrowViewport,
  $paneVisible,
  activateTreePane,
  closeTabPane,
  displayedPaneInGroup,
  isSessionStripPane,
  moveTreePanes,
  noteActiveTreeGroup
} from '@/components/pane-shell/tree/store'
import { Button, buttonVariants } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { PaneStripGlyph } from '@/components/ui/pane-tab'
import { Tip, TipHintLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { formatCombo } from '@/lib/keybinds/combo'
import {
  publishSimpleChatChipHost,
  SIMPLE_CHAT_CHIP_HOST_SLOT,
  simpleChatChipHostId
} from '@/lib/simple-chat-chip-host'
import { cn } from '@/lib/utils'
import { enterPane } from '@/store/fronted-chat'
import { canUseHud, toggleHud } from '@/store/hud'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { $bindings } from '@/store/keybinds'
import { $sidebarOpen, CHAT_SIDEBAR_PANE_ID, toggleSidebarOpen } from '@/store/layout'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { rememberSessionTileStack } from '@/store/session-states/chat-splits'
import { usePortalShell } from '@/store/shell-variant'
import { $tabStripDefault, type TabStripDefault } from '@/store/tabstrip-prefs'

import { $widthClass } from './breakpoints'
import {
  type OverflowTabEntry,
  PortalPanelAddToolMenu,
  PortalPanelMoreContextMenu,
  PortalPanelMoreMenu,
  PortalPanelNewTabButton,
  PortalTabOverflowChip,
  usePortalPanelMoreItems
} from './portal-tab-overflow'
import {
  $portalConversationZones,
  classifyPortalZone,
  conversationZonesWithChatIn,
  isConversationPane,
  isPageTabPane,
  type PortalConversationZones,
  visibleConversationGroups
} from './portal-zone-stripless'

export function usePortalConversation(paneId: string) {
  const portal = usePortalShell()
  const page = useStore($workspaceIsPage)

  return portal && isConversationPane(paneId) && (paneId !== 'workspace' || !page)
}

/** Close the split, not its conversations. Resolve both groups at click time: a stale
 *  button must never close the last chat or move a tab out of a newly focused page. */
function closeConversationPane(groupId: string) {
  const groups = visibleConversationGroups($layoutTree.get())
  const source = groups.find(group => group.id === groupId)
  const target =
    groups.find(group => group.id !== groupId && group.panes.includes('workspace')) ??
    groups.find(group => group.id !== groupId)

  if (!source || !target) {
    return
  }

  const active = displayedPaneInGroup(target)
  const before = source.panes.includes('workspace') ? target.panes[0] : null

  moveTreePanes(source.panes, { before, groupId: target.id, pos: 'center' }, active)
  noteActiveTreeGroup(target.id)
  rememberSessionTileStack(active)
}

function CloseConversationPane({ groupId }: { groupId: string }) {
  const { t } = useI18n()

  return (
    <PaneStripGlyph
      icon={<Codicon name="close" size="0.875rem" />}
      label={t.zones.closePane}
      onSelect={() => closeConversationPane(groupId)}
    />
  )
}

interface ChatRow {
  active: string
  compact: boolean
  isAdvanced: boolean
  node: GroupNode
  overflowTabs: () => OverflowTabEntry[]
  shown: readonly string[]
}

/** Conversation-zone chrome for one panel of the (possibly split) chat canvas.
 *
 *  A split puts several conversations on the same canvas: each needs its own tab chrome —
 *  title, ✕, tab menu — but the window-level controls belong to ONE panel only. `leadingId`
 *  is the top-left zone (compact nav), `trailingId` the top-right zone (chats / side panel /
 *  View menu); an unsplit zone is both. A column split's TOP child owns both corners, so a
 *  stacked right column never buries the controls halfway down the window. */
function conversationZoneChrome(opts: ChatRow & {
  /** In place of the trailing controls. */
  controls?: ReactNode
  zones: PortalConversationZones
}): ZoneHeaderChrome {
  const { active, compact, controls, isAdvanced, node, overflowTabs, shown, zones } = opts
  const isSplit = zones.count > 1
  const isLeading = !zones.leadingId || zones.leadingId === node.id
  const isTrailing = !isSplit || zones.trailingId === node.id
  // Outside the scroller: a single tab, overflow and the compact picker all keep the same exit.
  const conversationHeader = controls ?? (
    <>
      {isSplit && <CloseConversationPane groupId={node.id} />}
      {isTrailing &&
        (isAdvanced ? <PortalConversationHeader paneId={active} /> : <PortalSimpleStackedTools paneId={active} />)}
    </>
  )

  if (!isAdvanced) {
    // One chat keeps the lone floating toggle: no top bar, no tabs — but only the workspace
    // itself is the "one chat". A lone session/bot pane beside a full page (`/settings`,
    // `/kanban`) is a secondary conversation and keeps its 48px bar, title, ✕ and tab menu.
    // Stacked chats (session tabs and Group Chat tabs share this column) use one unified 48px
    // bar with the tab strip and Simple's two toggles (no double-stacked headers, no Engineer
    // View menu). Split panes get the same bar so every chat panel keeps its title, its ✕ and
    // its tab menu.
    if (shown.length > 1 || isSplit || active !== 'workspace') {
      return {
        conversationBar: true,
        conversationHeader,
        headerLeading: compact && isLeading ? <PortalCompactNavToggle paneId={active} /> : null,
        hideNewTab: true,
        stripless: true,
        stripVisible: true
      }
    }

    return {
      conversationBar: false,
      conversationHeader: <PortalSimpleFloatingToggle groupId={node.id} paneId={active} />,
      hideNewTab: true,
      stripless: true,
      stripVisible: false
    }
  }

  const overflowCount = Math.max(0, shown.length - 5)
  const closeAllExtra = () => {
    for (const id of shown) {
      if (id !== 'workspace') {
        closeTabPane(id)
      }
    }
  }

  return {
    conversationBar: true,
    conversationHeader,
    headerLeading: compact && isLeading ? <PortalCompactNavToggle paneId={active} /> : null,
    stripless: true,
    stripTrailing:
      overflowCount > 0 ? (
        <PortalTabOverflowChip
          hiddenCount={overflowCount}
          onCloseAll={closeAllExtra}
          searchable
          tabs={overflowTabs()}
        />
      ) : null,
    stripVisible: true
  }
}

/** Zone header resolver for Portal (Figma 00 · Global / J / M):
 *  - Simple (Default) mode chat column: NO top chat bar — only the floating 32px right-sidebar toggle;
 *    a stacked column keeps its tab strip so every chat is reachable.
 *  - Simple (Default) mode side panel: NO tab row when Overview is alone; tab row appears once a second tab opens.
 *  - Engineer (Advanced) mode chat column: 48px chat bar with tabs, a `+` that opens another chat tab,
 *    +N overflow, side-panel toggle, and View menu.
 *  - Engineer (Advanced) mode side panel: tab row with pinned Overview leftmost + `+` ("Open in this panel"). */
export const usePortalZoneHeader: ZoneHeaderHook = (node, options) => {
  // The side panel's ⋮ rows, shared by the dropdown, the tools-cluster right-click,
  // and the header's empty areas (gapMenu) — one items function for all of them.
  const panelMenuItems = usePortalPanelMoreItems(options.shown)
  const portal = usePortalShell()
  const advanced = useStore($showsAdvancedChrome)
  const compact = useStore($widthClass) === 'compact'
  const { pathname } = useLocation()
  const page = useStore($workspaceIsPage)
  const conversationZones = useStore($portalConversationZones)
  const narrow = useStore($narrowViewport)
  const navigate = useNavigate()
  const stripDefault = useStore($tabStripDefault)
  const strip = tabStripVisibleForZone({ ...options, mode: node.tabStrip })
  const tree = $layoutTree.get()
  const zoneKind = portal
    ? classifyPortalZone(node, {
        active: options.active,
        headerVeto: paneChrome(options.paneFor(options.active)).headerVeto,
        tree,
        workspaceIsPage: page
      })
    : 'standard'

  const toOverflowEntries = (): OverflowTabEntry[] =>
    options.shown.map(id => {
      const pane = options.paneFor(id)
      const chrome = paneChrome(pane)
      const label = chrome.tabTitleText?.() ?? pane?.title ?? id
      const closeable = id !== OVERVIEW_PANE_ID && !chrome.uncloseable

      return {
        active: id === options.active,
        closeable,
        icon: chrome.tabLead?.(),
        id,
        label,
        onClose: closeable ? () => closeTabPane(id) : undefined,
        // The sheet lists tabs of other zones too, and has to move to the one picked.
        onSelect: () => {
          if (narrow && zoneKind === 'side-panel') {
            showTreePane(id)

            return
          }

          activateTreePane(node.id, id)
          enterPane(node.id, id)
        }
      }
    })

  if (zoneKind === 'sessions') {
    return {
      conversationBar: false,
      conversationHeader: null,
      hideNewTab: true,
      stripless: true,
      stripVisible: false
    }
  }

  if (zoneKind === 'side-panel') {
    const onlyOverview = options.shown.length <= 1 && options.shown[0] === OVERVIEW_PANE_ID
    const overflowCount = Math.max(0, options.shown.length - 3)
    const stripVisible = advanced || !onlyOverview

    return {
      conversationBar: false,
      // Simple hides the strip while Overview is alone, and the strip carries
      // the "+": float it over the pane instead, or the first page is unreachable.
      conversationHeader: stripVisible ? null : (
        <div className="portal-panel-floating-tools" data-slot="portal-panel-floating-tools">
          <PortalPanelNewTabButton floating />
        </div>
      ),
      // Right-click on the header's empty areas (gap, padding, spacer) opens the
      // ⋮ rows at the cursor — the same items the strip's zone menu serves for a
      // gap press and the tools cluster serves from its own trigger.
      gapMenu: panelMenuItems,
      hideNewTab: true,
      pinFirstPaneId: OVERVIEW_PANE_ID,
      stripless: true,
      stripTrailing: (
        <>
          {overflowCount > 0 && <PortalTabOverflowChip hiddenCount={overflowCount} tabs={toOverflowEntries()} />}
          {advanced ? (
            /* Right-click the `+` / ⋮ cluster: the ⋮ menu's exact rows at the cursor. */
            <PortalPanelMoreContextMenu shownPanes={options.shown}>
              <div className="flex items-center [-webkit-app-region:no-drag]" data-slot="portal-panel-tools">
                <PortalPanelAddToolMenu groupId={node.id} shownPanes={options.shown} />
                <PortalPanelMoreMenu shownPanes={options.shown} />
              </div>
            </PortalPanelMoreContextMenu>
          ) : (
            <PortalPanelNewTabButton />
          )}
        </>
      ),
      stripVisible
    }
  }

  const row: ChatRow = {
    active: options.active,
    compact,
    isAdvanced: advanced,
    node,
    overflowTabs: toOverflowEntries,
    shown: options.shown
  }

  if (zoneKind === 'conversation') {
    return conversationZoneChrome({ ...row, zones: conversationZones })
  }

  if (zoneKind === 'page') {
    return pageZoneChrome(row, navigate, pathname, page, node.tabStrip ?? stripDefault, strip)
  }

  if (portal && tree && strip && isMainChatRow(row)) {
    return toolInChatRowChrome(row, conversationZonesWithChatIn(tree, node), conversationZones.count > 0)
  }

  const pageTab = simplePageTabChrome({ active: options.active, advanced, minimized: node.minimized, portal, strip })

  if (pageTab) {
    return pageTab
  }

  return {
    conversationBar: false,
    conversationHeader: null,
    stripVisible: strip
  }
}

function pageZoneChrome(
  row: ChatRow,
  navigate: ReturnType<typeof useNavigate>,
  pathname: string,
  page: boolean,
  mode: TabStripDefault,
  strip: boolean
): ZoneHeaderChrome {
  // The compact page's one navigation row: a 48px row above the page's own header, opening the
  // global navigation sheet. Every workspace page gets it, whether or not the page scrolls its
  // own title (HADESK-999).
  const visiblePage = !row.node.minimized && !isOverlayView(appViewForPath(pathname))
  const compactPage = row.compact && visiblePage

  // Keep the veto for plugin panes and for Auto. Always offers the underlying chats, not a page tab.
  if (visiblePage && page && row.active === 'workspace' && mode === 'always') {
    return {
      conversationBar: false,
      conversationHeader: null,
      headerLeading: row.compact ? <CompactNavButton /> : null,
      hideNewTab: true,
      onPageTabEnter: id => {
        if (!isSessionStripPane(id)) {
          return
        }

        const route = mainChatReturnRoute()
        const tile = focusedTile(id)

        if (tile) {
          navigateToSessionVisit(navigate, route, tile)
        } else {
          void navigate(route)
        }
      },
      stripless: true,
      stripVisible: true
    }
  }

  return {
    conversationBar: false,
    conversationHeader: null,
    headerLeading: compactPage ? <CompactNavRow /> : null,
    stripless: true,
    stripVisible: strip
  }
}

const isMainChatRow = ({ node, shown }: ChatRow) => !node.minimized && shown.includes('workspace')

/** A tool or plugin tab in front of the main chat's row: the chat's bar, with room for its controls. */
function toolInChatRowChrome(row: ChatRow, zones: PortalConversationZones, chatBeside: boolean): ZoneHeaderChrome {
  const { active, compact, isAdvanced, node } = row

  const controls = (
    <ChatControlsRoom
      advanced={isAdvanced}
      // Simple's one door to the right sidebar, unless a chat beside this row has it.
      sidePanelToggle={!isAdvanced && isPageTabPane(active) && !chatBeside}
      split={zones.count > 1}
      tools={zones.trailingId === node.id ? chatBarTools(isAdvanced, compact) : []}
    />
  )

  return { ...conversationZoneChrome({ ...row, controls, zones }), hideNewTab: false, stripless: false }
}

/** The controls at the end of a chat bar, first to last. */
function chatBarTools(advanced: boolean, compact: boolean) {
  const chats = compact ? [] : [PortalChatsToggle]

  return advanced
    ? [...chats, PortalTerminalToggle, PortalSidePanelToggle, PortalViewMenu]
    : [...chats, PortalSidePanelToggle]
}

function ChatBarTools({ advanced }: { advanced: boolean }) {
  const compact = useStore($widthClass) === 'compact'

  return chatBarTools(advanced, compact).map(Tool => <Tool key={Tool.name} />)
}

/** The room of the chat's controls while a tool or plugin tab is in front, so no tab moves from under the
 *  pointer when one is picked. The controls are not mounted: nothing can find, focus or count them. In
 *  Simple the strip gains a "+" the chats do not have, and the room gives way by its width. */
function ChatControlsRoom({
  advanced,
  sidePanelToggle,
  split,
  tools
}: {
  advanced: boolean
  sidePanelToggle: boolean
  split: boolean
  tools: ReturnType<typeof chatBarTools>
}) {
  return (
    <div
      className={cn('flex shrink-0 items-center', !advanced && '-ms-7')}
      data-slot="portal-chat-controls-room"
    >
      {split && <span className={buttonVariants({ className: 'invisible', size: 'icon-xs', variant: 'ghost' })} />}
      {tools.length > 0 && (
        <div className="portal-chat-bar-tools" data-room-of={advanced ? 'portal-chat-bar-tools' : undefined}>
          {tools.map(Tool =>
            sidePanelToggle && Tool === PortalSidePanelToggle ? (
              <Tool key={Tool.name} />
            ) : (
              <span
                className={buttonVariants({
                  className: 'portal-chrome-button invisible',
                  size: 'icon-titlebar',
                  variant: 'ghost'
                })}
                key={Tool.name}
              />
            )
          )}
        </div>
      )}
    </div>
  )
}

/** Simple mode's one on-screen door to the right sidebar is the chat column's toggle; a page or a
 *  plugin workspace standing in a chat's place (its own zone, or a tab in the chat's) carries it
 *  too, at the end of its strip or, stripless, on the same floating band. */
function simplePageTabChrome(zone: {
  active: string
  advanced: boolean
  minimized?: boolean
  portal: boolean
  strip: boolean
}): ReturnType<ZoneHeaderHook> | null {
  if (!zone.portal || zone.advanced || zone.minimized || !isPageTabPane(zone.active)) {
    return null
  }

  // The chat bar's slot, not the strip's trailing end: a narrow touch window swaps the strip for
  // the compact tab picker, which draws no trailing chrome.
  return zone.strip
    ? {
        conversationBar: true,
        conversationHeader: (
          <div className="portal-chat-bar-tools" data-slot="portal-chat-bar-tools">
            <PortalSidePanelToggle />
          </div>
        ),
        stripVisible: true
      }
    : {
        conversationBar: false,
        conversationHeader: (
          <div className="portal-simple-panel-toggle-wrap" data-slot="portal-simple-panel-toggle" data-window-drag="">
            <PortalSimplePanelToggle />
          </div>
        ),
        stripVisible: false
      }
}

/** Simple mode's floating header strip: the chat list's own show/hide control (always present, so
 *  the list can be folded and restored without the rail), the agent chip host, and the 32px
 *  right-sidebar toggle at the trailing edge (Figma M0/J1/N1). Below wide the chat list is a sheet;
 *  the same control is that sheet's one button (HADESK-318, HADESK-602). */
function PortalSimpleFloatingToggle({ groupId, paneId }: { groupId: string; paneId: string }) {
  const { pathname } = useLocation()
  const page = useStore($workspaceIsPage)
  const hostId = simpleChatChipHostId(groupId)
  const compact = useStore($widthClass) === 'compact'
  // Stable, so React attaches it once per mount: the chip docks here for as long as the band is up.
  const publishHost = useCallback(
    (host: HTMLDivElement | null) => (host ? publishSimpleChatChipHost(hostId, host) : undefined),
    [hostId]
  )

  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }

  return (
    <div className="portal-simple-panel-toggle-wrap" data-slot="portal-simple-panel-toggle" data-window-drag="">
      {/* Compact leads with the one navigation button, before the chat identity chip
          (HADESK-999); wider windows keep the chats-only control after the chip. */}
      {compact && <PortalCompactChatsButton />}
      <div
        className="portal-simple-chip-host [-webkit-app-region:no-drag]"
        data-slot={SIMPLE_CHAT_CHIP_HOST_SLOT}
        id={hostId}
        ref={publishHost}
      />
      {!compact && <PortalChatsToggle variant="simple" />}
      <PortalSimplePanelToggle />
    </div>
  )
}

/** Simple mode's 32px right-sidebar toggle, at the trailing edge of its floating band. */
function PortalSimplePanelToggle() {
  const { t } = useI18n()
  const { right } = useSidebarEdges()
  const label = right.open ? t.titlebar.hideRightSidebar : t.titlebar.showRightSidebar

  return (
    <Tip label={label} placement="toolbar">
      <button
        aria-expanded={right.expanded}
        aria-label={label}
        aria-pressed={right.open}
        className="portal-simple-panel-toggle [-webkit-app-region:no-drag]"
        data-active={right.open || undefined}
        onClick={() => right.toggle()}
        onPointerDown={event => event.stopPropagation()}
        type="button"
      >
        <TitlebarIcon name="layout-sidebar-right" />
      </button>
    </Tip>
  )
}

/** Trailing controls for stacked Simple chat tabs inside the single 48px header bar: chats toggle
 *  and right side-panel toggle (no Engineer View menu). */
function PortalSimpleStackedTools({ paneId }: { paneId: string }) {
  const { pathname } = useLocation()
  const page = useStore($workspaceIsPage)

  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }

  return (
    <div className="portal-chat-bar-tools" data-slot="portal-simple-stacked-tools">
      <ChatBarTools advanced={false} />
    </div>
  )
}

/** Chrome stays outside the chat host, so mode/theme changes cannot discard its draft.
 *  Engineer mode 48px chat bar trailing controls (Figma J1–J3 / M3): the chats toggle (always, open
 *  or folded), right side-panel toggle, and compact ⌄ View menu (bottom status bar stays intact). */
export function PortalConversationHeader({ paneId }: { paneId: string }) {
  const { pathname } = useLocation()
  const page = useStore($workspaceIsPage)

  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }

  return (
    <div className="portal-chat-bar-tools" data-slot="portal-chat-bar-tools">
      <ChatBarTools advanced />
    </div>
  )
}

/** The chat's compact navigation button, wired to the combined navigation + chats drawer. */
function PortalCompactChatsButton() {
  const { t } = useI18n()
  const { left } = useSidebarEdges()

  return (
    <CompactNavButton
      label={left.open ? t.simplifiedAgents.hideChats : t.simplifiedAgents.showChats}
      onToggle={left.toggle}
      open={left.open}
    />
  )
}

/** The chat's compact navigation trigger: the same button every surface uses, wired to the chat's
 *  combined navigation + chats drawer (HADESK-367, HADESK-999). */
function PortalCompactNavToggle({ paneId }: { paneId: string }) {
  const { pathname } = useLocation()
  const page = useStore($workspaceIsPage)

  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }

  return (
    <div className="portal-chat-bar-leading" data-slot="portal-chat-bar-leading">
      <PortalCompactChatsButton />
    </div>
  )
}

/** The conversation header's own chats control (HADESK-602): Hide chats while the list is on
 *  screen, Show chats while it is folded, so the active Chats destination is a shortcut instead of
 *  the only entry point. Wide windows dock the list; below wide it is the layout's sessions sheet,
 *  which this button drives as that sheet's one control. Compact keeps its leading menu button
 *  instead of a second header control. */
export function PortalChatsToggle({ variant = 'chrome' }: { variant?: 'chrome' | 'simple' }) {
  const { t } = useI18n()
  const sidebarOpen = useStore($sidebarOpen)
  const narrow = useStore($narrowViewport)
  const overlayPanes = useStore($narrowOverlayPaneIds)
  const compact = useStore($widthClass) === 'compact'
  const { left } = useSidebarEdges()
  const open = narrow ? overlayPanes.has(CHAT_SIDEBAR_PANE_ID) : sidebarOpen
  const label = open ? t.simplifiedAgents.hideChats : t.simplifiedAgents.showChats

  if (compact) {
    return null
  }

  const toggle = () => {
    if (narrow) {
      left.toggle()
    } else {
      toggleSidebarOpen()
    }
  }

  const icon = (
    <TitlebarIcon name={compact ? 'menu' : open ? 'layout-sidebar-left' : 'layout-sidebar-left-off'} />
  )

  if (variant === 'simple') {
    return (
      <Tip label={label} placement="toolbar">
        <button
          aria-expanded={open}
          aria-label={label}
          className="portal-simple-panel-toggle portal-simple-panel-toggle-left [-webkit-app-region:no-drag]"
          data-active={open || undefined}
          data-slot="portal-simple-chats-toggle"
          onClick={toggle}
          onPointerDown={event => event.stopPropagation()}
          type="button"
        >
          {icon}
        </button>
      </Tip>
    )
  }

  return (
    <Tip label={label} placement="toolbar">
      <Button
        aria-expanded={open}
        aria-label={label}
        className="portal-chrome-button"
        data-slot="portal-chats-toggle"
        onClick={toggle}
        onPointerDown={event => event.stopPropagation()}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        {icon}
      </Button>
    </Tip>
  )
}

/** The chat bar's side-panel toggle: the developer tool panel where it has a column, the pane
 *  sheets below wide (the same right edge the band's button drove). */
export function PortalSidePanelToggle() {
  const { t } = useI18n()
  const { right } = useSidebarEdges()
  const label = right.open ? t.titlebar.hideRightSidebar : t.titlebar.showRightSidebar

  return (
    <Tip label={label} placement="toolbar">
      <Button
        aria-expanded={right.expanded}
        aria-label={label}
        aria-pressed={right.open}
        className="portal-chrome-button"
        data-slot="portal-side-panel-toggle"
        onClick={() => right.toggle()}
        onPointerDown={event => event.stopPropagation()}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        <TitlebarIcon name="layout-sidebar-right" />
      </Button>
    </Tip>
  )
}

/** The chat bar's Terminal control: the visible door to the tool panel, next to
 *  the side-panel toggle. Without it the pane was reachable only from the View
 *  menu (compact) or a ⌃`/palette chord — remote users who needed a shell on a
 *  machine had no on-screen hint it existed. Reads the tree, so a stacked or
 *  minimized terminal reports its real visibility. */
export function PortalTerminalToggle() {
  const { t } = useI18n()
  const bindings = useStore($bindings)
  const open = useStore($paneVisible('terminal'))
  const label = open ? t.rightSidebar.terminalHide : t.sidebar.terminal
  const hint = bindings['view.showTerminal']?.[0]

  return (
    <Tip label={<TipHintLabel hint={hint && formatCombo(hint)} text={label} />} placement="toolbar">
      <Button
        aria-expanded={open}
        aria-label={label}
        aria-pressed={open}
        className="portal-chrome-button"
        data-slot="portal-terminal-toggle"
        onClick={() => toggleTerminalPane()}
        onPointerDown={event => event.stopPropagation()}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        <TitlebarIcon name="terminal" />
      </Button>
    </Tip>
  )
}

/** Engineer mode compact ⌄ "View" menu next to the side-panel toggle (Figma J3). It carries the
 *  Terminal toggle the classic bottom bar had: the redesign's status bar leaves the terminal to the
 *  side panel's `+` menu, and a phone gets neither the bar nor that menu (HADESK-665). */
function PortalViewMenu() {
  const { t } = useI18n()
  const navigate = useNavigate()
  const location = useLocation()
  const { right } = useSidebarEdges()
  const compact = useStore($widthClass) === 'compact'
  const terminalOpen = useStore($paneVisible('terminal'))
  const hud = canUseHud()

  return (
    <DropdownMenu>
      <Tip label={t.keybinds.categories.view} placement="toolbar">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={t.keybinds.categories.view}
            className="portal-chat-view portal-chrome-button [-webkit-app-region:no-drag]"
            size="icon-titlebar"
            type="button"
            variant="ghost"
          >
            <TitlebarIcon name="chevron-down" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end" className="portal-chat-view-menu" sideOffset={8}>
        <DropdownMenuLabel className="normal-case tracking-normal">{t.keybinds.categories.view}</DropdownMenuLabel>
        <DropdownMenuItem onSelect={() => right.toggle()}>
          <Codicon name="layout-sidebar-right" />
          <span className="flex-1 [&:lang(en)]:capitalize">{t.rightSidebar.aria}</span>
          {right.open && <Codicon className="text-(--portal-text-brand)" name="check" size="0.8125rem" />}
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => toggleTerminalPane()}>
          <Codicon name="terminal" />
          <span className="flex-1">{t.sidebar.terminal}</span>
          {terminalOpen && <Codicon className="text-(--portal-text-brand)" name="check" size="0.8125rem" />}
        </DropdownMenuItem>
        {(!compact || hud) && <DropdownMenuSeparator />}
        {!compact && (
          <DropdownMenuItem onSelect={() => toggleLayoutEditMode()}>
            <Codicon name="layout" />
            <span>{t.titlebar.layoutEditor}</span>
          </DropdownMenuItem>
        )}
        {hud && (
          <DropdownMenuItem onSelect={() => toggleHud(hudTargetSessionId())}>
            <Codicon name="comment-discussion" />
            <span>{t.titlebar.enterHud}</span>
          </DropdownMenuItem>
        )}
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => navigate(settingsEntryRoute(location))}>
          <Codicon name="settings-gear" />
          <span>{t.titlebar.openSettings}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
