import { useStore } from '@nanostores/react'
import { useLocation, useNavigate } from 'react-router'

import { hudTargetSessionId } from '@/app/hud/handoff'
import { $workspaceIsPage, appViewForPath, isOverlayView, SETTINGS_ROUTE } from '@/app/routes'
import { $sidebarRevealSurface } from '@/app/shell/band-tools'
import { $openSheet, toggleShellSheet } from '@/app/shell/shell-sheet'
import { useSidebarEdges } from '@/app/shell/titlebar-controls'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { toggleLayoutEditMode } from '@/components/pane-shell/edit-mode'
import { tabStripVisibleForZone } from '@/components/pane-shell/tree/renderer/strip-visibility'
import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import type { ZoneHeaderHook } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import {
  $layoutTree,
  $narrowViewport,
  activateTreePane,
  closeTabPane
} from '@/components/pane-shell/tree/store'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { SIMPLE_CHAT_CHIP_HOST_SLOT, simpleChatChipHostId } from '@/lib/simple-chat-chip-host'
import { canUseHud, toggleHud } from '@/store/hud'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { OVERVIEW_PANE_ID } from '@/store/overview-pane'
import { usePortalShell } from '@/store/shell-variant'
import { $tabStripDefault } from '@/store/tabstrip-prefs'

import { $widthClass } from './breakpoints'
import { $pageHasNavToggle } from './page-header'
import {
  type OverflowTabEntry,
  PortalPanelAddToolMenu,
  PortalPanelMoreMenu,
  PortalPanelNewTabButton,
  PortalTabOverflowChip
} from './portal-tab-overflow'
import { classifyPortalZone, isConversationPane } from './portal-zone-stripless'

export function usePortalConversation(paneId: string) {
  const portal = usePortalShell()
  const page = useStore($workspaceIsPage)

  return portal && isConversationPane(paneId) && (paneId !== 'workspace' || !page)
}

function shouldShowCompactWorkspacePageNav(opts: {
  active: string
  compact: boolean
  minimized?: boolean
  page: boolean
  pageHasNavToggle: boolean
  pathname: string
  portal: boolean
}): boolean {
  return (
    opts.portal &&
    opts.compact &&
    !opts.minimized &&
    opts.active === 'workspace' &&
    opts.page &&
    !isOverlayView(appViewForPath(opts.pathname)) &&
    !opts.pageHasNavToggle
  )
}

/** Zone header resolver for Portal (Figma 00 · Global / J / M):
 *  - Simple (Default) mode chat column: NO top chat bar or tabs — only the floating 32px right-sidebar toggle.
 *  - Simple (Default) mode side panel: NO tab row when Overview is alone; tab row appears once a second tab opens.
 *  - Engineer (Advanced) mode chat column: 48px chat bar with tabs (no `+` button), +N overflow, side-panel toggle, and View menu.
 *  - Engineer (Advanced) mode side panel: tab row with pinned Overview leftmost + `+` ("Open in this panel"). */
export const usePortalZoneHeader: ZoneHeaderHook = (node, options) => {
  const portal = usePortalShell()
  const advanced = useStore($showsAdvancedChrome)
  const compact = useStore($widthClass) === 'compact'
  const { pathname } = useLocation()
  const page = useStore($workspaceIsPage)
  const pageHasNavToggle = useStore($pageHasNavToggle)
  useStore($tabStripDefault)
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
        onSelect: () => activateTreePane(node.id, id)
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
      hideNewTab: true,
      pinFirstPaneId: OVERVIEW_PANE_ID,
      stripless: true,
      stripTrailing: (
        <>
          {overflowCount > 0 && <PortalTabOverflowChip hiddenCount={overflowCount} tabs={toOverflowEntries()} />}
          {advanced ? (
            <>
              <PortalPanelAddToolMenu groupId={node.id} shownPanes={options.shown} />
              <PortalPanelMoreMenu shownPanes={options.shown} />
            </>
          ) : (
            <PortalPanelNewTabButton />
          )}
        </>
      ),
      stripVisible
    }
  }

  if (zoneKind === 'conversation') {
    if (!advanced) {
      return {
        conversationBar: false,
        conversationHeader: <PortalSimpleFloatingToggle groupId={node.id} paneId={options.active} />,
        hideNewTab: true,
        stripless: true,
        stripVisible: false
      }
    }

    const overflowCount = Math.max(0, options.shown.length - 5)
    const closeAllExtra = () => {
      for (const id of options.shown) {
        if (id !== 'workspace') {
          closeTabPane(id)
        }
      }
    }

    return {
      conversationBar: true,
      conversationHeader: <PortalConversationHeader paneId={options.active} />,
      headerLeading: compact ? <PortalCompactNavToggle paneId={options.active} /> : null,
      hideNewTab: true,
      stripless: true,
      stripTrailing:
        overflowCount > 0 ? (
          <PortalTabOverflowChip
            hiddenCount={overflowCount}
            onCloseAll={closeAllExtra}
            searchable
            tabs={toOverflowEntries()}
          />
        ) : null,
      stripVisible: true
    }
  }

  if (zoneKind === 'page') {
    if (
      shouldShowCompactWorkspacePageNav({
        active: options.active,
        compact,
        minimized: node.minimized,
        page,
        pageHasNavToggle,
        pathname,
        portal
      })
    ) {
      return {
        conversationBar: false,
        conversationHeader: null,
        headerLeading: <PortalCompactPageNavToggle />,
        stripless: true,
        stripVisible: strip
      }
    }

    return {
      conversationBar: false,
      conversationHeader: null,
      stripless: true,
      stripVisible: strip
    }
  }

  return {
    conversationBar: false,
    conversationHeader: null,
    stripVisible: strip
  }
}

/** Default (Simple) mode floating 32px right-sidebar toggle at top-right of the chat column (Figma M0/J1/N1).
 *  Below wide the rail is already a sheet, so the top strip also carries the left/nav toggle: otherwise a
 *  narrow window loses every way back to the chat list (HADESK-318). Wide keeps the lone right toggle. */
function PortalSimpleFloatingToggle({ groupId, paneId }: { groupId: string; paneId: string }) {
  const { pathname } = useLocation()
  const { t } = useI18n()
  const { left, right } = useSidebarEdges()
  const narrow = useStore($narrowViewport)
  const compact = useStore($widthClass) === 'compact'
  const page = useStore($workspaceIsPage)
  const reveal = useStore($sidebarRevealSurface) === 'floating'

  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }

  const label = right.open ? t.titlebar.hideRightSidebar : t.titlebar.showRightSidebar
  const navLabel = left.open ? t.titlebar.hideSidebar : t.simplifiedAgents.showChats

  return (
    <div className="portal-simple-panel-toggle-wrap" data-slot="portal-simple-panel-toggle" data-window-drag="">
      <div
        className="portal-simple-chip-host [-webkit-app-region:no-drag]"
        data-reveal={reveal || undefined}
        data-slot={SIMPLE_CHAT_CHIP_HOST_SLOT}
        id={simpleChatChipHostId(groupId)}
      />
      {narrow ? (
        <Tip label={navLabel} placement="toolbar">
          <button
            aria-expanded={left.expanded}
            aria-label={navLabel}
            aria-pressed={left.open}
            className="portal-simple-panel-toggle portal-simple-panel-toggle-left [-webkit-app-region:no-drag]"
            data-active={left.open || undefined}
            data-slot="portal-simple-nav-toggle"
            onClick={() => left.toggle()}
            onPointerDown={event => event.stopPropagation()}
            type="button"
          >
            <TitlebarIcon name={compact ? 'menu' : left.open ? 'layout-sidebar-left' : 'layout-sidebar-left-off'} />
          </button>
        </Tip>
      ) : null}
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
    </div>
  )
}

/** Chrome stays outside the chat host, so mode/theme changes cannot discard its draft.
 *  Engineer mode 48px chat bar trailing controls (Figma J1–J3 / M3): sidebar reveal (when folded),
 *  right side-panel toggle, and compact ⌄ View menu (bottom status bar stays intact). */
export function PortalConversationHeader({ paneId }: { paneId: string }) {
  const { pathname } = useLocation()
  const page = useStore($workspaceIsPage)

  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }

  return (
    <div className="portal-chat-bar-tools" data-slot="portal-chat-bar-tools">
      <PortalSidebarToggle />
      <PortalSidePanelToggle />
      <PortalViewMenu />
    </div>
  )
}

/** Leading left menu trigger for Engineer mode at compact (<640px) widths, replacing the trailing
 *  sidebar button so mobile chat headers follow [Menu] · [Title/tabs] · [Tools] (HADESK-367). */
function PortalCompactNavToggle({ paneId }: { paneId: string }) {
  const { pathname } = useLocation()
  const { t } = useI18n()
  const { left } = useSidebarEdges()
  const page = useStore($workspaceIsPage)

  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }

  const label = left.open ? t.titlebar.hideSidebar : t.simplifiedAgents.showChats

  return (
    <div className="portal-chat-bar-leading" data-slot="portal-chat-bar-leading">
      <Tip label={label} placement="toolbar">
        <Button
          aria-expanded={left.expanded}
          aria-label={label}
          className="portal-chrome-button"
          data-slot="portal-compact-nav-toggle"
          onClick={() => left.toggle()}
          onPointerDown={event => event.stopPropagation()}
          size="icon-titlebar"
          type="button"
          variant="ghost"
        >
          <TitlebarIcon name="menu" />
        </Button>
      </Tip>
    </div>
  )
}

/** Leading left menu trigger for compact (<640px) full workspace pages without PageStickyBar
 *  (e.g. /kanban, GH #163341), opening the global navigation sheet so phone users are never stranded. */
function PortalCompactPageNavToggle() {
  const { t } = useI18n()
  const navOpen = useStore($openSheet) === 'nav'
  const label = navOpen ? t.titlebar.hideSidebar : t.titlebar.showSidebar

  return (
    <div className="portal-chat-bar-leading" data-slot="portal-chat-bar-leading">
      <Tip label={label} placement="toolbar">
        <Button
          aria-expanded={navOpen}
          aria-label={label}
          className="portal-chrome-button"
          data-slot="portal-workspace-page-nav-toggle"
          onClick={() => toggleShellSheet('nav')}
          onPointerDown={event => event.stopPropagation()}
          size="icon-titlebar"
          type="button"
          variant="ghost"
        >
          <TitlebarIcon name="menu" />
        </Button>
      </Tip>
    </div>
  )
}

/** The bar's way back to a folded chat sidebar (the band's positional toggle, moved here), and the
 *  chat sidebar's sheet menu below wide. Hidden while that sidebar is open at desktop width, and
 *  replaced by the leading compact menu toggle below 640px. */
export function PortalSidebarToggle() {
  const { t } = useI18n()
  const { left } = useSidebarEdges()
  const reveal = useStore($sidebarRevealSurface)
  const narrow = useStore($narrowViewport)
  const compact = useStore($widthClass) === 'compact'

  if (compact || (!narrow && reveal !== 'band')) {
    return null
  }

  const label = left.open ? t.titlebar.hideSidebar : t.titlebar.showSidebar

  return (
    <Tip label={label} placement="toolbar">
      <Button
        aria-expanded={left.expanded}
        aria-label={label}
        className="portal-chrome-button"
        data-slot="portal-sidebar-toggle"
        onClick={() => left.toggle()}
        onPointerDown={event => event.stopPropagation()}
        size="icon-titlebar"
        type="button"
        variant="ghost"
      >
        <TitlebarIcon name={left.open ? 'layout-sidebar-left' : 'layout-sidebar-left-off'} />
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

/** Engineer mode compact ⌄ "View" menu next to the side-panel toggle (Figma J3). */
function PortalViewMenu() {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { right } = useSidebarEdges()
  const compact = useStore($widthClass) === 'compact'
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
          <span className="flex-1">{t.titlebar.showRightSidebar.replace(/^Show\s+/i, '')}</span>
          {right.open && <Codicon className="text-(--portal-text-brand)" name="check" size="0.8125rem" />}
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
        <DropdownMenuItem onSelect={() => navigate(SETTINGS_ROUTE)}>
          <Codicon name="settings-gear" />
          <span>{t.titlebar.openSettings}</span>
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
