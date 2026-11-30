import { useStore } from '@nanostores/react'
import { useLocation, useNavigate } from 'react-router'

import { ChatItemsButton } from '@/app/chat/items/chat-items-button'
import { hudTargetSessionId } from '@/app/hud/handoff'
import { $workspaceIsPage, appViewForPath, isOverlayView, SETTINGS_ROUTE } from '@/app/routes'
import { $sidebarRevealSurface } from '@/app/shell/band-tools'
import { useSidebarEdges } from '@/app/shell/titlebar-controls'
import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { toggleLayoutEditMode } from '@/components/pane-shell/edit-mode'
import { tabStripVisibleForZone } from '@/components/pane-shell/tree/renderer/strip-visibility'
import type { ZoneHeaderHook } from '@/components/pane-shell/tree/renderer/zone-header-provider'
import { $narrowViewport, isSessionStripPane } from '@/components/pane-shell/tree/store'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { canUseHud, toggleHud } from '@/store/hud'
import { $showsAdvancedChrome } from '@/store/interface-mode'
import { usePortalShell } from '@/store/shell-variant'

import { PortalAgentSettingsButton, useConversationAgent } from './portal-agent-settings'

export function usePortalConversation(paneId: string) {
  const portal = usePortalShell()
  const page = useStore($workspaceIsPage)

  return portal && isSessionStripPane(paneId) && (paneId !== 'workspace' || !page)
}

/** Every zone keeps the shared strip resolver (so the Tab Strip setting and the stranded-tab rule
 *  hold in the redesign too). A chat column in Engineer mode also keeps its strip for the lone main
 *  chat: that strip now *is* the chat bar at the top of the column, so it needs no band pill. In
 *  Default mode a chat column shows no strip at all. Installed into every zone by the contrib
 *  controller (provideZoneHeader). */
export const usePortalZoneHeader: ZoneHeaderHook = (node, options) => {
  const advanced = useStore($showsAdvancedChrome)
  const conversation = usePortalConversation(options.active)
  const strip = tabStripVisibleForZone({ ...options, mode: node.tabStrip })
  const bar = conversation && advanced && !node.minimized

  return {
    conversationBar: bar,
    conversationHeader: conversation && !node.minimized ? <PortalConversationHeader paneId={options.active} /> : null,
    // Engineer mode's chat bar carries the tab strip itself; Default mode has no chat chrome.
    stripVisible: bar ? true : conversation ? false : strip
  }
}

/** Chrome stays outside the chat host, so mode/theme changes cannot discard its draft.
 *
 *  Engineer mode: the chat bar's trailing controls (status pill, side-panel toggle, Agent settings,
 *  View menu). The bar itself — the tab strip — is drawn by the zone, in flow at the top of the chat
 *  column; no label row and no floating chrome.
 *
 *  Default mode: only the floating 32px side-panel toggle over the stage's top-end corner, so the
 *  conversation starts right under the frame's top edge. */
export function PortalConversationHeader({ paneId }: { paneId: string }) {
  const { pathname } = useLocation()
  const advanced = useStore($showsAdvancedChrome)
  const page = useStore($workspaceIsPage)
  const { chat, label, sessionId } = useConversationAgent(paneId)
  // Route overlays and workspace pages cover the chat but keep its host alive. Covered chrome must
  // leave the tab order without replacing the draft-owning body underneath.
  if (isOverlayView(appViewForPath(pathname)) || (paneId === 'workspace' && page)) {
    return null
  }
  if (advanced) {
    return (
      <div className="portal-chat-bar-tools" data-slot="portal-chat-bar-tools">
        <PortalSidebarToggle />
        {label && <span className="portal-chat-status-pill">{label}</span>}
        <PortalSidePanelToggle />
        <PortalAgentSettingsButton paneId={paneId} />
        <PortalViewMenu />
      </div>
    )
  }

  return (
    <>
      <div className="pointer-events-auto absolute start-[var(--portal-space-tight)] top-[var(--portal-space-tight)] z-[var(--portal-layer-stage-overlay)] sm:hidden">
        <PortalSidebarToggle />
      </div>
      <div className="portal-chat-floating" data-slot="portal-conversation-header">
        <div className="portal-chat-toggle">
          <ChatItemsButton chat={chat} sessionId={sessionId} />
        </div>
      </div>
    </>
  )
}

/** The bar's way back to a folded chat sidebar (the band's positional toggle, moved here), and the
 *  chat sidebar's sheet menu below wide. Hidden while that sidebar is open at desktop width. */
export function PortalSidebarToggle() {
  const { t } = useI18n()
  const { left } = useSidebarEdges()
  const reveal = useStore($sidebarRevealSurface)
  const narrow = useStore($narrowViewport)

  if (!narrow && reveal !== 'band') {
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

/** The chat bar's "View" menu: the app actions that no longer have a window band to ride. */
function PortalViewMenu() {
  const { t } = useI18n()
  const navigate = useNavigate()
  const hud = canUseHud()

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          aria-label={t.keybinds.categories.view}
          className="portal-chat-view [-webkit-app-region:no-drag]"
          size="sm"
          type="button"
          variant="ghost"
        >
          <span>{t.keybinds.categories.view}</span>
          <TitlebarIcon name="chevron-down" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="portal-chat-view-menu" sideOffset={8}>
        <DropdownMenuLabel>{t.keybinds.categories.view}</DropdownMenuLabel>
        <DropdownMenuItem onSelect={() => navigate(SETTINGS_ROUTE)}>
          <Codicon name="settings-gear" />
          <span>{t.titlebar.openSettings}</span>
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => toggleLayoutEditMode()}>
          <Codicon name="layout" />
          <span>{t.titlebar.layoutEditor}</span>
        </DropdownMenuItem>
        {hud && (
          <DropdownMenuItem onSelect={() => toggleHud(hudTargetSessionId())}>
            <Codicon name="comment-discussion" />
            <span>{t.titlebar.enterHud}</span>
          </DropdownMenuItem>
        )}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
