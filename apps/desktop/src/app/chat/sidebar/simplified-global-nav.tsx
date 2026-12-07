import { useStore } from '@nanostores/react'
import { type ReactNode, type PointerEvent as ReactPointerEvent, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { useLocation } from 'react-router'

import figmaRobot from '@/assets/figma-rail-robot.svg'
import unitalkIcon from '@/assets/icon.png'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  ContextMenu,
  ContextMenuContent,
  ContextMenuItem,
  ContextMenuSeparator,
  ContextMenuTrigger
} from '@/components/ui/context-menu'
import { OrganizationMark } from '@/components/ui/organization-mark'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { Slot } from '@/contrib/react/slot'
import { useContributions } from '@/contrib/react/use-contributions'
import { useI18n } from '@/i18n'
import { Search } from '@/lib/icons'
import { isEditableTarget } from '@/lib/keybinds/combo'
import { cn } from '@/lib/utils'
import { GLOBAL_NAV_BRAND_AREA } from '@/sdk/areas'
import { $clerkSession } from '@/store/clerk-session'
import { openCommandPalette } from '@/store/command-palette'
import { $cronJobs } from '@/store/cron'
import {
  $globalNavCollapsed,
  $globalNavDragWidth,
  $globalNavEffectiveWidth,
  $globalNavWidth,
  clampGlobalNavWidth,
  GLOBAL_NAV_COLLAPSE_SNAP_PX,
  GLOBAL_NAV_COLLAPSED_WIDTH,
  GLOBAL_NAV_EXPAND_SNAP_PX,
  GLOBAL_NAV_MAX_WIDTH,
  setGlobalNavCollapsed,
  setGlobalNavWidth,
  toggleGlobalNavCollapsed
} from '@/store/global-nav'
import { recordIaAction } from '@/store/ia-metrics'
import type { IaAction } from '@/store/ia-metrics-contract'
import { $sidebarOpen, setSidebarOpen, toggleSidebarOpen } from '@/store/layout'
import { openRouteTile } from '@/store/route-tiles'
import { $focusedSessionIsTile, $focusedStoredSessionId } from '@/store/session-focus'
import { applySidebarNavPrefs, SIDEBAR_NAV_PREFS_AREA } from '@/store/sidebar-nav'

// Hidden for now: the left-rail "Connections" (connectors/apps) row is commented out below.
// import { useConnectionsCopy } from '../../capabilities/connectors/redesign/connections-copy'
import { $pageHasSidebar, togglePageSidebar } from '../../overlays/page-sidebar'
import { preloadRailPage } from '../../page-views'
import { $widthClass } from '../../redesign/breakpoints'
import { PortalSettingsMenu } from '../../redesign/portal-settings-menu'
import {
  appViewForPath,
  ARTIFACTS_ROUTE,
  CAPABILITIES_ROUTE,
  // CONNECTIONS_ROUTE,
  CRON_ROUTE,
  NEW_CHAT_ROUTE,
  PROFILES_ROUTE,
  sessionRoute,
  SETTINGS_ROUTE
} from '../../routes'
import { routineNeedsAttention } from '../../routines/routine-model'
import { useRoutinesCopy } from '../../routines/routines-copy'
import { $openSheet } from '../../shell/shell-sheet'
import type { SidebarNavItem } from '../../types'

import { CONTEXT_SPLIT_KIT, SplitSubmenu } from './split-submenu'
import { useIaNavigationMetrics } from './use-ia-navigation-metrics'
import { useSimplifiedPluginPages } from './use-simplified-plugin-pages'

interface SimplifiedGlobalNavProps {
  onNavigate: (item: SidebarNavItem) => void
  footer?: ReactNode
  /** System status popover body mounted inside the Settings menu (HADESK-265 §5 & §8). */
  renderStatus?: (close: () => void) => ReactNode
}

/** Only Chats keeps a list panel beside the stage (HADESK-265 §6). */
const PANEL_AREAS = new Set(['chat'])
interface PanelToggle {
  shown: boolean
  toggle: () => void
  label: string
}

/** The open destination's own panel, which its rail button folds and brings back (Figma 1054:20985,
 *  1054:21668), so the way to collapse never moves: Chats toggles the chat sidebar, a page with a
 *  panel toggles that panel. Docked on a wide window, a sheet below it. Null when the destination is
 *  not open or has no panel. */
function usePanelToggle(): (area: string, active: boolean) => null | PanelToggle {
  const { t } = useI18n()
  const sidebarOpen = useStore($sidebarOpen)
  const wide = useStore($widthClass) === 'wide'
  const sheet = useStore($openSheet)
  const pageHasSidebar = useStore($pageHasSidebar)
  const copy = t.simplifiedAgents

  return (area, active) => {
    if (!active) {
      return null
    }

    if (area === 'chat') {
      const shown = wide ? sidebarOpen : sheet === 'sessions'

      return { shown, toggle: toggleSidebarOpen, label: shown ? copy.hideChats : copy.showChats }
    }

    if (!PANEL_AREAS.has(area) || !pageHasSidebar) {
      return null
    }

    const shown = wide ? sidebarOpen : sheet === 'page'

    return { shown, toggle: togglePageSidebar, label: shown ? copy.hidePanel : copy.showPanel }
  }
}

/** Picking a destination that has a panel shows it whole: a panel folded away elsewhere comes back
 *  with it. Below wide the panel is a sheet the band opens, so navigation leaves it closed. */
function revealPanelFor(area: string) {
  if (PANEL_AREAS.has(area) && $widthClass.get() === 'wide' && !$sidebarOpen.get()) {
    setSidebarOpen(true)
  }
}

interface RailButtonProps {
  active: boolean
  area: string
  children: ReactNode
  collapsed: boolean
  /** Something here needs the user (Routines: a failed or overdue routine), as a dot or count. */
  alert?: string
  count?: number
  label: string
  metric: IaAction
  onNavigate: () => void
  panel: null | PanelToggle
  /** Where the splash points; unset falls back to `area`, null keeps this button off the map. */
  spot?: null | string
}

/** One global nav destination: 32px labelled row when expanded (HADESK-265 §2), 40px icon button
 *  with right-side hover/focus tooltip when collapsed to 74px (§3). */
function RailButton({
  active,
  alert,
  area,
  children,
  collapsed,
  count,
  label,
  metric,
  onNavigate,
  panel,
  spot
}: RailButtonProps) {
  const handleClick = () => {
    recordIaAction(metric)

    if (panel) {
      panel.toggle()

      return
    }

    revealPanelFor(area)
    onNavigate()
  }

  if (collapsed) {
    return (
      <Tip
        label={panel ? <TipKeybindLabel actionId="view.toggleSidebar" text={panel.label} /> : alert ? `${label} · ${alert}` : label}
        placement="left-rail"
      >
        <Button
          aria-current={active ? 'page' : undefined}
          aria-description={alert}
          aria-expanded={panel ? panel.shown : undefined}
          aria-label={label}
          className="portal-chrome-button"
          data-nav-spot={spot === null ? undefined : (spot ?? area)}
          onClick={handleClick}
          onFocus={() => preloadRailPage(area)}
          onPointerEnter={() => preloadRailPage(area)}
          size="icon"
          variant="ghost"
        >
          {children}
          {alert && <span aria-hidden className="portal-rail-alert" data-slot="rail-alert" />}
        </Button>
      </Tip>
    )
  }

  return (
    <button
      aria-current={active ? 'page' : undefined}
      aria-description={alert}
      aria-expanded={panel ? panel.shown : undefined}
      aria-label={label}
      className="portal-nav-row"
      data-nav-spot={spot === null ? undefined : (spot ?? area)}
      onClick={handleClick}
      onFocus={() => preloadRailPage(area)}
      onPointerEnter={() => preloadRailPage(area)}
      type="button"
    >
      <span aria-hidden className="portal-nav-row-icon">
        {children}
      </span>
      <span className="portal-nav-row-label">{label}</span>
      {alert ? (
        <span aria-hidden className="portal-nav-row-dot" data-slot="rail-alert" />
      ) : typeof count === 'number' && count > 0 ? (
        <span aria-hidden className="portal-nav-row-count">
          {count}
        </span>
      ) : null}
    </button>
  )
}

/** The active organization's mark in the redesigned global navigation. A plugin may claim the badge
 *  slot (`GLOBAL_NAV_BRAND_AREA`) — the user panel turns the mark into the account menu; otherwise
 *  the active Clerk organization (logo or initials) is the fallback, and the fork's mark when there
 *  is no organization. */
function GlobalNavBrandBadge() {
  const items = useContributions(GLOBAL_NAV_BRAND_AREA)
  const organization = useStore($clerkSession).activeOrganization

  if (items.some(item => item.render)) {
    return <Slot area={GLOBAL_NAV_BRAND_AREA} />
  }

  if (organization) {
    return (
      <span className="contents" data-slot="global-nav-badge">
        <OrganizationMark className="size-7" imageUrl={organization.imageUrl} name={organization.name} />
      </span>
    )
  }

  return (
    <img alt="" className="size-7 shrink-0 object-contain" data-slot="global-nav-badge" src={unitalkIcon} />
  )
}

interface RailSplitMenuProps {
  children: ReactNode
  label: string
  openInSplitLabel: string
  splitRoute: string
  settingsAction?: { label: string; onSelect: () => void }
}

/** Right-click menu on route-backed rail buttons: opens any page in a split tile (Classic parity),
 *  and retains a plugin page's own Settings shortcut when present. */
function RailSplitMenu({ children, label, openInSplitLabel, settingsAction, splitRoute }: RailSplitMenuProps) {
  return (
    <ContextMenu>
      <ContextMenuTrigger asChild>
        <span className="contents">{children}</span>
      </ContextMenuTrigger>
      <ContextMenuContent aria-label={label}>
        {settingsAction ? (
          <>
            <ContextMenuItem onSelect={settingsAction.onSelect}>
              <Codicon name="settings-gear" />
              {settingsAction.label}
            </ContextMenuItem>
            <ContextMenuSeparator />
          </>
        ) : null}
        <SplitSubmenu
          kit={CONTEXT_SPLIT_KIT}
          label={openInSplitLabel}
          onSplit={dir => openRouteTile(splitRoute, dir)}
        />
      </ContextMenuContent>
    </ContextMenu>
  )
}

/** The Routines destination's dot (proposal point 3): how many routines need attention, from the
 *  snapshot the sidebar sync keeps for every agent. Nothing when all is well. */
function useRoutinesAlert(): string | undefined {
  const jobs = useStore($cronJobs)
  const copy = useRoutinesCopy()
  const count = jobs.filter(job => routineNeedsAttention(job)).length

  return count ? copy.railAttention(count) : undefined
}

/** Manages global nav sidebar width CSS var sync, `[` keyboard toggle, and edge drag-resize/collapse. */
function useGlobalNavResize() {
  const widthClass = useStore($widthClass)
  const compact = widthClass === 'compact'
  const storedCollapsed = useStore($globalNavCollapsed)
  const collapsed = compact || storedCollapsed
  const dragWidth = useStore($globalNavDragWidth)
  const storedEffectiveWidth = useStore($globalNavEffectiveWidth)
  const effectiveWidth = compact ? GLOBAL_NAV_COLLAPSED_WIDTH : storedEffectiveWidth
  const [dragging, setDragging] = useState(false)
  const dragRef = useRef<{ moved: boolean; startX: number; startWidth: number } | null>(null)
  const cleanupDragRef = useRef<(() => void) | null>(null)

  useEffect(() => () => cleanupDragRef.current?.(), [])

  // Mirror live sidebar width onto :root so workspace frames, overlays, and status bar stay aligned.
  useLayoutEffect(() => {
    const root = document.documentElement
    root.style.setProperty('--portal-rail-width', `${effectiveWidth}px`)
    root.dataset.globalNavCollapsed = collapsed ? 'true' : 'false'

    return () => {
      root.style.removeProperty('--portal-rail-width')
      delete root.dataset.globalNavCollapsed
    }
  }, [collapsed, effectiveWidth])

  // `[` toggles the global nav sidebar between collapsed (80px) and remembered expanded width (§4).
  // Capture phase runs ahead of chat type-to-focus in use-keybinds.ts so `[` works on Chat too.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (
        event.key !== '[' ||
        event.repeat ||
        event.isComposing ||
        event.metaKey ||
        event.ctrlKey ||
        event.altKey ||
        event.defaultPrevented
      ) {
        return
      }

      if (dragRef.current || isEditableTarget(event.target)) {
        return
      }

      if (
        document.querySelector('[role="menu"], [role="dialog"], [role="alertdialog"], [role="listbox"], [aria-modal="true"]') !== null
      ) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      toggleGlobalNavCollapsed()
    }

    window.addEventListener('keydown', onKeyDown, true)

    return () => window.removeEventListener('keydown', onKeyDown, true)
  }, [])

  const onResizePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0 || compact) {
      return
    }

    event.preventDefault()
    cleanupDragRef.current?.()
    const isRtl = getComputedStyle(document.documentElement).direction === 'rtl'
    const startCollapsed = $globalNavCollapsed.get()
    const startWidth = startCollapsed ? GLOBAL_NAV_COLLAPSED_WIDTH : $globalNavWidth.get()
    dragRef.current = { moved: false, startX: event.clientX, startWidth }
    setDragging(true)
    event.currentTarget.setPointerCapture?.(event.pointerId)

    const onMove = (moveEvent: PointerEvent) => {
      const drag = dragRef.current

      if (!drag) {
        return
      }

      const rawDelta = moveEvent.clientX - drag.startX
      const delta = isRtl ? -rawDelta : rawDelta

      if (Math.abs(delta) > 3) {
        drag.moved = true
      }

      const raw = Math.min(GLOBAL_NAV_MAX_WIDTH, Math.max(GLOBAL_NAV_COLLAPSED_WIDTH, drag.startWidth + delta))
      $globalNavDragWidth.set(raw)
    }

    const detach = () => {
      dragRef.current = null
      cleanupDragRef.current = null
      setDragging(false)
      $globalNavDragWidth.set(null)
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.removeEventListener('pointercancel', onCancel)
    }

    const onCancel = () => {
      detach()
    }

    const onUp = () => {
      const drag = dragRef.current
      const finalWidth = $globalNavDragWidth.get()
      const wasCollapsed = $globalNavCollapsed.get()
      detach()

      if (!drag?.moved) {
        toggleGlobalNavCollapsed()

        return
      }

      if (finalWidth === null) {
        return
      }

      if (wasCollapsed) {
        if (finalWidth > GLOBAL_NAV_EXPAND_SNAP_PX) {
          setGlobalNavCollapsed(false)
          setGlobalNavWidth(clampGlobalNavWidth(finalWidth))
        }
      } else if (finalWidth < GLOBAL_NAV_COLLAPSE_SNAP_PX) {
        setGlobalNavCollapsed(true)
      } else {
        setGlobalNavWidth(clampGlobalNavWidth(finalWidth))
      }
    }

    cleanupDragRef.current = detach
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    window.addEventListener('pointercancel', onCancel)
  }

  const collapsingPreview = !collapsed && dragWidth !== null && dragWidth < GLOBAL_NAV_COLLAPSE_SNAP_PX

  const resizeHint = collapsingPreview
    ? 'Release to collapse'
    : dragging && dragWidth !== null
      ? `${Math.round(dragWidth)}px`
      : collapsed
        ? 'Drag to resize · click to expand'
        : 'Drag to resize · click to collapse'

  return { collapsed, collapsingPreview, dragging, effectiveWidth, onResizePointerDown, resizeHint }
}

/** The redesign's global nav sidebar (HADESK-265 / Figma 2660:22050): 200px default labelled
 *  sidebar that resizes (200–320px) and collapses to a 74px icon strip. */
export function SimplifiedGlobalNav({ onNavigate, footer, renderStatus }: SimplifiedGlobalNavProps) {
  const { t } = useI18n()
  const activeOrganization = useStore($clerkSession).activeOrganization
  const { pathname, search } = useLocation()
  const sessionId = useStore($focusedStoredSessionId)
  const focusedSessionIsTile = useStore($focusedSessionIsTile)
  const panelFor = usePanelToggle()
  // Hidden for now: the left-rail "Connections" (connectors/apps) row is commented out.
  // const connCopy = useConnectionsCopy()
  const { collapsed, collapsingPreview, dragging, effectiveWidth, onResizePointerDown, resizeHint } = useGlobalNavResize()

  const routeView =
    pathname === SETTINGS_ROUTE && new URLSearchParams(search).get('agentProfile')
      ? 'profiles'
      : appViewForPath(pathname)

  const view = focusedSessionIsTile ? 'chat' : routeView
  const pluginPages = useSimplifiedPluginPages()
  const navPrefs = useContributions(SIDEBAR_NAV_PREFS_AREA)
  const routinesAlert = useRoutinesAlert()
  useIaNavigationMetrics(view)

  // (the session list, the profile switcher), so a nav preference never moves or hides them, just as
  // Settings stays at the foot. The rest are classic's nav rows by the same ids, and plugin pages.
  const anchored = [
    {
      id: 'chat',
      label: t.simplifiedAgents.chats,
      icon: 'comment-discussion',
      area: 'chat',
      route: sessionId ? sessionRoute(sessionId) : NEW_CHAT_ROUTE,
      active: view === 'chat',
      metric: 'ia.rail.chat',
      spot: undefined
    },
    {
      id: 'profiles',
      label: t.profiles.title,
      icon: 'robot',
      area: 'profiles',
      route: PROFILES_ROUTE,
      active: view === 'profiles',
      metric: 'ia.rail.profiles',
      spot: undefined
    }
  ] as const

  const movable = [
    // Hidden for now: the left-rail "Connections" (connectors/apps) row.
    // {
    //   // The redesign's Connections keeps the splash's capability spotlight: its "connections" row
    //   // points at the apps surface this rail button opens.
    //   id: 'connections',
    //   label: connCopy.page.title,
    //   icon: 'symbol-misc',
    //   area: 'connections',
    //   route: CONNECTIONS_ROUTE,
    //   active: view === 'connections',
    //   metric: 'ia.rail.capabilities',
    //   spot: 'capabilities'
    // },
    {
      id: 'capabilities',
      label: t.sidebar.nav.capabilities,
      icon: 'plug',
      area: 'capabilities',
      route: CAPABILITIES_ROUTE,
      active: view === 'capabilities',
      // One counter covers both halves of the split, so the telemetry schema stays put.
      metric: 'ia.rail.capabilities',
      spot: null
    },
    {
      id: 'artifacts',
      label: t.simplifiedAgents.library,
      icon: 'files',
      area: 'artifacts',
      route: ARTIFACTS_ROUTE,
      active: view === 'artifacts',
      metric: 'ia.rail.artifacts',
      spot: undefined
    },
    // Figma's Routines glyph is a clock (16292:15264).
    {
      id: 'cron',
      label: t.cron.title,
      icon: 'clock',
      area: 'cron',
      route: CRON_ROUTE,
      active: view === 'cron',
      metric: 'ia.rail.cron',
      spot: undefined
    }
  ] as const

  const coreItem = ({ icon, ...item }: (typeof anchored)[number] | (typeof movable)[number]) => ({
    ...item,
    // Figma's rail robot (906:19430) fills the glyph box on the other glyphs' pixel grid; the agent
    // tile's robot is the same drawing at three quarters, so the rail keeps its own asset.
    icon: (props: { className?: string }) =>
      icon === 'robot' ? (
        <span
          aria-hidden
          className={cn('portal-rail-robot bg-current', props.className)}
          style={{ mask: `url("${figmaRobot}") center / contain no-repeat` }}
        />
      ) : (
        <Codicon name={icon} {...props} />
      )
  })

  const items = [
    ...anchored.map(coreItem),
    ...applySidebarNavPrefs(
      [
        ...movable.map(coreItem),
        ...pluginPages.map(page => ({
          ...page,
          area: 'plugin' as const,
          metric: 'ia.rail.plugin' as const,
          spot: undefined,
          // A plugin page owns its route's subtree (`/board/settings` is still the board).
          active: !focusedSessionIsTile && (pathname === page.route || pathname.startsWith(`${page.route}/`))
        }))
      ],
      navPrefs
    )
  ]

  let pluginSplit = items.length

  while (pluginSplit > 0 && items[pluginSplit - 1].area === 'plugin') {
    pluginSplit -= 1
  }

  const primaryItems = items.slice(0, pluginSplit)
  const pluginItems = items.slice(pluginSplit)

  const renderRailItem = (item: (typeof items)[number]) => {
    const button = (
      <RailButton
        active={item.active}
        alert={item.area === 'cron' ? routinesAlert : undefined}
        area={item.area}
        collapsed={collapsed}
        key={item.id}
        label={item.label}
        metric={item.metric}
        onNavigate={() => onNavigate(item)}
        panel={panelFor(item.area, item.active)}
        spot={item.spot}
      >
        <item.icon />
      </RailButton>
    )

    if (item.area === 'chat') {
      return button
    }

    const settingsRoute = 'settingsRoute' in item ? item.settingsRoute : undefined

    return (
      <RailSplitMenu
        key={item.id}
        label={item.label}
        openInSplitLabel={t.sidebar.row.openInSplit}
        settingsAction={
          settingsRoute
            ? {
                label: t.skills.plugins.settingsToggle(item.label),
                onSelect: () => onNavigate({ ...item, route: settingsRoute })
              }
            : undefined
        }
        splitRoute={item.route}
      >
        {button}
      </RailSplitMenu>
    )
  }

  return (
    <nav
      aria-label={t.updates.appName}
      className="portal-rail portal-global-nav w-(--global-nav-width) shrink-0"
      data-collapsed={collapsed ? 'true' : 'false'}
      data-collapsing={collapsingPreview ? 'true' : undefined}
      data-dragging={dragging ? 'true' : undefined}
      data-slot="global-nav"
      style={{ width: `${effectiveWidth}px` }}
    >
      <div className="portal-nav-header" data-slot="global-nav-header">
        <GlobalNavBrandBadge />
        {!collapsed && (
          <>
            <span className="portal-nav-brand">{activeOrganization?.name ?? t.updates.appName}</span>
            <Tip label={t.titlebar.search}>
              <Button
                aria-label={t.titlebar.search}
                className="portal-nav-search-btn"
                onClick={() => openCommandPalette()}
                size="icon-xs"
                type="button"
                variant="ghost"
              >
                <Search className="size-4" />
              </Button>
            </Tip>
          </>
        )}
      </div>
      <div
        className={cn(
          'portal-rail-group',
          pluginItems.length > 0 ? 'shrink-0' : 'min-h-0 flex-1 overflow-y-auto'
        )}
        data-slot="rail-core"
      >
        {primaryItems.map(renderRailItem)}
      </div>
      {pluginItems.length > 0 && (
        <>
          <div className="portal-rail-divider" data-slot="rail-divider" role="separator" />
          <div className="portal-rail-group portal-rail-plugins scroll-fade-y" data-slot="rail-plugins">
            {pluginItems.map(renderRailItem)}
          </div>
        </>
      )}
      <div className="portal-rail-group portal-rail-foot">
        {footer}
        <PortalSettingsMenu active={view === 'settings'} renderStatus={renderStatus} />
      </div>
      {collapsingPreview && <div aria-hidden className="portal-nav-collapse-outline" data-slot="global-nav-collapse-outline" />}
      <Tip label={resizeHint} placement="left-rail">
        <div
          aria-label={collapsed ? 'Expand sidebar' : 'Resize or collapse sidebar'}
          className="portal-nav-resize-handle"
          data-slot="global-nav-resize-handle"
          onPointerDown={onResizePointerDown}
          role="separator"
        />
      </Tip>
      {dragging && (
        <span aria-live="polite" className="portal-nav-drag-pill" data-slot="global-nav-drag-pill">
          {collapsingPreview ? 'Release to collapse' : `${Math.round(effectiveWidth)}px`}
        </span>
      )}
    </nav>
  )
}
