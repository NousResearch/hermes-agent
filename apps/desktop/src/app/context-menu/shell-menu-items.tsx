import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { isPortalZoneStripless } from '@/app/redesign/portal-zone-stripless'
import { $layoutEditRevealsHidden } from '@/components/pane-shell/edit-mode'
import {
  resolveDisplayedGroupPanes,
  tabStripPinnedForZone
} from '@/components/pane-shell/tree/renderer/strip-visibility'
import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $activeTreeGroup,
  $hiddenTreePanes,
  $hoveredTreeGroup,
  $layoutTree,
  $narrowViewport,
  isCollapsePane,
  shownPanesInGroup,
  tabStripTargetGroup,
  toggleGroupTabStrip,
  toggleTargetZoneTabStrip
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { $workspaceMode, $workspaceOwnerKey, workspaceScopeKey } from '@/components/pane-shell/workspace-scope'
import { type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { $registryVersion, registry } from '@/contrib/registry'
import { type Translations, useI18n } from '@/i18n'
import { openCommandPalette } from '@/store/command-palette'
import { toggleProfileRailVisible } from '@/store/profile-rail-prefs'
import { usePortalShell } from '@/store/shell-variant'
import { toggleStatusbarVisible } from '@/store/statusbar-prefs'
import { $profileRailAvailable, $statusbarStripAvailable } from '@/store/statusbar-strip'
import { canOpenNewWindow, openNewWindow } from '@/store/windows'

import {
  $workspaceIsPage,
  appViewForPath,
  isOverlayView,
  isWorkspacePageRoute,
  navigateToWorkspacePage
} from '../routes'
import { runNewSessionCommand } from '../session/new-session-command'
import { settingsEntryRoute } from '../settings/last-page'

/** Action for `view.toggleTabStrip` in this window-wide menu, or null when no
 *  toggleable tab strip is reachable. Classic keeps the store's toggle everywhere;
 *  in the redesign, full pages (overlays and workspace pages) and Portal-fixed zones
 *  (chat, sidebar, side panel) omit the row, while docked zones that honor `tabStrip`
 *  mode toggle against the exact same displayed panes used to qualify them. Neither offers it
 *  for a zone whose strip never hides (its last handle). */
function useTabStripToggleAction(primaryOnly: boolean): (() => void) | null {
  const portal = usePortalShell()
  const { pathname } = useLocation()
  const workspaceIsPage = useStore($workspaceIsPage)
  const tree = useStore($layoutTree)
  const workspaceMode = useStore($workspaceMode)
  const workspaceOwnerKey = useStore($workspaceOwnerKey)
  const hiddenPanes = useStore($hiddenTreePanes)
  const narrow = useStore($narrowViewport)
  const revealsHidden = useStore($layoutEditRevealsHidden)
  const routeCollapsed = useStore($routeCollapsedPanes)
  useStore($activeTreeGroup)
  useStore($hoveredTreeGroup)
  useStore($registryVersion)

  if (primaryOnly) {
    return null
  }

  const target = tabStripTargetGroup()
  const registered = registry.getArea('panes')
  const paneFor = (id: string) => registered.find(c => c.id === id)
  const pinned = (active: string, shown: readonly string[]) =>
    tabStripPinnedForZone({ active, isCollapsePane, paneFor, shown })

  if (!portal) {
    return target && pinned(target.active, shownPanesInGroup(target)) ? null : () => void toggleTargetZoneTabStrip()
  }

  const page = workspaceIsPage || isWorkspacePageRoute(pathname)

  if (isOverlayView(appViewForPath(pathname)) || page) {
    return null
  }

  if (!target) {
    return null
  }

  const memoryKey = workspaceScopeKey(workspaceMode, workspaceOwnerKey)
  const { activeId: active, shown } = resolveDisplayedGroupPanes(target, {
    hiddenPanes,
    memoryKey,
    narrow,
    paneFor,
    revealsHidden,
    routeCollapsed
  })

  if (!active) {
    return null
  }

  const activePane = paneFor(active)

  if (
    pinned(active, shown) ||
    isPortalZoneStripless(target, {
      active,
      headerVeto: paneChrome(activePane).headerVeto,
      tree,
      workspaceIsPage: page
    })
  ) {
    return null
  }

  return () => void toggleGroupTabStrip(target, { active, paneFor, shown })
}

/** Bare right-click on app chrome: the window verbs (the old shell fallback). */
function shellSections(
  kit: MenuKit,
  navigate: ReturnType<typeof useNavigate>,
  location: { pathname: string; search: string },
  t: Translations,
  primaryOnly: boolean,
  statusbarStrip: boolean,
  profileRail: boolean,
  onToggleTabStrip: (() => void) | null
): ReactNode[][] {
  const newChat = renderActionItem(kit, {
    icon: 'add',
    key: 'shell-new-chat',
    label: t.commandCenter.nav.newChat.title,
    onSelect: () => runNewSessionCommand()
  })

  const settings = renderActionItem(kit, {
    icon: 'settings-gear',
    key: 'shell-settings',
    label: t.commandCenter.settings,
    onSelect: () => navigateToWorkspacePage(navigate, settingsEntryRoute(location))
  })

  // Right-click menus hold actions for what was clicked. Updates live where they are
  // already surfaced: Settings → About & Updates, the status bar version pill, and the
  // rail's Update available row. Do NOT append an Update Hermes row here (#165407).
  if (primaryOnly) {
    return [[newChat, settings]]
  }

  return [
    [
      newChat,
      canOpenNewWindow()
        ? renderActionItem(kit, {
            icon: 'multiple-windows',
            key: 'shell-new-window',
            label: t.keybinds.actions['session.newWindow'],
            onSelect: () => void openNewWindow()
          })
        : null,
      renderActionItem(kit, {
        icon: 'search',
        key: 'shell-palette',
        label: t.commandCenter.paletteTitle,
        onSelect: openCommandPalette
      })
    ].filter(Boolean),
    [
      statusbarStrip
        ? renderActionItem(kit, {
            icon: 'layout-statusbar',
            key: 'shell-statusbar',
            label: t.keybinds.actions['view.toggleStatusbar'],
            onSelect: toggleStatusbarVisible
          })
        : null,
      profileRail
        ? renderActionItem(kit, {
            icon: 'organization',
            key: 'shell-profile-rail',
            label: t.keybinds.actions['view.toggleProfileRail'],
            onSelect: toggleProfileRailVisible
          })
        : null,
      // The pointer-only way back to a hidden tab strip: right-clicking the
      // shell reaches this menu from anywhere, including a zone that has no
      // chrome left to right-click.
      onToggleTabStrip
        ? renderActionItem(kit, {
            icon: 'layout-menubar',
            key: 'shell-tabstrip',
            label: t.keybinds.actions['view.toggleTabStrip'],
            onSelect: onToggleTabStrip
          })
        : null,
      settings
    ].filter(Boolean)
  ]
}

/** Shared by bare app chrome and the pane body's fallback section. */
export function ShellMenuItems({ kit, primaryOnly = false }: { kit: MenuKit; primaryOnly?: boolean }) {
  const navigate = useNavigate()
  const location = useLocation()
  const { t } = useI18n()
  const statusbarStrip = useStore($statusbarStripAvailable)
  const profileRail = useStore($profileRailAvailable)
  const onToggleTabStrip = useTabStripToggleAction(primaryOnly)

  return shellSections(kit, navigate, location, t, primaryOnly, statusbarStrip, profileRail, onToggleTabStrip).map(
    (section, index) => (
      <div className="contents" key={index}>
        {index > 0 && <kit.Separator />}
        {section}
      </div>
    )
  )
}
