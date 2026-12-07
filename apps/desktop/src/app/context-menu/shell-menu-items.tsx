import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { isPortalZoneStripless } from '@/app/redesign/portal-zone-stripless'
import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $activeTreeGroup,
  $hiddenTreePanes,
  $hoveredTreeGroup,
  $layoutTree,
  shownPanesInGroup,
  tabStripTargetGroup,
  toggleTargetZoneTabStrip
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import { type MenuKit, renderActionItem } from '@/components/ui/actions-menu'
import { $registryVersion, registry } from '@/contrib/registry'
import { type Translations, useI18n } from '@/i18n'
import { cloudOwnsUpdates } from '@/store/cloud-updates'
import { openCommandPalette } from '@/store/command-palette'
import { toggleProfileRailVisible } from '@/store/profile-rail-prefs'
import { usePortalShell } from '@/store/shell-variant'
import { toggleStatusbarVisible } from '@/store/statusbar-prefs'
import { $profileRailAvailable, $statusbarStripAvailable } from '@/store/statusbar-strip'
import { requestActiveUpdate } from '@/store/updates'
import { canOpenNewWindow, openNewWindow } from '@/store/windows'

import {
  $workspaceIsPage,
  appViewForPath,
  isOverlayView,
  isWorkspacePageRoute,
  navigateToWorkspacePage,
  NEW_CHAT_ROUTE,
  SETTINGS_ROUTE
} from '../routes'

/** Whether `view.toggleTabStrip` can act on a live zone from this window-wide menu.
 *  Classic keeps it everywhere; in the redesign, full pages (overlays and workspace pages)
 *  and Portal-fixed zones (chat, sidebar, side panel) have no toggleable tab strip, while
 *  docked zones that still honor `tabStrip` mode keep the row so a hidden strip stays reachable. */
function useTabStripToggleAvailable(primaryOnly: boolean): boolean {
  const portal = usePortalShell()
  const { pathname } = useLocation()
  const workspaceIsPage = useStore($workspaceIsPage)
  const tree = useStore($layoutTree)
  useStore($activeTreeGroup)
  useStore($hoveredTreeGroup)
  useStore($hiddenTreePanes)
  useStore($routeCollapsedPanes)
  useStore($registryVersion)

  if (primaryOnly) {
    return false
  }

  if (!portal) {
    return true
  }

  if (isOverlayView(appViewForPath(pathname))) {
    return false
  }

  const target = tabStripTargetGroup()

  if (!target) {
    return false
  }

  const active = target.active ?? shownPanesInGroup(target)[0]

  if (!active) {
    return false
  }

  const activePane = registry.getArea('panes').find(c => c.id === active)
  const page = workspaceIsPage || isWorkspacePageRoute(pathname)

  return !isPortalZoneStripless(target, {
    active,
    headerVeto: paneChrome(activePane).headerVeto,
    tree,
    workspaceIsPage: page
  })
}

/** Bare right-click on app chrome: the window verbs (the old shell fallback). */
function shellSections(
  kit: MenuKit,
  navigate: ReturnType<typeof useNavigate>,
  t: Translations,
  primaryOnly: boolean,
  statusbarStrip: boolean,
  profileRail: boolean,
  tabStrip: boolean
): ReactNode[][] {
  const newChat = renderActionItem(kit, {
    icon: 'add',
    key: 'shell-new-chat',
    label: t.commandCenter.nav.newChat.title,
    onSelect: () => navigateToWorkspacePage(navigate, NEW_CHAT_ROUTE)
  })

  const settings = renderActionItem(kit, {
    icon: 'settings-gear',
    key: 'shell-settings',
    label: t.commandCenter.settings,
    onSelect: () => navigateToWorkspacePage(navigate, SETTINGS_ROUTE)
  })

  // A Webapp served by Hermes Cloud has nothing to update. Desktop connected to Cloud keeps
  // the row: it updates this machine's app and skips the agent.
  const updateHidden = cloudOwnsUpdates('client')

  const update = updateHidden
    ? null
    : renderActionItem(kit, {
        icon: 'cloud-download',
        key: 'shell-update',
        label: t.commandCenter.updateHermes,
        onSelect: requestActiveUpdate
      })

  if (primaryOnly) {
    return [update ? [newChat, settings, update] : [newChat, settings]]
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
      tabStrip
        ? renderActionItem(kit, {
            icon: 'layout-menubar',
            key: 'shell-tabstrip',
            label: t.keybinds.actions['view.toggleTabStrip'],
            onSelect: () => void toggleTargetZoneTabStrip()
          })
        : null,
      settings
    ].filter(Boolean),
    ...(update ? [[update]] : [])
  ]
}

/** Shared by bare app chrome and the pane body's fallback section. */
export function ShellMenuItems({ kit, primaryOnly = false }: { kit: MenuKit; primaryOnly?: boolean }) {
  const navigate = useNavigate()
  const { t } = useI18n()
  const statusbarStrip = useStore($statusbarStripAvailable)
  const profileRail = useStore($profileRailAvailable)
  const tabStrip = useTabStripToggleAvailable(primaryOnly)

  return shellSections(kit, navigate, t, primaryOnly, statusbarStrip, profileRail, tabStrip).map((section, index) => (
    <div className="contents" key={index}>
      {index > 0 && <kit.Separator />}
      {section}
    </div>
  ))
}
