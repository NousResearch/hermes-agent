import { useStore } from '@nanostores/react'
import type { ReactNode } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { isPortalZoneStripless } from '@/app/redesign/portal-zone-stripless'
import { $layoutEditRevealsHidden } from '@/components/pane-shell/edit-mode'
import { tabStripVisibleForZone } from '@/components/pane-shell/tree/renderer/strip-visibility'
import { paneChrome } from '@/components/pane-shell/tree/renderer/track-model'
import {
  $activeTreeGroup,
  $hiddenTreePanes,
  $hoveredTreeGroup,
  $layoutTree,
  $narrowViewport,
  isCollapsePane,
  setTreeGroupTabStrip,
  tabStripTargetGroup,
  toggleTargetZoneTabStrip
} from '@/components/pane-shell/tree/store'
import { $routeCollapsedPanes } from '@/components/pane-shell/tree/store-route-collapse'
import {
  $workspaceMode,
  $workspaceOwnerKey,
  resolveRememberedActivePane,
  workspaceScopeKey
} from '@/components/pane-shell/workspace-scope'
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

/** Action for `view.toggleTabStrip` in this window-wide menu, or null when no
 *  toggleable tab strip is reachable. Classic keeps the store's toggle everywhere;
 *  in the redesign, full pages (overlays and workspace pages) and Portal-fixed zones
 *  (chat, sidebar, side panel) omit the row, while docked zones that honor `tabStrip`
 *  mode toggle against the exact same displayed panes used to qualify them. */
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

  if (!portal) {
    return () => void toggleTargetZoneTabStrip()
  }

  const page = workspaceIsPage || isWorkspacePageRoute(pathname)

  if (isOverlayView(appViewForPath(pathname)) || page) {
    return null
  }

  const target = tabStripTargetGroup()

  if (!target) {
    return null
  }

  const registered = registry.getArea('panes')
  const paneFor = (id: string) => registered.find(c => c.id === id)
  // Match TreeGroup's paneShown visibility rule, including edit-mode reveal of toggle-hidden panes.
  const shown = target.panes.filter(id => {
    const pane = paneFor(id)

    return (
      Boolean(pane) &&
      (revealsHidden || !hiddenPanes.has(id)) &&
      !routeCollapsed.has(id) &&
      !(narrow && paneChrome(pane).collapsible)
    )
  })
  const memoryKey = workspaceScopeKey(workspaceMode, workspaceOwnerKey)
  const active = shown.includes(target.active)
    ? target.active
    : (resolveRememberedActivePane(memoryKey, shown) ?? shown[0])

  if (!active) {
    return null
  }

  const activePane = paneFor(active)

  if (
    isPortalZoneStripless(target, {
      active,
      headerVeto: paneChrome(activePane).headerVeto,
      tree,
      workspaceIsPage: page
    })
  ) {
    return null
  }

  return () => {
    const visible = tabStripVisibleForZone({
      active,
      isCollapsePane,
      mode: target.tabStrip,
      paneFor,
      shown
    })

    setTreeGroupTabStrip(target.id, visible ? 'never' : 'always')
  }
}

/** Bare right-click on app chrome: the window verbs (the old shell fallback). */
function shellSections(
  kit: MenuKit,
  navigate: ReturnType<typeof useNavigate>,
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
      onToggleTabStrip
        ? renderActionItem(kit, {
            icon: 'layout-menubar',
            key: 'shell-tabstrip',
            label: t.keybinds.actions['view.toggleTabStrip'],
            onSelect: onToggleTabStrip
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
  const onToggleTabStrip = useTabStripToggleAction(primaryOnly)

  return shellSections(kit, navigate, t, primaryOnly, statusbarStrip, profileRail, onToggleTabStrip).map(
    (section, index) => (
      <div className="contents" key={index}>
        {index > 0 && <kit.Separator />}
        {section}
      </div>
    )
  )
}
