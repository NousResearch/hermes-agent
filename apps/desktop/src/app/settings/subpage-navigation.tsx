import type { ReactNode } from 'react'

import { useI18n } from '@/i18n'
import { openGlobalSettingsMenu } from '@/store/global-nav'

import { OverlayBreadcrumbHeader } from '../overlays/overlay-breadcrumb-header'
import type { OverlayNavGroup, OverlayNavLink } from '../overlays/overlay-split-layout'
import { $widthClass } from '../redesign/breakpoints'
import { openShellSheet } from '../shell/shell-sheet'

export function SettingsSubpageHeader({
  description,
  group,
  groupNavigable = true,
  child
}: {
  description?: ReactNode
  group: OverlayNavGroup
  groupNavigable?: boolean
  child?: OverlayNavLink
}) {
  const { t } = useI18n()

  // A third rail level (a plugin's sub-page under Settings ▸ Plugins).
  const grandchild = child?.children?.find(link => link.active)

  const openMenu = () => {
    if ($widthClass.get() === 'compact') {
      openShellSheet('nav')
    }

    openGlobalSettingsMenu()
  }

  return (
    <OverlayBreadcrumbHeader
      child={child}
      description={description}
      grandchild={grandchild}
      group={group}
      groupNavigable={groupNavigable}
      onRootClick={openMenu}
      rootLabel={t.commandCenter.settings}
    />
  )
}
