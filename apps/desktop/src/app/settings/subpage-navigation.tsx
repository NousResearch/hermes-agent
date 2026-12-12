import type { ReactNode } from 'react'
import { useNavigate } from 'react-router'

import { useI18n } from '@/i18n'

import { OverlayBreadcrumbHeader } from '../overlays/overlay-breadcrumb-header'
import type { OverlayNavGroup, OverlayNavLink } from '../overlays/overlay-split-layout'
import { SETTINGS_ROUTE } from '../routes'

export function SettingsSubpageHeader({
  description,
  group,
  groupNavigable = true,
  child,
  trailing
}: {
  description?: ReactNode
  group: OverlayNavGroup
  groupNavigable?: boolean
  child?: OverlayNavLink
  /** Controls at the end of the H1 row (the page's own actions, mounted into the frame's slot). */
  trailing?: ReactNode
}) {
  const { t } = useI18n()
  const navigate = useNavigate()

  // A third rail level (a plugin's sub-page under Settings ▸ Plugins).
  const grandchild = child?.children?.find(link => link.active)

  // Every Settings detail page is reached from the full-page home now, so its Settings crumb runs
  // back there instead of reopening a menu that no longer exists (HADESK-440).
  const openHome = () => {
    void navigate(SETTINGS_ROUTE)
  }

  return (
    <OverlayBreadcrumbHeader
      child={child}
      description={description}
      grandchild={grandchild}
      group={group}
      groupNavigable={groupNavigable}
      onRootClick={openHome}
      rootLabel={t.commandCenter.settings}
      showRootBreadcrumb
      trailing={trailing}
    />
  )
}
