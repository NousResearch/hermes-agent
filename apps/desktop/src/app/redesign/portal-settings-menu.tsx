import { useStore } from '@nanostores/react'
import { useLocation, useNavigate } from 'react-router'

import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $globalNavEffectiveWidth, globalNavProgress } from '@/store/global-nav'
import { $updateSignal } from '@/store/update-signal'

import { SETTINGS_ROUTE } from '../routes'

import { $widthClass } from './breakpoints'

interface PortalSettingsMenuProps {
  active: boolean
}

/**
 * The sidebar foot's Settings trigger (HADESK-440): one rail row that opens the full-page Settings
 * home. It used to expand a 240px popover (HADESK-265 §5); the home now owns every destination, so
 * the row navigates instead. Clicking it from a detail page returns to /settings without touching
 * the detail route the user came from, and its state stays exactly the rail row it always was.
 *
 * While an update waits (or has downloaded), the gear carries the rail's quiet news dot: the Settings
 * home leads with the update then (HADESK-329). It clears once the update installs or the check says
 * the install is current, from the same signal as the rail's update row and the status bar's pill.
 */
export function PortalSettingsMenu({ active }: PortalSettingsMenuProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { pathname, search } = useLocation()
  const width = useStore($globalNavEffectiveWidth)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = globalNavProgress(width) === 0 || compact

  const signal = useStore($updateSignal)
  const updateWaiting = signal !== null && signal.phase !== 'installing'

  const params = new URLSearchParams(search)
  const onSettingsHome = pathname === SETTINGS_ROUTE && !params.get('tab') && !params.get('agentProfile')

  const trigger = (
    <button
      aria-current={active ? 'page' : undefined}
      aria-label={t.commandCenter.settings}
      className="portal-nav-row"
      data-slot="global-nav-settings"
      onClick={() => {
        if (!onSettingsHome) {
          void navigate(SETTINGS_ROUTE)
        }
      }}
      type="button"
    >
      <span aria-hidden className="portal-nav-row-icon">
        <Codicon name="settings-gear" />
        {updateWaiting && <span aria-hidden data-slot="rail-alert" data-tone="news" />}
      </span>
      <span className="portal-nav-row-label">{t.commandCenter.settings}</span>
    </button>
  )

  return (
    <Tip disabled={!collapsed} label={t.commandCenter.settings} placement="left-rail">
      {trigger}
    </Tip>
  )
}
