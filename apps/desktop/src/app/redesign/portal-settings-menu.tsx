import { useStore } from '@nanostores/react'
import { useLocation, useNavigate } from 'react-router'

import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { $globalNavEffectiveWidth, globalNavProgress } from '@/store/global-nav'

import { SETTINGS_ROUTE } from '../routes'
import { settingsEntryRoute } from '../settings/last-page'

import { $widthClass } from './breakpoints'

interface PortalSettingsMenuProps {
  active: boolean
}

/**
 * The sidebar foot's Settings trigger (HADESK-440): one rail row that opens Settings. It used to
 * expand a 240px popover (HADESK-265 §5), then always opened the Settings home. Now a plain press
 * from a chat reopens the last Settings page the user was on (HADESK-1366, last-page.ts), while a
 * press from inside Settings still returns to the home — the row never traps a user on a detail
 * page. Its state stays exactly the rail row it always was.
 */
export function PortalSettingsMenu({ active }: PortalSettingsMenuProps) {
  const { t } = useI18n()
  const navigate = useNavigate()
  const { pathname, search } = useLocation()
  const width = useStore($globalNavEffectiveWidth)
  const compact = useStore($widthClass) === 'compact'
  const collapsed = globalNavProgress(width) === 0 || compact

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
          void navigate(settingsEntryRoute({ pathname, search }))
        }
      }}
      type="button"
    >
      <span aria-hidden className="portal-nav-row-icon">
        <Codicon name="settings-gear" />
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
